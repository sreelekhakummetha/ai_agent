"""Tests for LangGraph routing, interrupt(), Command(resume=...), retries, and >200 batch Send."""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_scout_graph
from agent.nodes import broaden_search, check_posting_sufficiency, check_request_clarity
from agent.routing import route_after_clarity, route_after_sufficiency
from tools.search_utils import MockJobDataAdapter


class FakeToolCallingChatModel(BaseChatModel):
    """Deterministic fake chat model that tests real bind_tools() + ToolNode execution."""

    role: str = "Data Analyst"
    location: str = "Bangalore"
    country: str = "in"
    calls_made: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        raise RuntimeError("Force deterministic fallback in unit test unless overridden.")

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        # First turn emits a tool_call for search_jobs; second turn finishes.
        has_tool_message = any(m.type == "tool" for m in messages)
        if not has_tool_message:
            self.calls_made += 1
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "role": self.role,
                            "location": self.location,
                            "country": self.country,
                            "page": 1,
                            "results_per_page": 25,
                        },
                        "id": f"call_{self.calls_made}",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            msg = AIMessage(content="Completed search_jobs retrieval.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _extract_interrupt(snapshot: Any) -> Any:
    if getattr(snapshot, "interrupts", None):
        return snapshot.interrupts[0].value
    for t in getattr(snapshot, "tasks", None) or ():
        if getattr(t, "interrupts", None):
            return t.interrupts[0].value
    return None


def test_clear_vs_ambiguous_routing() -> None:
    clear_res = check_request_clarity(
        {"role": "Senior Python Developer", "location": "Bangalore", "seniority": "Senior"},
        config={},
    )
    assert clear_res["clarity_status"] == "clear"
    assert route_after_clarity({"clarity_status": clear_res["clarity_status"]}) == "plan_search"

    amb_res = check_request_clarity(
        {"role": "Engineer", "location": "Texas"},
        config={},
    )
    assert amb_res["clarity_status"] == "ambiguous"
    assert len(amb_res["clarification_questions"]) >= 2
    assert route_after_clarity({"clarity_status": amb_res["clarity_status"]}) == "clarify_request"


def test_maximum_two_search_retries() -> None:
    state: Dict[str, Any] = {
        "role": "Senior Rust Engineer",
        "location": "Austin",
        "unique_postings": [],
        "retry_count": 0,
        "errors": [],
        "search_plan": {"search_titles": ["Senior Rust Engineer"], "max_days_old": 30, "radius_km": 25},
    }

    s1 = check_posting_sufficiency(state)
    assert s1["sufficiency_status"] == "broaden"
    b1 = broaden_search(state)
    assert b1["retry_count"] == 1

    state.update(b1)
    s2 = check_posting_sufficiency(state)
    assert s2["sufficiency_status"] == "broaden"
    b2 = broaden_search(state)
    assert b2["retry_count"] == 2

    state.update(b2)
    s3 = check_posting_sufficiency(state)
    assert s3["sufficiency_status"] == "proceed_with_limited"
    assert route_after_sufficiency(s3) == "analyze_market"


def test_ambiguous_interrupt_and_same_thread_resume(monkeypatch) -> None:
    fake_postings = MockJobDataAdapter.get_normalized_postings(
        role="Software Engineer",
        location="Austin, Texas",
        country="us",
        count=8,
        base_salary=110000.0,
    )

    class _MockAdzunaClient:
        def search_page(self, **_kwargs):
            return {"count": len(fake_postings), "mean_salary": None, "page": 1, "postings": fake_postings}

    monkeypatch.setattr("tools.adzuna_tool.AdzunaClient", _MockAdzunaClient)

    graph = build_scout_graph(checkpointer=MemorySaver())
    thread_id = f"test-amb-{uuid.uuid4()}"
    fake_llm = FakeToolCallingChatModel(role="Software Engineer", location="Austin, Texas", country="us")
    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm_model": fake_llm,
            "use_llm_for_brief": False,
            "save_outputs": False,
        }
    }

    # 1. Start ambiguous request -> should interrupt for clarification
    graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    snap1 = graph.get_state(config)
    intr1 = _extract_interrupt(snap1)
    assert intr1 is not None
    assert intr1["type"] == "clarification"
    assert len(intr1["questions"]) >= 2

    # 2. Resume SAME thread with answers -> should hit second interrupt for search plan approval
    graph.invoke(
        Command(resume={"discipline": "Software Engineer", "location": "Austin, Texas", "seniority": "Mid-level"}),
        config=config,
    )
    snap2 = graph.get_state(config)
    intr2 = _extract_interrupt(snap2)
    assert intr2 is not None
    assert intr2["type"] == "approve_search_plan"
    assert intr2["search_plan"]["location"] == "Austin, Texas"

    # 3. Resume SAME thread approving plan -> completes workflow
    result = graph.invoke(Command(resume={"approved": True}), config=config)
    snap3 = graph.get_state(config)
    assert _extract_interrupt(snap3) is None
    assert fake_llm.calls_made >= 1
    assert result["final_brief"]["role"] == "Software Engineer"
    assert result["final_brief"]["demand_analysis"]["unique_postings"] == 8
    assert len(result["final_brief"]["run_notes"]["questions_asked"]) >= 2


def test_clear_request_skips_clarification_and_runs_over_200_postings_in_batches(monkeypatch) -> None:
    # Generate 220 unique postings (> 200 threshold) to verify Send API parallel batching!
    large_postings = MockJobDataAdapter.get_normalized_postings(
        role="Data Analyst",
        location="Bangalore",
        country="in",
        count=220,
        base_salary=900000.0,
    )

    class _MockLargeClient:
        def search_page(self, **_kwargs):
            return {"count": len(large_postings), "mean_salary": None, "page": 1, "postings": large_postings}

    monkeypatch.setattr("tools.adzuna_tool.AdzunaClient", _MockLargeClient)

    graph = build_scout_graph(checkpointer=MemorySaver())
    thread_id = f"test-large-{uuid.uuid4()}"
    fake_llm = FakeToolCallingChatModel(role="Data Analyst", location="Bangalore", country="in")
    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm_model": fake_llm,
            "use_llm_for_brief": False,
            "save_outputs": False,
        }
    }

    # Clear request must skip clarification and go straight to approve_search_plan interrupt
    graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, config=config)
    snap = graph.get_state(config)
    intr = _extract_interrupt(snap)
    assert intr is not None
    assert intr["type"] == "approve_search_plan"

    # Approve and run
    result = graph.invoke(Command(resume={"approved": True}), config=config)
    assert result["analysis_results"]["batches_processed"] == 5  # 220 / 50 = 4*50 + 20 = 5 batches
    assert result["final_brief"]["demand_analysis"]["unique_postings"] == 220

    # Ensure each skill count does not exceed total unique postings (no double counting across batches!)
    for skill_item in result["final_brief"]["top_technical_skills"]:
        assert skill_item["count"] <= 220
        assert 0.0 <= skill_item["percentage"] <= 100.0


def test_incomplete_clarification_records_assumptions_and_plan_edit(monkeypatch) -> None:
    fake_postings = MockJobDataAdapter.get_normalized_postings(
        role="Engineer",
        location="Texas",
        country="us",
        count=6,
        base_salary=95000.0,
    )

    class _MockClient:
        def search_page(self, **_kwargs):
            return {"count": len(fake_postings), "mean_salary": None, "page": 1, "postings": fake_postings}

    monkeypatch.setattr("tools.adzuna_tool.AdzunaClient", _MockClient)

    graph = build_scout_graph(checkpointer=MemorySaver())
    thread_id = f"test-incomplete-{uuid.uuid4()}"
    fake_llm = FakeToolCallingChatModel(role="Engineer", location="Dallas, TX", country="us")
    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm_model": fake_llm,
            "use_llm_for_brief": False,
            "save_outputs": False,
        }
    }

    graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
    # Resume with blank answers -> explicit assumptions must be recorded
    graph.invoke(Command(resume={"q_1": "", "q_2": ""}), config=config)
    snap2 = graph.get_state(config)
    intr2 = _extract_interrupt(snap2)
    assert intr2["type"] == "approve_search_plan"

    # Edit search plan location during approval
    result = graph.invoke(
        Command(resume={"location": "Dallas, TX", "target_posting_count": 30}),
        config=config,
    )
    assumptions = result["final_brief"]["run_notes"]["assumptions"]
    assert len(assumptions) >= 1
    assert result["final_brief"]["location"] == "Dallas, TX"


def test_zero_postings_triggers_max_two_retries_and_valid_empty_brief(monkeypatch) -> None:
    class _EmptyAdzunaClient:
        def search_page(self, **_kwargs):
            return {"count": 0, "mean_salary": None, "page": 1, "postings": []}

    monkeypatch.setattr("tools.adzuna_tool.AdzunaClient", _EmptyAdzunaClient)

    graph = build_scout_graph(checkpointer=MemorySaver())
    thread_id = f"test-empty-{uuid.uuid4()}"
    fake_llm = FakeToolCallingChatModel(role="Quantum Basket Weaver", location="Bangalore", country="in")
    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm_model": fake_llm,
            "use_llm_for_brief": False,
            "save_outputs": False,
        }
    }

    graph.invoke({"role": "Quantum Basket Weaver", "location": "Bangalore"}, config=config)
    result = graph.invoke(Command(resume={"approved": True}), config=config)

    assert result["retry_count"] == 2
    assert result["final_brief"]["demand_analysis"]["unique_postings"] == 0
    assert result["final_brief"]["compensation_analysis"]["median_salary"] is None
    assert result["final_brief"]["hiring_outlook"]["classification"] == "Hard to fill"

