"""Compiled LangGraph StateGraph with MemorySaver checkpointer and HITL support."""

from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    analyze_market,
    approve_search_plan,
    broaden_search,
    check_posting_sufficiency,
    check_request_clarity,
    clarify_request,
    deduplicate_jobs,
    fetch_jobs,
    finalize_report,
    generate_market_brief,
    intake_request,
    merge_analysis,
    plan_search,
)
from agent.routing import route_after_clarity, route_after_sufficiency
from agent.state import ScoutState


def build_scout_graph(checkpointer: Optional[MemorySaver] = None):
    """Build and compile the Talent Market Scout LangGraph StateGraph."""
    builder = StateGraph(ScoutState)

    # Register all 13 workflow nodes
    builder.add_node("intake_request", intake_request)
    builder.add_node("check_request_clarity", check_request_clarity)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("fetch_jobs", fetch_jobs)
    builder.add_node("deduplicate_jobs", deduplicate_jobs)
    builder.add_node("check_posting_sufficiency", check_posting_sufficiency)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_market", analyze_market)
    builder.add_node("merge_analysis", merge_analysis)
    builder.add_node("generate_market_brief", generate_market_brief)
    builder.add_node("finalize_report", finalize_report)

    # Edges
    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "check_request_clarity")

    builder.add_conditional_edges(
        "check_request_clarity",
        route_after_clarity,
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
        },
    )

    builder.add_edge("clarify_request", "plan_search")
    builder.add_edge("plan_search", "approve_search_plan")
    builder.add_edge("approve_search_plan", "fetch_jobs")
    builder.add_edge("fetch_jobs", "deduplicate_jobs")
    builder.add_edge("deduplicate_jobs", "check_posting_sufficiency")

    builder.add_conditional_edges(
        "check_posting_sufficiency",
        route_after_sufficiency,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )

    builder.add_edge("broaden_search", "fetch_jobs")
    builder.add_edge("analyze_market", "merge_analysis")
    builder.add_edge("merge_analysis", "generate_market_brief")
    builder.add_edge("generate_market_brief", "finalize_report")
    builder.add_edge("finalize_report", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)
