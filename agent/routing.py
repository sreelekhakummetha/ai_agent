"""Conditional routing functions for the LangGraph Talent Market Scout workflow."""

from __future__ import annotations

from typing import List, Union

from langgraph.types import Send

from agent.state import ScoutState
from config import get_settings


def route_after_clarity(state: ScoutState) -> str:
    """Route to clarification interrupt when ambiguous, or directly to search planning."""
    if state.get("clarity_status") == "ambiguous":
        return "clarify_request"
    return "plan_search"


def route_after_sufficiency(state: ScoutState) -> Union[str, List[Send]]:
    """Route to search broadening (up to 2 retries) or market analysis (batched via Send if >200 postings)."""
    if state.get("sufficiency_status") == "broaden":
        return "broaden_search"

    unique_postings = state.get("unique_postings") or []
    settings = get_settings()
    threshold = settings.batch_analysis_threshold
    batch_size = max(10, settings.batch_size)

    if len(unique_postings) > threshold:
        sends: List[Send] = []
        for idx in range(0, len(unique_postings), batch_size):
            batch = unique_postings[idx : idx + batch_size]
            sends.append(
                Send(
                    "analyze_market",
                    {
                        "batch_index": idx // batch_size,
                        "batch_postings": batch,
                    },
                )
            )
        return sends

    return "analyze_market"
