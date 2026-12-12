"""TypedDict state schema for the LangGraph Talent Market Scout workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


def _replace_or_append_batches(
    current: Optional[List[Dict[str, Any]]],
    update: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Reducer for batch analysis results supporting reset via a sentinel."""
    if update is None:
        return []
    if len(update) == 1 and update[0].get("__reset__") is True:
        return []
    base = list(current or [])
    base.extend(update)
    return base


class ScoutState(TypedDict, total=False):
    """Explicit LangGraph state schema shared across all graph nodes."""

    # Core user input
    role: str
    location: str
    country: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str
    target_postings: int

    # Clarification & HITL state
    clarity_status: str  # "clear" | "ambiguous"
    clarification_questions: List[str]
    user_answers: Dict[str, Any]
    clarification_attempts: int
    assumptions: List[str]

    # Search planning & approval
    search_plan: Dict[str, Any]
    plan_approved: bool

    # Retrieval & deduplication
    job_postings: List[Dict[str, Any]]
    unique_postings: List[Dict[str, Any]]
    total_postings: int
    retry_count: int
    search_status: str  # "pending" | "fetched" | "sufficient" | "insufficient" | "empty" | "error"
    sufficiency_status: str  # "sufficient" | "broaden" | "proceed_with_limited"

    # Analysis & batch processing
    batch_results: Annotated[List[Dict[str, Any]], _replace_or_append_batches]
    analysis_results: Dict[str, Any]

    # Output & audit trail
    final_brief: Dict[str, Any]
    final_markdown: str
    errors: List[str]
    run_notes: Dict[str, Any]
    stage_log: List[str]
