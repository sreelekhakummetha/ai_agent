"""LangGraph node implementations for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agent.prompts import (
    CLARITY_SYSTEM_PROMPT,
    CLARITY_USER_PROMPT,
    JOB_FETCH_SYSTEM_PROMPT,
    JOB_FETCH_USER_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
    SEARCH_PLAN_USER_PROMPT,
)
from agent.schemas import ClarificationResult, JobPosting, MarketBrief, RunNotes, SearchPlan
from agent.state import ScoutState
from config import SUPPORTED_COUNTRIES, get_settings
from services.analysis_service import (
    analyze_posting_batch,
    build_market_brief,
    render_market_brief_markdown,
)
from services.job_service import parse_tool_messages
from services.llm_service import (
    LLMConfigurationError,
    LLMExecutionError,
    invoke_structured_output,
    run_tool_calling_cycle,
)
from tools.adzuna_tool import search_jobs
from tools.search_utils import infer_country_and_currency
from utils.deduplication import deduplicate_postings
from utils.normalization import clean_text

logger = logging.getLogger(__name__)

_GENERIC_ROLES = {
    "engineer",
    "developer",
    "programmer",
    "analyst",
    "manager",
    "consultant",
    "architect",
    "specialist",
    "associate",
    "intern",
    "lead",
    "director",
}

_BROAD_LOCATIONS = {
    "usa",
    "us",
    "united states",
    "india",
    "uk",
    "united kingdom",
    "canada",
    "australia",
    "germany",
    "texas",
    "california",
    "florida",
    "new york state",
    "maharashtra",
    "karnataka",
    "ontario",
    "remote",
    "anywhere",
}


def _get_configurable_llm(config: Optional[RunnableConfig]) -> Optional[Any]:
    if not config:
        return None
    return (config.get("configurable") or {}).get("llm_model")


def _append_stage(state: ScoutState, stage_name: str) -> List[str]:
    log = list(state.get("stage_log") or [])
    if not log or log[-1] != stage_name:
        log.append(stage_name)
    return log


def _deterministic_clarity_check(
    role: str,
    location: str,
    seniority: Optional[str],
    user_answers: Dict[str, Any],
) -> ClarificationResult:
    """Deterministic fallback clarity evaluator for ambiguous vs clear requests."""
    role_clean = clean_text(role, "").lower()
    loc_clean = clean_text(location, "").lower()
    missing: List[str] = []
    questions: List[str] = []
    assumptions: List[str] = []

    if not role_clean or role_clean in _GENERIC_ROLES:
        missing.append("role_discipline")
        questions.append(
            f"Which specific {role or 'role'} discipline are you hiring for? "
            "(e.g., Software, Data, Civil, Mechanical, or Electrical)"
        )

    if not loc_clean or loc_clean in _BROAD_LOCATIONS:
        missing.append("location_scope")
        questions.append(
            f"Which specific city in {location or 'the target region'} should I target, "
            "or should I search across the entire region/state?"
        )

    if missing and not seniority and not user_answers.get("seniority"):
        missing.append("seniority")
        questions.append("What experience level are you targeting (e.g., Junior, Mid-level, Senior, Lead)?")

    is_clear = len(missing) == 0
    reasoning = (
        "Role and city-level location are specific enough to plan an accurate search."
        if is_clear
        else f"Ambiguous or broad dimensions detected: {', '.join(missing)}."
    )
    return ClarificationResult(
        is_clear=is_clear,
        missing_dimensions=missing,
        questions=questions,
        assumptions=assumptions,
        reasoning=reasoning,
    )


def intake_request(state: ScoutState) -> Dict[str, Any]:
    """Node 1: Validate and normalize the incoming hiring request."""
    settings = get_settings()
    role = clean_text(state.get("role"), "")
    location = clean_text(state.get("location"), "")
    explicit_country = clean_text(state.get("country"), "").lower() or None

    inferred_country, inferred_currency = infer_country_and_currency(location, explicit_country)
    currency = clean_text(state.get("currency"), "") or inferred_currency

    errors: List[str] = list(state.get("errors") or [])
    if not role:
        errors.append("Job role is required.")
    if not location:
        errors.append("Target location is required.")

    target_postings = int(state.get("target_postings") or settings.default_target_postings)
    target_postings = max(5, min(target_postings, 500))

    run_notes = dict(state.get("run_notes") or {})
    run_notes.setdefault("questions_asked", [])
    run_notes.setdefault("answers_received", {})
    run_notes.setdefault("assumptions", [])
    run_notes.setdefault("data_limitations", [])
    run_notes.setdefault("api_errors", [])

    return {
        "role": role,
        "location": location,
        "country": inferred_country,
        "seniority": clean_text(state.get("seniority"), "") or None,
        "work_mode": clean_text(state.get("work_mode"), "") or None,
        "currency": currency.upper(),
        "target_postings": target_postings,
        "user_answers": dict(state.get("user_answers") or {}),
        "clarification_questions": list(state.get("clarification_questions") or []),
        "clarification_attempts": int(state.get("clarification_attempts") or 0),
        "assumptions": list(state.get("assumptions") or []),
        "retry_count": int(state.get("retry_count") or 0),
        "job_postings": list(state.get("job_postings") or []),
        "unique_postings": list(state.get("unique_postings") or []),
        "search_status": "pending",
        "errors": errors,
        "run_notes": run_notes,
        "stage_log": _append_stage(state, "Understanding request"),
    }


def check_request_clarity(state: ScoutState, config: RunnableConfig) -> Dict[str, Any]:
    """Node 2: Determine whether the hiring request is clear or needs user clarification."""
    role = state.get("role", "")
    location = state.get("location", "")
    country = state.get("country", "us")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    user_answers = state.get("user_answers") or {}

    # If user already provided clarification answers in this run, apply deterministic check on updated fields
    det_eval = _deterministic_clarity_check(role, location, seniority, user_answers)
    llm_model = _get_configurable_llm(config)

    result = det_eval
    if not det_eval.is_clear or llm_model is not None:
        # Let deterministic rule protect clear generic detection, or invoke LLM when available
        try:
            llm_eval = invoke_structured_output(
                schema=ClarificationResult,
                system_prompt=CLARITY_SYSTEM_PROMPT,
                user_prompt=CLARITY_USER_PROMPT.format(
                    role=role,
                    location=location,
                    country=country,
                    seniority=seniority or "Not specified",
                    work_mode=work_mode or "Not specified",
                    user_answers=json.dumps(user_answers),
                ),
                model=llm_model,
            )
            # Combine: if deterministic rule caught an unmistakably generic role/state, ensure we don't skip it
            if not det_eval.is_clear and llm_eval.is_clear:
                result = det_eval
            else:
                result = llm_eval
        except (LLMConfigurationError, LLMExecutionError) as exc:
            logger.info("Using deterministic clarity check (LLM unavailable): %s", exc)
            result = det_eval

    # Enforce deterministic check if role or location is clearly generic/empty
    if not det_eval.is_clear and result.is_clear:
        result = det_eval

    clarity_status = "clear" if result.is_clear else "ambiguous"
    assumptions = list(state.get("assumptions") or []) + list(result.assumptions or [])

    return {
        "clarity_status": clarity_status,
        "clarification_questions": result.questions if not result.is_clear else [],
        "assumptions": list(dict.fromkeys(assumptions)),
        "stage_log": _append_stage(state, "Checking request clarity"),
    }


def clarify_request(state: ScoutState) -> Dict[str, Any]:
    """Node 3: Pause execution via LangGraph interrupt() to collect user clarifications."""
    questions = list(state.get("clarification_questions") or [])
    if not questions:
        questions = ["Please clarify the specific role specialization and target city/region."]

    attempts = int(state.get("clarification_attempts") or 0) + 1
    payload = {
        "type": "clarification",
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "questions": questions,
        "attempt": attempts,
        "message": "Your hiring request needs a bit more detail before planning the job search.",
    }

    # LangGraph pauses here and resumes when Command(resume=answers) is invoked
    resume_value = interrupt(payload)

    answers: Dict[str, Any] = {}
    if isinstance(resume_value, dict):
        answers = resume_value
    elif isinstance(resume_value, list):
        for idx, ans in enumerate(resume_value):
            answers[f"q_{idx + 1}"] = ans
    elif resume_value is not None:
        answers = {"response": str(resume_value)}

    role = clean_text(state.get("role"), "")
    location = clean_text(state.get("location"), "")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    assumptions = list(state.get("assumptions") or [])

    # Merge explicit structured keys or positional answers
    discipline = clean_text(str(answers.get("discipline") or answers.get("role") or ""), "")
    city_or_scope = clean_text(str(answers.get("location") or answers.get("city") or ""), "")
    exp_level = clean_text(str(answers.get("seniority") or answers.get("experience") or ""), "")
    wm = clean_text(str(answers.get("work_mode") or ""), "")

    # Also inspect q_1..q_n or question-text keys
    for key, val in answers.items():
        val_str = clean_text(str(val), "")
        if not val_str:
            continue
        k_low = key.lower()
        if not discipline and ("discipline" in k_low or "which specific" in k_low or k_low == "q_1"):
            if role.lower() in _GENERIC_ROLES and role.lower() not in val_str.lower():
                discipline = f"{val_str} {role}"
            else:
                discipline = val_str
        elif not city_or_scope and ("city" in k_low or "location" in k_low or "state" in k_low or k_low == "q_2"):
            city_or_scope = val_str
        elif not exp_level and ("experience" in k_low or "seniority" in k_low or k_low == "q_3"):
            exp_level = val_str

    if discipline:
        role = discipline
    elif role.lower() in _GENERIC_ROLES:
        assumptions.append(f"Clarification for role discipline was incomplete; defaulted search role to '{role}'.")

    if city_or_scope:
        if "entire" in city_or_scope.lower() or "statewide" in city_or_scope.lower() or "all" in city_or_scope.lower():
            assumptions.append(f"User confirmed searching across entire region: {location}.")
        else:
            location = city_or_scope
    elif location.lower() in _BROAD_LOCATIONS:
        assumptions.append(f"No specific city provided; searching across broad region '{location}'.")

    if exp_level:
        seniority = exp_level
    if wm:
        work_mode = wm

    merged_answers = dict(state.get("user_answers") or {})
    merged_answers.update(answers)

    run_notes = dict(state.get("run_notes") or {})
    asked = list(run_notes.get("questions_asked") or [])
    asked.extend(questions)
    run_notes["questions_asked"] = list(dict.fromkeys(asked))
    run_notes["answers_received"] = merged_answers
    run_notes["assumptions"] = list(dict.fromkeys(assumptions))

    country, currency = infer_country_and_currency(location, state.get("country"))

    return {
        "role": role,
        "location": location,
        "country": country,
        "currency": state.get("currency") or currency,
        "seniority": seniority,
        "work_mode": work_mode,
        "user_answers": merged_answers,
        "clarification_attempts": attempts,
        "clarity_status": "clear",
        "assumptions": list(dict.fromkeys(assumptions)),
        "run_notes": run_notes,
        "stage_log": _append_stage(state, "Clarified requirements"),
    }


def _deterministic_search_plan(state: ScoutState) -> SearchPlan:
    role = clean_text(state.get("role"), "Software Engineer")
    location = clean_text(state.get("location"), "Remote")
    country = (state.get("country") or "us").lower()
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    currency = state.get("currency") or SUPPORTED_COUNTRIES.get(country, {}).get("currency", "USD")
    target = int(state.get("target_postings") or 25)

    titles = [role]
    if seniority and seniority.lower() not in role.lower():
        titles.insert(0, f"{seniority} {role}")
    if work_mode and work_mode.lower() == "remote" and "remote" not in role.lower():
        titles.append(f"Remote {role}")

    # Deduplicate titles preserving order
    titles = list(dict.fromkeys(titles))[:3]
    is_broad_loc = location.lower() in _BROAD_LOCATIONS
    radius_km = None if is_broad_loc else 30

    return SearchPlan(
        search_titles=titles,
        location=location,
        country=country,
        seniority=seniority,
        work_mode=work_mode,
        currency=currency,
        target_posting_count=target,
        max_days_old=30,
        radius_km=radius_km,
        contract_type=None,
        full_time_only=True,
        broadening_notes=[],
        rationale=(
            f"Targeting {len(titles)} title variation(s) in {location} ({country.upper()}) "
            f"over the past 30 days with target volume {target}."
        ),
    )


def plan_search(state: ScoutState, config: RunnableConfig) -> Dict[str, Any]:
    """Node 4: Generate a structured SearchPlan using LLM (with deterministic fallback)."""
    det_plan = _deterministic_search_plan(state)
    llm_model = _get_configurable_llm(config)
    plan = det_plan

    try:
        llm_plan = invoke_structured_output(
            schema=SearchPlan,
            system_prompt=SEARCH_PLAN_SYSTEM_PROMPT,
            user_prompt=SEARCH_PLAN_USER_PROMPT.format(
                role=state.get("role", ""),
                location=state.get("location", ""),
                country=state.get("country", "us"),
                seniority=state.get("seniority") or "Any",
                work_mode=state.get("work_mode") or "Any",
                currency=state.get("currency") or "USD",
                target_postings=state.get("target_postings") or 25,
                user_answers=json.dumps(state.get("user_answers") or {}),
                assumptions=json.dumps(state.get("assumptions") or []),
            ),
            model=llm_model,
        )
        # Preserve valid country code
        if llm_plan.country.lower() not in SUPPORTED_COUNTRIES:
            llm_plan.country = det_plan.country
        plan = llm_plan
    except (LLMConfigurationError, LLMExecutionError) as exc:
        logger.info("Using deterministic search plan (LLM unavailable): %s", exc)

    return {
        "search_plan": plan.model_dump(),
        "plan_approved": bool(state.get("plan_approved", False)),
        "stage_log": _append_stage(state, "Planning search"),
    }


def approve_search_plan(state: ScoutState) -> Dict[str, Any]:
    """Node 5: Human-in-the-loop approval/editing of the generated SearchPlan."""
    current_plan = dict(state.get("search_plan") or {})
    if state.get("plan_approved") is True:
        return {
            "search_plan": current_plan,
            "plan_approved": True,
            "stage_log": _append_stage(state, "Search plan approved"),
        }

    resume_value = interrupt(
        {
            "type": "approve_search_plan",
            "search_plan": current_plan,
            "message": "Review, edit, or approve the search plan before querying the Adzuna Jobs API.",
        }
    )

    updated_plan = dict(current_plan)
    if isinstance(resume_value, dict):
        if isinstance(resume_value.get("search_plan"), dict):
            updated_plan.update(resume_value["search_plan"])
        else:
            for key in (
                "search_titles",
                "location",
                "country",
                "target_posting_count",
                "max_days_old",
                "radius_km",
                "contract_type",
                "full_time_only",
            ):
                if key in resume_value and resume_value[key] is not None:
                    updated_plan[key] = resume_value[key]

    validated_plan = SearchPlan.model_validate(updated_plan)
    return {
        "search_plan": validated_plan.model_dump(),
        "location": validated_plan.location,
        "country": validated_plan.country.lower(),
        "currency": validated_plan.currency,
        "target_postings": validated_plan.target_posting_count,
        "plan_approved": True,
        "stage_log": _append_stage(state, "Search plan approved"),
    }


def fetch_jobs(state: ScoutState, config: RunnableConfig) -> Dict[str, Any]:
    """Node 6: Execute Adzuna job retrieval via genuine LLM tool calling (bind_tools + ToolNode)."""
    plan = state.get("search_plan") or {}
    llm_model = _get_configurable_llm(config)
    errors = list(state.get("errors") or [])
    existing_postings = list(state.get("job_postings") or [])
    run_notes = dict(state.get("run_notes") or {})
    api_errors = list(run_notes.get("api_errors") or [])

    try:
        cycle = run_tool_calling_cycle(
            system_prompt=JOB_FETCH_SYSTEM_PROMPT,
            user_prompt=JOB_FETCH_USER_PROMPT.format(search_plan_json=json.dumps(plan, indent=2)),
            tools=[search_jobs],
            model=llm_model,
            max_turns=6,
        )
        new_postings, tool_errors, total_avail = parse_tool_messages(cycle["tool_messages"])
        combined_postings = existing_postings + new_postings

        if tool_errors:
            errors.extend(tool_errors)
            api_errors.extend(tool_errors)

        status = "fetched" if combined_postings else ("error" if tool_errors else "empty")
        run_notes["api_errors"] = list(dict.fromkeys(api_errors))
        run_notes["tool_calls_executed"] = cycle["tool_calls_log"]

        return {
            "job_postings": combined_postings,
            "total_postings": max(len(combined_postings), total_avail),
            "search_status": status,
            "errors": list(dict.fromkeys(errors)),
            "run_notes": run_notes,
            "batch_results": [{"__reset__": True}],
            "stage_log": _append_stage(state, "Fetching jobs"),
        }

    except (LLMConfigurationError, LLMExecutionError) as exc:
        err_msg = f"Job retrieval LLM tool-calling failed: {exc}"
        logger.error(err_msg)
        errors.append(err_msg)
        api_errors.append(err_msg)
        run_notes["api_errors"] = list(dict.fromkeys(api_errors))
        return {
            "job_postings": existing_postings,
            "total_postings": len(existing_postings),
            "search_status": "error",
            "errors": list(dict.fromkeys(errors)),
            "run_notes": run_notes,
            "batch_results": [{"__reset__": True}],
            "stage_log": _append_stage(state, "Fetching jobs (error)"),
        }


def deduplicate_jobs(state: ScoutState) -> Dict[str, Any]:
    """Node 7: Normalize and remove duplicate job postings."""
    raw_list = state.get("job_postings") or []
    models: List[JobPosting] = []
    for item in raw_list:
        try:
            models.append(item if isinstance(item, JobPosting) else JobPosting.model_validate(item))
        except Exception as exc:
            logger.warning("Skipping invalid posting during deduplication: %s", exc)

    unique_models, dedup_stats = deduplicate_postings(models)
    unique_dicts = [m.model_dump() for m in unique_models]

    run_notes = dict(state.get("run_notes") or {})
    run_notes["deduplication_stats"] = dedup_stats
    run_notes["postings_fetched"] = len(models)
    run_notes["unique_postings"] = len(unique_dicts)

    return {
        "unique_postings": unique_dicts,
        "total_postings": len(models),
        "run_notes": run_notes,
        "stage_log": _append_stage(state, "Removing duplicates"),
    }


def check_posting_sufficiency(state: ScoutState) -> Dict[str, Any]:
    """Node 8: Decide whether retrieved postings are sufficient or require broadening (max 2 retries)."""
    settings = get_settings()
    unique_count = len(state.get("unique_postings") or [])
    retry_count = int(state.get("retry_count") or 0)
    errors = state.get("errors") or []

    # Do not retry if credentials/auth failed or LLM isn't configured
    fatal_error = any(
        any(tok in err.lower() for tok in ("401", "403", "credentials", "api_key", "missing", "authentication"))
        for err in errors
    )

    min_needed = settings.min_sufficient_postings
    if fatal_error:
        status = "proceed_with_limited"
    elif unique_count < min_needed and retry_count < settings.max_search_retries:
        status = "broaden"
    elif unique_count >= min_needed:
        status = "sufficient"
    else:
        status = "proceed_with_limited"

    return {
        "sufficiency_status": status,
        "search_status": "sufficient" if unique_count >= min_needed else ("empty" if unique_count == 0 else "insufficient"),
        "stage_log": _append_stage(state, "Checking posting sufficiency"),
    }


def broaden_search(state: ScoutState) -> Dict[str, Any]:
    """Node 9: Broaden search criteria on retry 1 or 2 when too few postings are returned."""
    retry_count = int(state.get("retry_count") or 0) + 1
    plan = dict(state.get("search_plan") or {})
    notes = list(plan.get("broadening_notes") or [])
    assumptions = list(state.get("assumptions") or [])

    titles = list(plan.get("search_titles") or [state.get("role", "")])
    role = state.get("role", "")

    if retry_count == 1:
        # Remove seniority prefix for broader matching, widen lookback & radius
        base_role = re.sub(r"^(senior|junior|lead|principal|staff|entry[- ]level)\s+", "", role, flags=re.IGNORECASE).strip()
        if base_role and base_role not in titles:
            titles.append(base_role)
        plan["search_titles"] = list(dict.fromkeys(titles))[:4]
        plan["max_days_old"] = max(int(plan.get("max_days_old") or 30), 60)
        if plan.get("radius_km"):
            plan["radius_km"] = min(int(plan["radius_km"]) * 2, 100)
        note = f"Retry 1: Broadened titles to {plan['search_titles']}, lookback to {plan['max_days_old']} days."
    else:
        # Retry 2: Drop full-time/contract filters and widen lookback to 90 days
        plan["full_time_only"] = None
        plan["contract_type"] = None
        plan["max_days_old"] = 90
        plan["radius_km"] = 100 if plan.get("radius_km") else None
        note = "Retry 2: Removed contract/full-time filters and extended lookback to 90 days."

    notes.append(note)
    assumptions.append(note)
    plan["broadening_notes"] = notes

    run_notes = dict(state.get("run_notes") or {})
    run_notes["search_retries"] = retry_count
    run_notes["assumptions"] = list(dict.fromkeys(assumptions))

    return {
        "retry_count": retry_count,
        "search_plan": plan,
        "assumptions": list(dict.fromkeys(assumptions)),
        "run_notes": run_notes,
        "stage_log": _append_stage(state, f"Broadening search (retry {retry_count}/2)"),
    }


def analyze_market(state: Dict[str, Any]) -> Dict[str, Any]:
    """Node 10: Analyze a batch (via Send API) or the full posting list for skill extraction."""
    raw_batch = state.get("batch_postings")
    if raw_batch is None:
        raw_batch = state.get("unique_postings") or []
    batch_index = int(state.get("batch_index") or 0)

    postings = [item if isinstance(item, JobPosting) else JobPosting.model_validate(item) for item in raw_batch]
    batch_output = analyze_posting_batch(postings, batch_index=batch_index)

    # Return ONLY reducer-annotated key so parallel Send fan-outs never collide on scalar keys
    return {"batch_results": [batch_output]}


def merge_analysis(state: ScoutState) -> Dict[str, Any]:
    """Node 11: Merge parallel batch analyses and record deterministic analysis summary."""
    unique_raw = state.get("unique_postings") or []
    batch_results = state.get("batch_results") or []
    postings = [JobPosting.model_validate(item) for item in unique_raw]

    total_batches = len(batch_results)
    merged_ids = set()
    for b in batch_results:
        merged_ids.update((b.get("per_posting_skills") or {}).keys())

    log = _append_stage(state, "Analyzing compensation")
    if "Extracting skills" not in log:
        log.append("Extracting skills")

    return {
        "analysis_results": {
            "batches_processed": total_batches,
            "unique_postings_analyzed": len(postings),
            "postings_with_skill_scan": len(merged_ids),
        },
        "stage_log": log,
    }


def generate_market_brief(state: ScoutState, config: RunnableConfig) -> Dict[str, Any]:
    """Node 12: Produce validated Pydantic MarketBrief and Markdown report."""
    settings = get_settings()
    llm_model = _get_configurable_llm(config)
    configurable = (config.get("configurable") or {}) if config else {}
    use_llm = configurable.get("use_llm_for_brief", True)

    unique_raw = state.get("unique_postings") or []
    postings = [JobPosting.model_validate(item) for item in unique_raw]

    rn_dict = dict(state.get("run_notes") or {})
    run_notes = RunNotes(
        questions_asked=list(rn_dict.get("questions_asked") or []),
        answers_received=dict(rn_dict.get("answers_received") or state.get("user_answers") or {}),
        postings_fetched=int(state.get("total_postings") or len(state.get("job_postings") or [])),
        unique_postings=len(postings),
        search_retries=int(state.get("retry_count") or 0),
        assumptions=list(dict.fromkeys(list(state.get("assumptions") or []) + list(rn_dict.get("assumptions") or []))),
        data_limitations=list(rn_dict.get("data_limitations") or []),
        api_errors=list(dict.fromkeys(list(state.get("errors") or []) + list(rn_dict.get("api_errors") or []))),
    )

    brief: MarketBrief = build_market_brief(
        role=state.get("role", ""),
        location=state.get("location", ""),
        country=state.get("country", "us"),
        currency=state.get("currency", "USD"),
        unique_postings=postings,
        batch_results=list(state.get("batch_results") or []),
        total_fetched=int(state.get("total_postings") or len(state.get("job_postings") or [])),
        run_notes=run_notes,
        settings=settings,
        llm_model=llm_model,
        use_llm=use_llm,
    )
    markdown_report = render_market_brief_markdown(brief)

    return {
        "final_brief": brief.model_dump(),
        "final_markdown": markdown_report,
        "run_notes": brief.run_notes.model_dump(),
        "stage_log": _append_stage(state, "Generating report"),
    }


def finalize_report(state: ScoutState, config: RunnableConfig) -> Dict[str, Any]:
    """Node 13: Persist validated JSON & Markdown reports to outputs/briefs/."""
    settings = get_settings()
    configurable = (config.get("configurable") or {}) if config else {}
    save_outputs = configurable.get("save_outputs", True)

    brief_dict = state.get("final_brief") or {}
    markdown_text = state.get("final_markdown") or ""

    if save_outputs and brief_dict:
        settings.briefs_dir.mkdir(parents=True, exist_ok=True)
        slug_role = re.sub(r"[^a-z0-9]+", "_", (state.get("role") or "role").lower()).strip("_")
        slug_loc = re.sub(r"[^a-z0-9]+", "_", (state.get("location") or "loc").lower()).strip("_")
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"{slug_role}_{slug_loc}_{ts}"

        json_path: Path = settings.briefs_dir / f"{base_name}.json"
        md_path: Path = settings.briefs_dir / f"{base_name}.md"
        json_path.write_text(json.dumps(brief_dict, indent=2), encoding="utf-8")
        md_path.write_text(markdown_text, encoding="utf-8")

    return {
        "stage_log": _append_stage(state, "Completed"),
    }
