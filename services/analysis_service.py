"""Deterministic market analysis, batch skill aggregation, confidence scoring, and reporting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

from agent.prompts import MARKET_NARRATIVE_SYSTEM_PROMPT, MARKET_NARRATIVE_USER_PROMPT
from agent.schemas import (
    CompensationAnalysis,
    DemandAnalysis,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    Recommendation,
    RunNotes,
    SkillInsight,
)
from config import ConfidenceThresholds, Settings, get_settings
from services.llm_service import LLMConfigurationError, LLMExecutionError, invoke_structured_output
from utils.normalization import extract_skills_from_text, merge_skill_counts
from utils.salary_utils import analyze_compensation

logger = logging.getLogger(__name__)


class NarrativeInsightsOutput(BaseModel):
    """Structured LLM output for qualitative synthesis grounded in computed facts."""

    summary: str = Field(..., min_length=15)
    insights: List[MarketInsight] = Field(default_factory=list)
    recommended_job_title: str = Field(...)
    recommended_salary_band: str = Field(...)
    top_skills_to_emphasize: List[str] = Field(default_factory=list)
    recommendation_rationale: str = Field(default="")
    hiring_outlook_classification: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_explanation: str = Field(..., min_length=10)


def _is_degenerate_text(text: str, max_chars: int = 360) -> bool:
    """Detect LLM repetition loops or runaway text generation."""
    if not text or len(text) > max_chars:
        return True
    words = text.lower().split()
    if len(words) >= 25 and (len(set(words)) / len(words)) < 0.38:
        return True
    return False


def assign_confidence(
    supporting_count: int,
    total_postings: int,
    thresholds: ConfidenceThresholds,
) -> Literal["HIGH", "MEDIUM", "LOW"]:
    """Assign HIGH, MEDIUM, or LOW confidence using explicit configurable thresholds."""
    if total_postings <= 0 or supporting_count <= 0:
        return "LOW"
    ratio = supporting_count / total_postings
    if supporting_count >= thresholds.high_min_postings and ratio >= thresholds.high_min_ratio:
        return "HIGH"
    if supporting_count >= thresholds.medium_min_postings or ratio >= thresholds.medium_min_ratio:
        return "MEDIUM"
    return "LOW"


def compute_demand_analysis(
    postings: List[JobPosting],
    total_fetched: int,
    reference_time: Optional[datetime] = None,
) -> DemandAnalysis:
    """Compute posting volume, recency, and employer concentration deterministically."""
    now = reference_time or datetime.now(timezone.utc)
    cutoff_7d = now - timedelta(days=7)
    cutoff_30d = now - timedelta(days=30)

    recent_7d = 0
    recent_30d = 0
    employer_counts: Dict[str, int] = {}
    date_counts: Dict[str, int] = {}

    for p in postings:
        emp = p.company.strip() if p.company else "Unknown Employer"
        employer_counts[emp] = employer_counts.get(emp, 0) + 1

        if p.created_at:
            day_key = p.created_at[:10]
            date_counts[day_key] = date_counts.get(day_key, 0) + 1
            try:
                dt = datetime.fromisoformat(p.created_at.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt >= cutoff_7d:
                    recent_7d += 1
                if dt >= cutoff_30d:
                    recent_30d += 1
            except ValueError:
                pass

    sorted_employers = sorted(employer_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_employers = [{"company": name, "count": count} for name, count in sorted_employers[:10]]
    sorted_dates = dict(sorted(date_counts.items()))

    return DemandAnalysis(
        total_fetched=total_fetched,
        unique_postings=len(postings),
        recent_postings_7d=recent_7d,
        recent_postings_30d=recent_30d,
        employers_count=len(employer_counts),
        top_employers=top_employers,
        employer_distribution=dict(sorted_employers),
        posting_date_distribution=sorted_dates,
    )


def analyze_posting_batch(
    batch_postings: List[JobPosting],
    batch_index: int = 0,
) -> Dict[str, Any]:
    """Analyze a single batch of postings for skill mentions (one count per posting)."""
    per_posting: Dict[str, Dict[str, List[str]]] = {}
    empty_descriptions = 0

    for p in batch_postings:
        text = f"{p.title}\n{p.description or ''}"
        if not (p.description or "").strip():
            empty_descriptions += 1
        extracted = extract_skills_from_text(text)
        per_posting[p.job_id] = {
            "technical": sorted(extracted["technical"]),
            "soft": sorted(extracted["soft"]),
        }

    return {
        "batch_index": batch_index,
        "posting_count": len(batch_postings),
        "empty_descriptions": empty_descriptions,
        "per_posting_skills": per_posting,
    }


def classify_hiring_outlook_deterministic(
    demand: DemandAnalysis,
    comp: CompensationAnalysis,
    top_tech: List[SkillInsight],
) -> HiringOutlook:
    """Compute a reasoned, evidence-backed hiring outlook classification."""
    n = demand.unique_postings
    emp_count = demand.employers_count
    top_emp_share = (
        (demand.top_employers[0]["count"] / n) if (n > 0 and demand.top_employers) else 0.0
    )

    if n == 0:
        return HiringOutlook(
            classification="Hard to fill",
            explanation="Zero active postings were returned for this query, indicating either a niche profile, overly narrow filters, or limited Adzuna coverage.",
            evidence_summary="0 unique postings found.",
        )

    # Multi-signal heuristic combining employer competition, volume, and skill specialization
    specialized_top_skill = any(
        s.percentage >= 50.0 and s.skill in {"Kubernetes", "LLMs", "Generative AI", "LangGraph", "Apache Spark", "Rust"}
        for s in top_tech[:3]
    )

    if n >= 20 and emp_count >= 8 and top_emp_share < 0.35:
        if specialized_top_skill or comp.disclosure_rate < 25.0:
            return HiringOutlook(
                classification="Competitive",
                explanation=(
                    f"{emp_count} employers are actively competing across {n} unique postings, "
                    "making clear role positioning and competitive compensation important."
                ),
                evidence_summary=f"{n} unique postings across {emp_count} employers; salary disclosure rate {comp.disclosure_rate:.1f}%.",
            )
        return HiringOutlook(
            classification="Competitive",
            explanation=(
                f"Broad employer demand ({emp_count} distinct employers across {n} postings) indicates active competition for similar profiles."
            ),
            evidence_summary=f"{n} unique postings across {emp_count} employers.",
        )

    if n < 8 or specialized_top_skill:
        return HiringOutlook(
            classification="Hard to fill",
            explanation=(
                f"Limited active volume ({n} unique postings) or specialized skill concentration suggests narrower talent availability and longer sourcing cycles."
            ),
            evidence_summary=f"{n} unique postings across {emp_count} employers.",
        )

    return HiringOutlook(
        classification="Favourable",
        explanation=(
            f"Moderate demand ({n} postings across {emp_count} employers) with manageable competition suggests favourable hiring conditions with standard market pay."
        ),
        evidence_summary=f"{n} unique postings across {emp_count} employers.",
    )


def _build_deterministic_insights(
    demand: DemandAnalysis,
    comp: CompensationAnalysis,
    top_tech: List[SkillInsight],
    top_soft: List[SkillInsight],
    postings: List[JobPosting],
    thresholds: ConfidenceThresholds,
) -> List[MarketInsight]:
    """Generate evidence-backed deterministic insights with confidence tags."""
    n = demand.unique_postings
    insights: List[MarketInsight] = []
    sample_ids = [p.job_id for p in postings[:5]]

    # 1. Demand & employer concentration insight
    if demand.top_employers:
        leader = demand.top_employers[0]
        insights.append(
            MarketInsight(
                finding=f"{demand.employers_count} employers are hiring across {n} unique postings; {leader['company']} leads with {leader['count']} posting(s).",
                confidence=assign_confidence(n, max(n, 1), thresholds),
                supporting_count=n,
                supporting_posting_ids=sample_ids,
                explanation=(
                    f"Out of {demand.total_fetched} fetched records, {n} unique postings remained after deduplication, "
                    f"with {demand.recent_postings_7d} posted in the last 7 days."
                ),
            )
        )
    else:
        insights.append(
            MarketInsight(
                finding="No active job postings matched the current search criteria.",
                confidence="LOW",
                supporting_count=0,
                supporting_posting_ids=[],
                explanation="The search returned zero postings; broadening role titles or location scope is recommended.",
            )
        )

    # 2. Compensation insight
    if comp.annualized_sample_size > 0 and comp.median_salary is not None:
        insights.append(
            MarketInsight(
                finding=f"Observed median annual salary is {comp.currency} {comp.median_salary:,.0f} (middle 50%: {comp.middle_50_range}).",
                confidence=assign_confidence(comp.annualized_sample_size, n, thresholds),
                supporting_count=comp.annualized_sample_size,
                supporting_posting_ids=[
                    p.job_id for p in postings if p.annual_salary_min is not None and not p.salary_is_predicted
                ][:5],
                explanation=(
                    f"{comp.disclosed_count} of {n} postings ({comp.disclosure_rate:.1f}%) disclosed salary; "
                    f"{comp.annualized_sample_size} comparable observed annual records were analyzed."
                ),
            )
        )
    else:
        insights.append(
            MarketInsight(
                finding=f"Salary transparency is low ({comp.disclosure_rate:.1f}% disclosed; 0 comparable observed annual salaries).",
                confidence="LOW",
                supporting_count=comp.disclosed_count,
                supporting_posting_ids=[],
                explanation="Insufficient observed salary figures were disclosed in the retrieved postings to establish a reliable pay band.",
            )
        )

    # 3. Skills insight
    if top_tech:
        lead_skill = top_tech[0]
        top_names = ", ".join(s.skill for s in top_tech[:5])
        insights.append(
            MarketInsight(
                finding=f"{lead_skill.skill} is the most frequently requested technical skill ({lead_skill.count}/{n} postings, {lead_skill.percentage:.1f}%).",
                confidence=assign_confidence(lead_skill.count, n, thresholds),
                supporting_count=lead_skill.count,
                supporting_posting_ids=lead_skill.supporting_posting_ids[:5],
                explanation=f"Top technical requirements extracted from job descriptions: {top_names}.",
            )
        )
    if top_soft:
        lead_soft = top_soft[0]
        insights.append(
            MarketInsight(
                finding=f"{lead_soft.skill} is the leading soft skill ({lead_soft.count}/{n} postings, {lead_soft.percentage:.1f}%).",
                confidence=assign_confidence(lead_soft.count, n, thresholds),
                supporting_count=lead_soft.count,
                supporting_posting_ids=lead_soft.supporting_posting_ids[:5],
                explanation="Soft skill signals were extracted and deduplicated once per posting.",
            )
        )

    return insights


def build_market_brief(
    role: str,
    location: str,
    country: str,
    currency: str,
    unique_postings: List[JobPosting],
    batch_results: List[Dict[str, Any]],
    total_fetched: int,
    run_notes: RunNotes,
    settings: Optional[Settings] = None,
    llm_model: Optional[Any] = None,
    use_llm: bool = True,
) -> MarketBrief:
    """Merge batch analyses and deterministic metrics into a validated MarketBrief."""
    cfg = settings or get_settings()
    demand = compute_demand_analysis(unique_postings, total_fetched=total_fetched)
    comp = analyze_compensation(
        unique_postings,
        currency=currency,
        min_sample_size=cfg.confidence.min_salary_sample_size,
    )

    # Merge per-posting skills across batches keyed by job_id (prevents duplicate counting across batches)
    merged_per_posting: Dict[str, Dict[str, Set[str]]] = {}
    empty_desc_count = 0
    for batch in batch_results:
        empty_desc_count += int(batch.get("empty_descriptions") or 0)
        for pid, skill_dict in (batch.get("per_posting_skills") or {}).items():
            entry = merged_per_posting.setdefault(pid, {"technical": set(), "soft": set()})
            entry["technical"].update(skill_dict.get("technical") or [])
            entry["soft"].update(skill_dict.get("soft") or [])

    if not merged_per_posting and unique_postings:
        fallback_batch = analyze_posting_batch(unique_postings, batch_index=0)
        empty_desc_count = fallback_batch["empty_descriptions"]
        for pid, skill_dict in fallback_batch["per_posting_skills"].items():
            merged_per_posting[pid] = {
                "technical": set(skill_dict.get("technical") or []),
                "soft": set(skill_dict.get("soft") or []),
            }

    tech_raw, soft_raw = merge_skill_counts(merged_per_posting.items(), total_postings=len(unique_postings))
    top_tech = [SkillInsight.model_validate(item) for item in tech_raw[:10]]
    top_soft = [SkillInsight.model_validate(item) for item in soft_raw[:5]]

    # Data limitation notes
    limitations = list(run_notes.data_limitations)
    limitations.append(
        "Job-posting counts reflect active employer demand on Adzuna and do not directly measure candidate supply."
    )
    if empty_desc_count > 0:
        limitations.append(f"{empty_desc_count} posting(s) had empty or missing descriptions, limiting skill extraction.")
    if not comp.sample_sufficient:
        limitations.append(
            f"Observed salary sample size ({comp.annualized_sample_size}) is below the configured threshold ({cfg.confidence.min_salary_sample_size})."
        )
    if not top_tech and unique_postings:
        limitations.append("No skills from the configured taxonomy matched the retrieved posting descriptions.")

    # Deduplicate limitation strings preserving order
    run_notes.data_limitations = list(dict.fromkeys(limitations))
    run_notes.postings_fetched = total_fetched
    run_notes.unique_postings = len(unique_postings)

    deterministic_insights = _build_deterministic_insights(
        demand=demand,
        comp=comp,
        top_tech=top_tech,
        top_soft=top_soft,
        postings=unique_postings,
        thresholds=cfg.confidence,
    )
    deterministic_outlook = classify_hiring_outlook_deterministic(demand, comp, top_tech)

    recommended_band = (
        comp.middle_50_range
        if comp.middle_50_range
        else f"Insufficient observed salary data in {currency}; benchmark locally before publishing."
    )
    default_rec = Recommendation(
        suggested_job_title=role,
        recommended_salary_band=recommended_band,
        top_skills_to_emphasize=[s.skill for s in top_tech[:5]] or ["Role-specific core skills"],
        rationale="Derived from observed posting frequencies and middle-50% annual salary distribution.",
    )
    default_summary = (
        f"Analysis of {demand.unique_postings} unique '{role}' postings in {location} ({country.upper()}) "
        f"across {demand.employers_count} employers shows {deterministic_outlook.classification.lower()} hiring conditions. "
        + (
            f"Observed annual median compensation is {currency} {comp.median_salary:,.0f} (disclosure rate {comp.disclosure_rate:.1f}%)."
            if comp.median_salary is not None
            else f"Salary disclosure rate is {comp.disclosure_rate:.1f}% with insufficient observed annual figures for a median benchmark."
        )
    )

    summary = default_summary
    insights = deterministic_insights
    recommendations = default_rec
    hiring_outlook = deterministic_outlook

    if use_llm and unique_postings:
        try:
            facts = {
                "role": role,
                "location": location,
                "country": country,
                "currency": currency,
                "demand": demand.model_dump(exclude={"employer_distribution", "posting_date_distribution"}),
                "compensation": comp.model_dump(),
                "top_technical_skills": [
                    {**s.model_dump(), "supporting_posting_ids": s.supporting_posting_ids[:5]} for s in top_tech
                ],
                "top_soft_skills": [
                    {**s.model_dump(), "supporting_posting_ids": s.supporting_posting_ids[:5]} for s in top_soft
                ],
                "confidence_thresholds": {
                    "HIGH": f">= {cfg.confidence.high_min_postings} postings AND >= {int(cfg.confidence.high_min_ratio * 100)}%",
                    "MEDIUM": f">= {cfg.confidence.medium_min_postings} postings OR >= {int(cfg.confidence.medium_min_ratio * 100)}%",
                    "LOW": "below MEDIUM thresholds",
                },
                "sample_posting_ids": [p.job_id for p in unique_postings[:15]],
            }
            llm_out = invoke_structured_output(
                schema=NarrativeInsightsOutput,
                system_prompt=MARKET_NARRATIVE_SYSTEM_PROMPT,
                user_prompt=MARKET_NARRATIVE_USER_PROMPT.format(facts_json=json.dumps(facts, indent=2)),
                model=llm_model,
            )
            if not _is_degenerate_text(llm_out.summary, max_chars=750):
                summary = llm_out.summary
            if llm_out.insights:
                # Re-validate confidence tags against deterministic thresholds when count is provided
                validated_insights: List[MarketInsight] = []
                for ins in llm_out.insights:
                    if _is_degenerate_text(ins.finding, max_chars=260) or _is_degenerate_text(ins.explanation, max_chars=450):
                        continue
                    conf = assign_confidence(ins.supporting_count, max(demand.unique_postings, 1), cfg.confidence)
                    validated_insights.append(
                        MarketInsight(
                            finding=ins.finding,
                            confidence=conf,
                            supporting_count=ins.supporting_count,
                            supporting_posting_ids=ins.supporting_posting_ids,
                            explanation=ins.explanation,
                        )
                    )
                if validated_insights:
                    insights = validated_insights
            recommendations = Recommendation(
                suggested_job_title=llm_out.recommended_job_title or role,
                recommended_salary_band=llm_out.recommended_salary_band or recommended_band,
                top_skills_to_emphasize=llm_out.top_skills_to_emphasize or default_rec.top_skills_to_emphasize,
                rationale=(
                    llm_out.recommendation_rationale
                    if not _is_degenerate_text(llm_out.recommendation_rationale, max_chars=450)
                    else default_rec.rationale
                ),
            )
            outlook_expl = (
                llm_out.hiring_outlook_explanation
                if not _is_degenerate_text(llm_out.hiring_outlook_explanation, max_chars=340)
                else deterministic_outlook.explanation
            )
            hiring_outlook = HiringOutlook(
                classification=llm_out.hiring_outlook_classification,
                explanation=outlook_expl,
                evidence_summary=deterministic_outlook.evidence_summary,
            )
        except (LLMConfigurationError, LLMExecutionError) as exc:
            logger.warning("Using deterministic narrative synthesis because LLM call did not succeed: %s", exc)
            run_notes.api_errors.append(f"LLM narrative synthesis fallback: {exc}")

    sources = {p.source for p in unique_postings}
    data_source = "Mock Test Fixtures (Non-Live)" if sources == {"mock"} else "Adzuna Jobs API"

    return MarketBrief(
        role=role,
        location=location,
        country=country.upper(),
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary=summary,
        demand_analysis=demand,
        compensation_analysis=comp,
        top_technical_skills=top_tech,
        top_soft_skills=top_soft,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        run_notes=run_notes,
        data_source=data_source,
    )


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief Pydantic model into a structured Markdown report."""
    comp = brief.compensation_analysis
    dem = brief.demand_analysis

    lines: List[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location} ({brief.country})",
        "",
        f"- **Generated:** {brief.generated_at}",
        f"- **Data Source:** {brief.data_source}",
        f"- **Hiring Outlook:** **{brief.hiring_outlook.classification}** — {brief.hiring_outlook.explanation}",
        "",
        "## 1. Executive Summary",
        brief.summary,
        "",
        "## 2. Demand & Employer Landscape",
        f"- **Total Postings Fetched:** {dem.total_fetched}",
        f"- **Unique Postings Analyzed:** {dem.unique_postings}",
        f"- **Active Employers:** {dem.employers_count}",
        f"- **Recent Postings (7d / 30d):** {dem.recent_postings_7d} / {dem.recent_postings_30d}",
        "",
    ]

    if dem.top_employers:
        lines.append("### Top Hiring Employers")
        for emp in dem.top_employers[:10]:
            lines.append(f"- {emp['company']}: {emp['count']} posting(s)")
        lines.append("")

    lines.extend(
        [
            "## 3. Compensation Analysis",
            f"- **Currency:** {comp.currency}",
            f"- **Salary Disclosure Rate:** {comp.disclosure_rate:.1f}% ({comp.disclosed_count}/{comp.total_postings})",
            f"- **Comparable Observed Annual Sample:** {comp.annualized_sample_size}",
            f"- **Median Annual Salary:** {f'{comp.currency} {comp.median_salary:,.0f}' if comp.median_salary is not None else 'N/A'}",
            f"- **Middle 50% (P25–P75):** {comp.middle_50_range or 'N/A'}",
            f"- **Min / Max Observed:** {f'{comp.currency} {comp.min_salary:,.0f}' if comp.min_salary is not None else 'N/A'} / {f'{comp.currency} {comp.max_salary:,.0f}' if comp.max_salary is not None else 'N/A'}",
            "",
        ]
    )
    for note in comp.notes:
        lines.append(f"> Note: {note}")
    if comp.notes:
        lines.append("")

    lines.append("## 4. Requested Skills")
    lines.append("### Top Technical Skills")
    if brief.top_technical_skills:
        for s in brief.top_technical_skills:
            lines.append(f"- **{s.skill}**: {s.count} postings ({s.percentage:.1f}%)")
    else:
        lines.append("- No technical skills matched from the configured skill dictionary.")
    lines.append("")

    lines.append("### Top Soft Skills")
    if brief.top_soft_skills:
        for s in brief.top_soft_skills:
            lines.append(f"- **{s.skill}**: {s.count} postings ({s.percentage:.1f}%)")
    else:
        lines.append("- No soft skills matched from the configured skill dictionary.")
    lines.append("")

    lines.append("## 5. Evidence-Backed Market Insights")
    for idx, ins in enumerate(brief.insights, start=1):
        lines.append(f"### Insight {idx} [{ins.confidence}] — {ins.finding}")
        lines.append(f"- **Supporting Postings:** {ins.supporting_count}")
        if ins.supporting_posting_ids:
            lines.append(f"- **Evidence IDs:** `{', '.join(ins.supporting_posting_ids)}`")
        lines.append(f"- **Explanation:** {ins.explanation}")
        lines.append("")

    lines.extend(
        [
            "## 6. Hiring Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.recommended_salary_band}",
            f"- **Top Skills to Emphasize:** {', '.join(brief.recommendations.top_skills_to_emphasize)}",
            f"- **Rationale:** {brief.recommendations.rationale}",
            "",
            "## 7. Hiring Outlook & Caveat",
            f"- **Classification:** {brief.hiring_outlook.classification}",
            f"- **Explanation:** {brief.hiring_outlook.explanation}",
            f"- **Caveat:** {brief.hiring_outlook.caveat}",
            "",
            "## 8. Run Notes & Data Limitations",
            f"- **Search Retries Used:** {brief.run_notes.search_retries}",
            f"- **Questions Asked:** {len(brief.run_notes.questions_asked)}",
        ]
    )
    for q in brief.run_notes.questions_asked:
        lines.append(f"  - Q: {q}")
    if brief.run_notes.answers_received:
        lines.append(f"- **Answers Received:** `{json.dumps(brief.run_notes.answers_received)}`")
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")
    if brief.run_notes.data_limitations:
        lines.append("- **Data Limitations:**")
        for lim in brief.run_notes.data_limitations:
            lines.append(f"  - {lim}")
    if brief.run_notes.api_errors:
        lines.append("- **Errors / Warnings:**")
        for err in brief.run_notes.api_errors:
            lines.append(f"  - {err}")

    return "\n".join(lines)
