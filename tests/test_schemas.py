"""Tests for Pydantic schemas and TypedDict state initialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.schemas import (
    ClarificationResult,
    CompensationAnalysis,
    DemandAnalysis,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    Recommendation,
    RunNotes,
    SearchPlan,
    SkillInsight,
)
from agent.state import ScoutState


def test_typed_state_initialization() -> None:
    state: ScoutState = {
        "role": "Python Developer",
        "location": "Bangalore",
        "country": "in",
        "currency": "INR",
        "retry_count": 0,
        "job_postings": [],
        "unique_postings": [],
        "errors": [],
    }
    assert state["role"] == "Python Developer"
    assert state["location"] == "Bangalore"
    assert state["retry_count"] == 0


def test_job_posting_validation_and_salary_order() -> None:
    posting = JobPosting(
        job_id="12345",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        country="in",
        salary_min=1200000,
        salary_max=900000,  # inverted deliberately
        currency="INR",
    )
    assert posting.salary_max == 1200000


def test_job_posting_rejects_empty_id() -> None:
    with pytest.raises(ValidationError):
        JobPosting(job_id="", title="Data Analyst")


def test_search_plan_validation() -> None:
    plan = SearchPlan(
        search_titles=["Data Analyst"],
        location="Bangalore",
        country="in",
        currency="INR",
        target_posting_count=25,
        max_days_old=30,
    )
    assert plan.search_titles == ["Data Analyst"]
    assert plan.target_posting_count == 25


def test_market_brief_pydantic_validation() -> None:
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        country="IN",
        generated_at="2026-12-12T10:00:00Z",
        summary="Strong demand for Data Analysts across Bangalore technology employers.",
        demand_analysis=DemandAnalysis(total_fetched=10, unique_postings=8, employers_count=5),
        compensation_analysis=CompensationAnalysis(
            currency="INR",
            total_postings=8,
            disclosed_count=4,
            disclosure_rate=50.0,
            annualized_sample_size=4,
            median_salary=1000000.0,
        ),
        top_technical_skills=[
            SkillInsight(skill="SQL", category="technical", count=7, percentage=87.5, supporting_posting_ids=["1", "2"])
        ],
        top_soft_skills=[
            SkillInsight(skill="Communication", category="soft", count=5, percentage=62.5, supporting_posting_ids=["1"])
        ],
        insights=[
            MarketInsight(
                finding="SQL is required in 87.5% of postings.",
                confidence="MEDIUM",
                supporting_count=7,
                supporting_posting_ids=["1", "2"],
                explanation="Consistent requirement across analytics employers.",
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            recommended_salary_band="INR 850,000 - INR 1,200,000",
            top_skills_to_emphasize=["SQL", "Python", "Tableau"],
        ),
        hiring_outlook=HiringOutlook(
            classification="Competitive",
            explanation="Multiple employers are competing for SQL and Python analysts.",
        ),
        run_notes=RunNotes(postings_fetched=10, unique_postings=8, search_retries=0),
    )
    assert brief.hiring_outlook.classification == "Competitive"

    with pytest.raises(ValidationError):
        HiringOutlook(classification="Impossible", explanation="Invalid literal")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ClarificationResult(is_clear=True, questions=[])  # missing nothing, valid
        MarketInsight(
            finding="Test",
            confidence="EXTREME",  # type: ignore[arg-type]
            supporting_count=1,
            explanation="Invalid confidence literal",
        )
