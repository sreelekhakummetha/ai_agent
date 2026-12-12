"""Pydantic structured output schemas for the Talent Market Scout Agent."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class JobPosting(BaseModel):
    """Normalized representation of a job posting from Adzuna or test fixtures."""

    job_id: str = Field(..., min_length=1, description="Primary unique identifier from the job source.")
    title: str = Field(..., min_length=1, description="Original job title.")
    normalized_title: str = Field(default="", description="Cleaned lowercase title for matching.")
    company: str = Field(default="Unknown Employer", description="Original company display name.")
    normalized_company: str = Field(default="", description="Cleaned company name for deduplication.")
    location: str = Field(default="Unknown Location", description="Original location string.")
    normalized_location: str = Field(default="", description="Cleaned location string.")
    country: str = Field(default="us", description="Two-letter Adzuna country code.")
    description: str = Field(default="", description="Job description snippet or full text.")
    salary_min: Optional[float] = Field(default=None, ge=0, description="Observed minimum salary.")
    salary_max: Optional[float] = Field(default=None, ge=0, description="Observed maximum salary.")
    salary_is_predicted: bool = Field(default=False, description="Whether Adzuna marked salary as predicted.")
    salary_period: Literal["annual", "monthly", "hourly", "unknown"] = Field(
        default="unknown", description="Detected compensation period."
    )
    annual_salary_min: Optional[float] = Field(
        default=None, ge=0, description="Normalized annual minimum salary when basis is known."
    )
    annual_salary_max: Optional[float] = Field(
        default=None, ge=0, description="Normalized annual maximum salary when basis is known."
    )
    currency: str = Field(default="USD", description="ISO currency code.")
    contract_type: Optional[str] = Field(default=None, description="Contract type e.g. permanent, contract.")
    contract_time: Optional[str] = Field(default=None, description="Contract time e.g. full_time, part_time.")
    url: Optional[str] = Field(default=None, description="Canonical posting URL.")
    created_at: Optional[str] = Field(default=None, description="ISO timestamp or date string when posted.")
    source: Literal["adzuna", "mock"] = Field(default="adzuna", description="Record provenance.")
    raw_record: Optional[Dict[str, Any]] = Field(
        default=None, description="Original unedited API record retained for traceability."
    )

    @field_validator("salary_max")
    @classmethod
    def validate_salary_order(cls, v: Optional[float], info: Any) -> Optional[float]:
        salary_min = info.data.get("salary_min")
        if v is not None and salary_min is not None and v < salary_min:
            return salary_min
        return v


class ClarificationResult(BaseModel):
    """Structured evaluation of whether a hiring request is clear enough to search."""

    is_clear: bool = Field(..., description="True if role and location are specific enough to search.")
    missing_dimensions: List[str] = Field(
        default_factory=list,
        description="Dimensions that are missing or ambiguous, e.g., role_discipline, location_scope, seniority.",
    )
    questions: List[str] = Field(
        default_factory=list,
        description="Targeted clarification questions for the user when ambiguous.",
    )
    assumptions: List[str] = Field(
        default_factory=list,
        description="Explicit assumptions if proceeding with defaults.",
    )
    reasoning: str = Field(default="", description="Short explanation of the clarity assessment.")


class SearchPlan(BaseModel):
    """Structured search plan approved by the user before calling the Adzuna API."""

    search_titles: List[str] = Field(..., min_length=1, description="List of search queries/titles to execute.")
    location: str = Field(..., min_length=1, description="Target city, state, or region.")
    country: str = Field(default="us", min_length=2, max_length=2, description="Adzuna country code.")
    seniority: Optional[str] = Field(default=None, description="Target seniority level if specified.")
    work_mode: Optional[str] = Field(default=None, description="Target work mode (Remote/Hybrid/Onsite).")
    currency: str = Field(default="USD", description="Reporting currency.")
    target_posting_count: int = Field(default=25, ge=5, le=500, description="Desired number of postings.")
    max_days_old: int = Field(default=30, ge=1, le=365, description="Lookback window in days.")
    radius_km: Optional[int] = Field(default=None, ge=1, le=200, description="Search radius in km if supported.")
    contract_type: Optional[str] = Field(default=None, description="permanent or contract filter.")
    full_time_only: Optional[bool] = Field(default=None, description="Filter to full-time positions.")
    broadening_notes: List[str] = Field(
        default_factory=list, description="Log of automatic broadening adjustments applied."
    )
    rationale: str = Field(default="", description="Why these titles and filters were chosen.")


class SkillInsight(BaseModel):
    """Aggregated frequency and evidence for an extracted skill."""

    skill: str
    category: Literal["technical", "soft"]
    count: int = Field(..., ge=0)
    percentage: float = Field(..., ge=0.0, le=100.0)
    supporting_posting_ids: List[str] = Field(default_factory=list)


class CompensationAnalysis(BaseModel):
    """Deterministic salary statistics derived strictly from observed/documented data."""

    currency: str
    total_postings: int = Field(..., ge=0)
    disclosed_count: int = Field(..., ge=0)
    disclosure_rate: float = Field(..., ge=0.0, le=100.0)
    annualized_sample_size: int = Field(..., ge=0)
    observed_only_count: int = Field(default=0, ge=0)
    predicted_only_count: int = Field(default=0, ge=0)
    incomparable_period_count: int = Field(default=0, ge=0)
    min_salary: Optional[float] = None
    max_salary: Optional[float] = None
    median_salary: Optional[float] = None
    p25_salary: Optional[float] = None
    p75_salary: Optional[float] = None
    middle_50_range: Optional[str] = None
    period_breakdown: Dict[str, int] = Field(default_factory=dict)
    sample_sufficient: bool = False
    notes: List[str] = Field(default_factory=list)


class DemandAnalysis(BaseModel):
    """Deterministic posting volume, employer concentration, and recency metrics."""

    total_fetched: int = Field(..., ge=0)
    unique_postings: int = Field(..., ge=0)
    recent_postings_7d: int = Field(default=0, ge=0)
    recent_postings_30d: int = Field(default=0, ge=0)
    employers_count: int = Field(default=0, ge=0)
    top_employers: List[Dict[str, Any]] = Field(default_factory=list)
    employer_distribution: Dict[str, int] = Field(default_factory=dict)
    posting_date_distribution: Dict[str, int] = Field(default_factory=dict)


class MarketInsight(BaseModel):
    """Evidence-backed analytical insight with explicit confidence tag."""

    finding: str = Field(..., min_length=3)
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    supporting_count: int = Field(..., ge=0)
    supporting_posting_ids: List[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=5)


class Recommendation(BaseModel):
    """Actionable recruiting recommendation derived from market evidence."""

    suggested_job_title: str
    recommended_salary_band: str
    top_skills_to_emphasize: List[str] = Field(default_factory=list)
    rationale: str = Field(default="")


class HiringOutlook(BaseModel):
    """Reasoned market competitiveness classification."""

    classification: Literal["Favourable", "Competitive", "Hard to fill"]
    explanation: str = Field(..., min_length=5)
    evidence_summary: str = Field(default="")
    caveat: str = Field(
        default="Job-posting counts are a market signal only and do not directly measure available candidate supply."
    )


class RunNotes(BaseModel):
    """Audit trail of questions, retries, assumptions, and limitations."""

    questions_asked: List[str] = Field(default_factory=list)
    answers_received: Dict[str, Any] = Field(default_factory=dict)
    postings_fetched: int = Field(default=0, ge=0)
    unique_postings: int = Field(default=0, ge=0)
    search_retries: int = Field(default=0, ge=0, le=2)
    assumptions: List[str] = Field(default_factory=list)
    data_limitations: List[str] = Field(default_factory=list)
    api_errors: List[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete validated recruitment market intelligence report."""

    role: str
    location: str
    country: str
    generated_at: str
    summary: str = Field(..., min_length=10)
    demand_analysis: DemandAnalysis
    compensation_analysis: CompensationAnalysis
    top_technical_skills: List[SkillInsight] = Field(default_factory=list)
    top_soft_skills: List[SkillInsight] = Field(default_factory=list)
    insights: List[MarketInsight] = Field(default_factory=list)
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    data_source: str = Field(default="Adzuna Jobs API")
