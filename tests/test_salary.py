"""Tests for salary period detection, annualization, missing values, and percentiles."""

from __future__ import annotations

from agent.schemas import JobPosting
from utils.salary_utils import analyze_compensation, annualize_salary_pair, detect_salary_period


def test_salary_calculations_and_percentiles() -> None:
    postings = [
        JobPosting(
            job_id=f"j-{i}",
            title="Python Developer",
            annual_salary_min=float(sal),
            annual_salary_max=float(sal),
            salary_min=float(sal),
            salary_max=float(sal),
            salary_period="annual",
            salary_is_predicted=False,
            currency="USD",
        )
        for i, sal in enumerate([80000, 100000, 120000, 140000, 160000], start=1)
    ]
    comp = analyze_compensation(postings, currency="USD", min_sample_size=5)
    assert comp.total_postings == 5
    assert comp.disclosed_count == 5
    assert comp.disclosure_rate == 100.0
    assert comp.annualized_sample_size == 5
    assert comp.min_salary == 80000.0
    assert comp.max_salary == 160000.0
    assert comp.median_salary == 120000.0
    assert comp.p25_salary == 100000.0
    assert comp.p75_salary == 140000.0
    assert comp.sample_sufficient is True
    assert comp.middle_50_range == "USD 100,000 - USD 140,000"


def test_missing_salary_values_are_never_invented() -> None:
    postings = [
        JobPosting(job_id="1", title="Data Analyst", currency="INR"),
        JobPosting(job_id="2", title="Data Analyst", currency="INR"),
        JobPosting(
            job_id="3",
            title="Data Analyst",
            salary_min=900000,
            salary_max=1100000,
            annual_salary_min=900000,
            annual_salary_max=1100000,
            salary_period="annual",
            salary_is_predicted=True,  # predicted should stay separate from observed!
            currency="INR",
        ),
    ]
    comp = analyze_compensation(postings, currency="INR", min_sample_size=5)
    assert comp.disclosed_count == 1
    assert comp.predicted_only_count == 1
    assert comp.annualized_sample_size == 0
    assert comp.median_salary is None
    assert comp.sample_sufficient is False


def test_salary_period_detection_and_conversion() -> None:
    p_hr, _ = detect_salary_period(50, 60, "Contract rate $50 - $60 per hour", "USD")
    assert p_hr == "hourly"
    ann_min, ann_max = annualize_salary_pair(50, 60, p_hr)
    assert ann_min == 50 * 2080
    assert ann_max == 60 * 2080

    p_mo, _ = detect_salary_period(4000, 5000, "Salary 4000-5000 per month", "USD")
    assert p_mo == "monthly"
    m_min, m_max = annualize_salary_pair(4000, 5000, p_mo)
    assert m_min == 48000.0
    assert m_max == 60000.0

    p_unk, _ = detect_salary_period(500, 600, "Competitive stipend", "USD")
    assert p_unk == "unknown"
    assert annualize_salary_pair(500, 600, p_unk) == (None, None)
