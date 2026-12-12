"""Deterministic salary period detection, normalization, and statistical analysis."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from agent.schemas import CompensationAnalysis, JobPosting


HOURS_PER_YEAR = 2080.0
MONTHS_PER_YEAR = 12.0

_HOURLY_PATTERN = re.compile(r"\b(per\s+hour|/\s*hr|/\s*hour|hourly|an\s+hour)\b", re.IGNORECASE)
_MONTHLY_PATTERN = re.compile(r"\b(per\s+month|/\s*mo|/\s*month|monthly|a\s+month)\b", re.IGNORECASE)
_ANNUAL_PATTERN = re.compile(r"\b(per\s+annum|per\s+year|/\s*yr|/\s*year|annually|annual|p\.a\.|lpa)\b", re.IGNORECASE)


def detect_salary_period(
    salary_min: Optional[float],
    salary_max: Optional[float],
    description: str = "",
    currency: str = "USD",
) -> Tuple[str, Optional[str]]:
    """Detect salary period conservatively without guessing ambiguous figures.

    Returns (period, assumption_note).
    """
    if salary_min is None and salary_max is None:
        return "unknown", None

    ref = salary_max if salary_max is not None else salary_min
    assert ref is not None

    if _HOURLY_PATTERN.search(description or ""):
        # Confirm magnitude isn't obviously already annual
        if ref <= 500:
            return "hourly", "Converted hourly rate to annual using 2,080 hours/year (40 hrs/wk x 52 wks)."
        return "unknown", "Text mentions hourly, but numeric value exceeds typical hourly bounds; kept unnormalized."

    if _MONTHLY_PATTERN.search(description or ""):
        if ref <= 50000:
            return "monthly", "Converted monthly rate to annual using 12 months/year."
        return "unknown", "Text mentions monthly, but numeric value is ambiguous; kept unnormalized."

    if _ANNUAL_PATTERN.search(description or ""):
        return "annual", None

    # Adzuna generally returns annualized salaries for full-time listings above currency-specific floors
    annual_floors = {
        "INR": 100000.0,
        "USD": 15000.0,
        "GBP": 12000.0,
        "EUR": 12000.0,
        "CAD": 15000.0,
        "AUD": 18000.0,
        "SGD": 15000.0,
    }
    floor = annual_floors.get(currency.upper(), 10000.0)
    if ref >= floor:
        return "annual", "Treated Adzuna posting salary above annual floor as annual compensation."

    return "unknown", "Salary period could not be verified (likely hourly/daily/stipend); excluded from annual stats."


def annualize_salary_pair(
    salary_min: Optional[float],
    salary_max: Optional[float],
    period: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Convert observed salary bounds to annual figures only when period basis is known."""
    if period == "annual":
        return salary_min, salary_max
    if period == "monthly":
        return (
            round(salary_min * MONTHS_PER_YEAR, 2) if salary_min is not None else None,
            round(salary_max * MONTHS_PER_YEAR, 2) if salary_max is not None else None,
        )
    if period == "hourly":
        return (
            round(salary_min * HOURS_PER_YEAR, 2) if salary_min is not None else None,
            round(salary_max * HOURS_PER_YEAR, 2) if salary_max is not None else None,
        )
    return None, None


def compute_percentile(sorted_values: List[float], percentile: float) -> Optional[float]:
    """Compute linear-interpolated percentile on a pre-sorted list of floats."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    k = (len(sorted_values) - 1) * (percentile / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_values[int(k)], 2)
    d0 = sorted_values[f] * (c - k)
    d1 = sorted_values[c] * (k - f)
    return round(d0 + d1, 2)


def _format_currency(amount: Optional[float], currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def analyze_compensation(
    postings: List[JobPosting],
    currency: str = "USD",
    min_sample_size: int = 5,
    include_predicted: bool = False,
) -> CompensationAnalysis:
    """Compute deterministic compensation statistics from normalized postings.

    By default, observed salaries are kept distinct from Adzuna predicted salaries.
    If observed annual salaries are empty, predicted ones are counted separately
    and never silently mixed into observed statistics unless explicitly enabled.
    """
    total = len(postings)
    disclosed = [p for p in postings if p.salary_min is not None or p.salary_max is not None]
    disclosed_count = len(disclosed)
    disclosure_rate = round((disclosed_count / total) * 100.0, 2) if total > 0 else 0.0

    period_breakdown: Dict[str, int] = {}
    observed_midpoints: List[float] = []
    observed_mins: List[float] = []
    observed_maxs: List[float] = []
    observed_only_count = 0
    predicted_only_count = 0
    incomparable_count = 0
    notes: List[str] = []

    for p in disclosed:
        period_breakdown[p.salary_period] = period_breakdown.get(p.salary_period, 0) + 1
        if p.salary_is_predicted:
            predicted_only_count += 1
            if not include_predicted:
                continue
        else:
            observed_only_count += 1

        if p.annual_salary_min is None and p.annual_salary_max is None:
            incomparable_count += 1
            continue

        s_min = p.annual_salary_min if p.annual_salary_min is not None else p.annual_salary_max
        s_max = p.annual_salary_max if p.annual_salary_max is not None else p.annual_salary_min
        assert s_min is not None and s_max is not None
        observed_mins.append(s_min)
        observed_maxs.append(s_max)
        observed_midpoints.append((s_min + s_max) / 2.0)

    if predicted_only_count > 0 and not include_predicted:
        notes.append(
            f"Excluded {predicted_only_count} predicted/estimated salary record(s) from observed statistics."
        )
    if incomparable_count > 0:
        notes.append(
            f"Kept {incomparable_count} posting(s) with unknown/incomparable salary periods separate."
        )

    sample_size = len(observed_midpoints)
    sample_sufficient = sample_size >= min_sample_size

    if sample_size == 0:
        notes.append("No comparable observed annual salary disclosures available in retrieved postings.")
        return CompensationAnalysis(
            currency=currency,
            total_postings=total,
            disclosed_count=disclosed_count,
            disclosure_rate=disclosure_rate,
            annualized_sample_size=0,
            observed_only_count=observed_only_count,
            predicted_only_count=predicted_only_count,
            incomparable_period_count=incomparable_count,
            period_breakdown=period_breakdown,
            sample_sufficient=False,
            notes=notes,
        )

    sorted_mids = sorted(observed_midpoints)
    min_sal = round(min(observed_mins), 2)
    max_sal = round(max(observed_maxs), 2)
    med_sal = round(float(median(sorted_mids)), 2)
    p25 = compute_percentile(sorted_mids, 25.0)
    p75 = compute_percentile(sorted_mids, 75.0)
    mid_range = f"{_format_currency(p25, currency)} - {_format_currency(p75, currency)}"

    if not sample_sufficient:
        notes.append(
            f"Salary sample size is small ({sample_size} < {min_sample_size}); interpret percentiles as directional only."
        )

    return CompensationAnalysis(
        currency=currency,
        total_postings=total,
        disclosed_count=disclosed_count,
        disclosure_rate=disclosure_rate,
        annualized_sample_size=sample_size,
        observed_only_count=observed_only_count,
        predicted_only_count=predicted_only_count,
        incomparable_period_count=incomparable_count,
        min_salary=min_sal,
        max_salary=max_sal,
        median_salary=med_sal,
        p25_salary=p25,
        p75_salary=p75,
        middle_50_range=mid_range,
        period_breakdown=period_breakdown,
        sample_sufficient=sample_sufficient,
        notes=notes,
    )
