"""Adzuna API HTTP client, response normalization, and test-only mock adapter."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from agent.schemas import JobPosting
from config import SUPPORTED_COUNTRIES, get_settings
from utils.normalization import (
    clean_text,
    normalize_company,
    normalize_iso_date,
    normalize_location,
    normalize_title,
)
from utils.salary_utils import annualize_salary_pair, detect_salary_period

logger = logging.getLogger(__name__)


class AdzunaAPIError(Exception):
    """Raised when the Adzuna API returns an unrecoverable or auth error."""

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def infer_country_and_currency(location: str, explicit_country: Optional[str] = None) -> Tuple[str, str]:
    """Infer Adzuna two-letter country code and currency from explicit code or location text."""
    if explicit_country and explicit_country.strip().lower() in SUPPORTED_COUNTRIES:
        code = explicit_country.strip().lower()
        return code, SUPPORTED_COUNTRIES[code]["currency"]

    loc = (location or "").lower()
    india_hints = ("bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai", "india", "noida", "gurgaon")
    uk_hints = ("london", "manchester", "birmingham", "uk", "united kingdom", "scotland", "edinburgh")
    ca_hints = ("toronto", "vancouver", "montreal", "canada", "ontario", "ottawa")
    au_hints = ("sydney", "melbourne", "brisbane", "australia")
    sg_hints = ("singapore",)
    de_hints = ("berlin", "munich", "frankfurt", "germany")

    if any(h in loc for h in india_hints):
        return "in", "INR"
    if any(h in loc for h in uk_hints):
        return "gb", "GBP"
    if any(h in loc for h in ca_hints):
        return "ca", "CAD"
    if any(h in loc for h in au_hints):
        return "au", "AUD"
    if any(h in loc for h in sg_hints):
        return "sg", "SGD"
    if any(h in loc for h in de_hints):
        return "de", "EUR"
    return "us", "USD"


def normalize_adzuna_record(
    raw: Dict[str, Any],
    country: str = "us",
    currency: Optional[str] = None,
    source: str = "adzuna",
) -> JobPosting:
    """Convert a raw Adzuna job JSON item into a validated JobPosting model."""
    resolved_currency = currency or SUPPORTED_COUNTRIES.get(country.lower(), {}).get("currency", "USD")

    job_id = str(raw.get("id") or raw.get("adref") or "").strip()
    if not job_id:
        raise ValueError("Adzuna record missing job identifier ('id').")

    title = clean_text(raw.get("title"), "Untitled Role")
    company_obj = raw.get("company") or {}
    company_name = clean_text(
        company_obj.get("display_name") if isinstance(company_obj, dict) else str(company_obj),
        "Unknown Employer",
    )

    loc_obj = raw.get("location") or {}
    if isinstance(loc_obj, dict):
        location_str = clean_text(loc_obj.get("display_name"), "")
        if not location_str and isinstance(loc_obj.get("area"), list):
            location_str = ", ".join(str(x) for x in loc_obj["area"] if x)
    else:
        location_str = clean_text(str(loc_obj), "")
    if not location_str:
        location_str = "Unknown Location"

    description = clean_text(raw.get("description"), "")

    def _to_float(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            num = float(val)
            return num if num >= 0 else None
        except (TypeError, ValueError):
            return None

    salary_min = _to_float(raw.get("salary_min"))
    salary_max = _to_float(raw.get("salary_max"))
    if salary_min is not None and salary_max is not None and salary_max < salary_min:
        salary_min, salary_max = salary_max, salary_min

    is_pred_raw = raw.get("salary_is_predicted", "0")
    salary_is_predicted = str(is_pred_raw).strip().lower() in {"1", "true", "yes"}

    period, _ = detect_salary_period(salary_min, salary_max, description, resolved_currency)
    annual_min, annual_max = annualize_salary_pair(salary_min, salary_max, period)

    contract_type = clean_text(raw.get("contract_type"), "") or None
    contract_time = clean_text(raw.get("contract_time"), "") or None
    url = clean_text(raw.get("redirect_url"), "") or None
    created_at = normalize_iso_date(raw.get("created"))

    return JobPosting(
        job_id=job_id,
        title=title,
        normalized_title=normalize_title(title),
        company=company_name,
        normalized_company=normalize_company(company_name),
        location=location_str,
        normalized_location=normalize_location(location_str),
        country=country.lower(),
        description=description,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=salary_is_predicted,
        salary_period=period,  # type: ignore[arg-type]
        annual_salary_min=annual_min,
        annual_salary_max=annual_max,
        currency=resolved_currency,
        contract_type=contract_type,
        contract_time=contract_time,
        url=url,
        created_at=created_at,
        source="mock" if source == "mock" else "adzuna",
        raw_record=raw,
    )


class AdzunaClient:
    """Official Adzuna Jobs API client with retries, backoff, and error handling."""

    def __init__(
        self,
        app_id: Optional[str] = None,
        app_key: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        settings = get_settings()
        self.app_id = app_id if app_id is not None else settings.adzuna_app_id
        self.app_key = app_key if app_key is not None else settings.adzuna_app_key
        self.base_url = settings.adzuna_base_url
        self.timeout_seconds = timeout_seconds or settings.api_timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.session = session or requests.Session()

    def is_configured(self) -> bool:
        """Return True if Adzuna API credentials are present and non-placeholder."""
        if not self.app_id or not self.app_key:
            return False
        if "your_adzuna" in self.app_id.lower() or "your_adzuna" in self.app_key.lower():
            return False
        return True

    def search_page(
        self,
        role: str,
        location: str,
        country: str = "us",
        page: int = 1,
        results_per_page: int = 25,
        radius_km: Optional[int] = None,
        max_days_old: Optional[int] = 30,
        contract_type: Optional[str] = None,
        full_time_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Fetch a single page of live job postings from the Adzuna API."""
        if not self.is_configured():
            raise AdzunaAPIError(
                "Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are not configured.",
                status_code=401,
                retryable=False,
            )

        country_code = (country or "us").strip().lower()
        if country_code not in SUPPORTED_COUNTRIES:
            raise AdzunaAPIError(
                f"Unsupported Adzuna country code '{country_code}'. Supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}.",
                status_code=400,
                retryable=False,
            )

        page_num = max(1, int(page))
        per_page = max(1, min(int(results_per_page), 50))
        url = f"{self.base_url}/{country_code}/search/{page_num}"

        params: Dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": per_page,
            "what": clean_text(role, ""),
            "where": clean_text(location, ""),
            "content-type": "application/json",
        }
        if max_days_old is not None and max_days_old > 0:
            params["max_days_old"] = int(max_days_old)
        if radius_km is not None and radius_km > 0:
            params["distance"] = int(radius_km)
        if contract_type == "permanent":
            params["permanent"] = 1
        elif contract_type == "contract":
            params["contract"] = 1
        if full_time_only is True:
            params["full_time"] = 1

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code in (401, 403):
                    raise AdzunaAPIError(
                        f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID and ADZUNA_APP_KEY.",
                        status_code=resp.status_code,
                        retryable=False,
                    )
                if resp.status_code == 429:
                    raise AdzunaAPIError(
                        "Adzuna API rate limit exceeded (HTTP 429).",
                        status_code=429,
                        retryable=True,
                    )
                if resp.status_code >= 500:
                    raise AdzunaAPIError(
                        f"Adzuna API server error (HTTP {resp.status_code}).",
                        status_code=resp.status_code,
                        retryable=True,
                    )
                if resp.status_code >= 400:
                    raise AdzunaAPIError(
                        f"Adzuna API client error (HTTP {resp.status_code}): {resp.text[:250]}",
                        status_code=resp.status_code,
                        retryable=False,
                    )

                payload = resp.json()
                raw_results = payload.get("results") or []
                currency = SUPPORTED_COUNTRIES[country_code]["currency"]
                postings: List[JobPosting] = []
                for item in raw_results:
                    try:
                        postings.append(normalize_adzuna_record(item, country=country_code, currency=currency))
                    except Exception as exc:
                        logger.warning("Skipping malformed Adzuna record: %s", exc)

                return {
                    "count": int(payload.get("count") or len(postings)),
                    "mean_salary": payload.get("mean"),
                    "page": page_num,
                    "postings": postings,
                }

            except AdzunaAPIError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= self.max_retries:
                    raise
            except requests.Timeout as exc:
                last_exc = AdzunaAPIError(
                    f"Adzuna API request timed out after {self.timeout_seconds}s.",
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    raise last_exc from exc
            except requests.RequestException as exc:
                last_exc = AdzunaAPIError(f"Network error calling Adzuna API: {exc}", retryable=True)
                if attempt >= self.max_retries:
                    raise last_exc from exc

            sleep_seconds = self.backoff_base_seconds * (2 ** attempt)
            logger.info("Retrying Adzuna API in %.1fs (attempt %d/%d)...", sleep_seconds, attempt + 1, self.max_retries)
            time.sleep(sleep_seconds)

        raise last_exc or AdzunaAPIError("Unknown Adzuna API failure.")


class MockJobDataAdapter:
    """Test-only adapter that creates clearly labeled mock Adzuna-formatted records.

    Never mix mock records into live reports without explicit `source="mock"` labeling.
    """

    @staticmethod
    def build_sample_raw_records(
        role: str = "Data Analyst",
        location: str = "Bangalore",
        count: int = 10,
        base_salary: float = 900000.0,
    ) -> List[Dict[str, Any]]:
        companies = [
            "Acme Analytics Pvt Ltd",
            "DataBridge Systems",
            "FinPulse Technologies",
            "CloudScale India",
            "Nimbus Retail",
            "Vertex Dynamics",
            "Horizon AI Labs",
            "Quantix Solutions",
            "BluePeak Software",
            "Stratos Digital",
            "CoreStack Global",
            "AstraWorks",
        ]
        tracks = [
            "Core Platform",
            "Data Engineering",
            "Product Analytics",
            "Cloud Infrastructure",
            "Growth Systems",
            "Enterprise Solutions",
            "Automation",
            "Risk & Compliance",
            "Customer Intelligence",
            "Payments",
            "Supply Chain",
            "Search & Ranking",
            "Developer Tools",
            "Operations",
            "Applied AI",
            "Reporting",
            "Billing Systems",
            "Trust & Safety",
            "Mobile Backend",
            "Security",
        ]
        skills_snippets = [
            "Strong Python, SQL, PostgreSQL, Tableau, and communication skills required.",
            "Experience with SQL, Excel, Power BI, Python, and stakeholder management.",
            "Looking for Pandas, SQL, AWS, Airflow, problem solving, and teamwork.",
            "Must know Python, Looker, data modeling, A/B testing, and presentation skills.",
            "Requires SQL, Docker, ETL, JavaScript, collaboration, and critical thinking.",
        ]
        records: List[Dict[str, Any]] = []
        for idx in range(count):
            sal_min = base_salary + (idx % 5) * 100000
            sal_max = sal_min + 350000
            has_salary = idx % 4 != 3
            prefix = "Senior " if idx % 3 == 0 else ""
            track = tracks[(idx // len(companies)) % len(tracks)]
            records.append(
                {
                    "id": f"mock-{idx + 1:04d}",
                    "title": f"{prefix}{role} - {track}",
                    "company": {"display_name": companies[idx % len(companies)]},
                    "location": {"display_name": location, "area": [location]},
                    "description": f"Hiring {role} in {location}. {skills_snippets[idx % len(skills_snippets)]}",
                    "salary_min": sal_min if has_salary else None,
                    "salary_max": sal_max if has_salary else None,
                    "salary_is_predicted": "0",
                    "contract_type": "permanent",
                    "contract_time": "full_time",
                    "redirect_url": f"https://example.org/jobs/mock-{idx + 1:04d}?utm_source=test",
                    "created": f"2026-12-{(idx % 10) + 1:02d}T10:00:00Z",
                }
            )
        return records

    @classmethod
    def get_normalized_postings(
        cls,
        role: str = "Data Analyst",
        location: str = "Bangalore",
        country: str = "in",
        count: int = 10,
        base_salary: float = 900000.0,
    ) -> List[JobPosting]:
        currency = SUPPORTED_COUNTRIES.get(country, {}).get("currency", "USD")
        raw = cls.build_sample_raw_records(role=role, location=location, count=count, base_salary=base_salary)
        return [normalize_adzuna_record(r, country=country, currency=currency, source="mock") for r in raw]
