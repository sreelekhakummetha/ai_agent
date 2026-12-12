"""Centralized configuration for the Talent Market Scout Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class ConfidenceThresholds:
    """Configurable thresholds for insight confidence tagging.

    Note: These are explicit application heuristics based on sample count and
    supporting posting share, not universal industry standards.
    """

    high_min_postings: int = 15
    high_min_ratio: float = 0.25
    medium_min_postings: int = 5
    medium_min_ratio: float = 0.10
    min_salary_sample_size: int = 5


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"

    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "").strip()
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "").strip()
    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"

    default_target_postings: int = _get_int("DEFAULT_TARGET_POSTINGS", 25)
    min_sufficient_postings: int = _get_int("MIN_SUFFICIENT_POSTINGS", 5)
    max_search_retries: int = min(_get_int("MAX_SEARCH_RETRIES", 2), 2)
    batch_analysis_threshold: int = _get_int("BATCH_ANALYSIS_THRESHOLD", 200)
    batch_size: int = _get_int("BATCH_SIZE", 50)
    api_timeout_seconds: int = _get_int("API_TIMEOUT_SECONDS", 15)
    log_level: str = os.getenv("LOG_LEVEL", "INFO").strip() or "INFO"

    outputs_dir: Path = BASE_DIR / "outputs"
    briefs_dir: Path = BASE_DIR / "outputs" / "briefs"
    charts_dir: Path = BASE_DIR / "outputs" / "charts"
    samples_dir: Path = BASE_DIR / "samples"

    confidence: ConfidenceThresholds = ConfidenceThresholds(
        high_min_postings=_get_int("CONFIDENCE_HIGH_MIN_POSTINGS", 15),
        high_min_ratio=_get_float("CONFIDENCE_HIGH_MIN_RATIO", 0.25),
        medium_min_postings=_get_int("CONFIDENCE_MEDIUM_MIN_POSTINGS", 5),
        medium_min_ratio=_get_float("CONFIDENCE_MEDIUM_MIN_RATIO", 0.10),
        min_salary_sample_size=_get_int("SALARY_MIN_SAMPLE_SIZE", 5),
    )


SUPPORTED_COUNTRIES: dict[str, dict[str, str]] = {
    "in": {"name": "India", "currency": "INR"},
    "us": {"name": "United States", "currency": "USD"},
    "gb": {"name": "United Kingdom", "currency": "GBP"},
    "ca": {"name": "Canada", "currency": "CAD"},
    "au": {"name": "Australia", "currency": "AUD"},
    "de": {"name": "Germany", "currency": "EUR"},
    "fr": {"name": "France", "currency": "EUR"},
    "nl": {"name": "Netherlands", "currency": "EUR"},
    "sg": {"name": "Singapore", "currency": "SGD"},
    "pl": {"name": "Poland", "currency": "PLN"},
    "br": {"name": "Brazil", "currency": "BRL"},
    "za": {"name": "South Africa", "currency": "ZAR"},
}


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini",
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        default_target_postings=_get_int("DEFAULT_TARGET_POSTINGS", 25),
        min_sufficient_postings=_get_int("MIN_SUFFICIENT_POSTINGS", 5),
        max_search_retries=min(_get_int("MAX_SEARCH_RETRIES", 2), 2),
        batch_analysis_threshold=_get_int("BATCH_ANALYSIS_THRESHOLD", 200),
        batch_size=_get_int("BATCH_SIZE", 50),
        api_timeout_seconds=_get_int("API_TIMEOUT_SECONDS", 15),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip() or "INFO",
    )
