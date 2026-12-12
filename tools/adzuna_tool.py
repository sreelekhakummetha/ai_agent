"""LangChain @tool definition for querying the official Adzuna Jobs API."""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool

from tools.search_utils import AdzunaAPIError, AdzunaClient


@tool
def search_jobs(
    role: str,
    location: str,
    country: str = "us",
    page: int = 1,
    results_per_page: int = 25,
    radius_km: Optional[int] = None,
    max_days_old: int = 30,
    contract_type: Optional[str] = None,
    full_time_only: Optional[bool] = None,
) -> str:
    """Search real job postings via the official Adzuna Jobs API.

    Args:
        role: Job title or search keywords (e.g., "Python Developer").
        location: City, state, or region (e.g., "Bangalore" or "Austin, Texas").
        country: Two-letter Adzuna country code ("us", "in", "gb", "ca", "au", "de", etc.).
        page: 1-based pagination page index.
        results_per_page: Number of postings per page (1 to 50).
        radius_km: Optional search radius in kilometers.
        max_days_old: Lookback window in days (default 30).
        contract_type: Optional filter ("permanent" or "contract").
        full_time_only: Optional boolean to filter full-time postings.

    Returns:
        JSON string containing status, total_available, fetched_count, postings, and error (if any).
    """
    client = AdzunaClient()
    try:
        result = client.search_page(
            role=role,
            location=location,
            country=country,
            page=page,
            results_per_page=results_per_page,
            radius_km=radius_km,
            max_days_old=max_days_old,
            contract_type=contract_type,
            full_time_only=full_time_only,
        )
        serialized_postings = [p.model_dump() for p in result["postings"]]
        return json.dumps(
            {
                "status": "ok" if serialized_postings else "empty",
                "total_available": result["count"],
                "page": result["page"],
                "fetched_count": len(serialized_postings),
                "postings": serialized_postings,
                "error": None,
            }
        )
    except AdzunaAPIError as exc:
        return json.dumps(
            {
                "status": "error",
                "total_available": 0,
                "page": page,
                "fetched_count": 0,
                "postings": [],
                "error": str(exc),
                "status_code": exc.status_code,
            }
        )
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "total_available": 0,
                "page": page,
                "fetched_count": 0,
                "postings": [],
                "error": f"Unexpected tool failure: {exc}",
            }
        )
