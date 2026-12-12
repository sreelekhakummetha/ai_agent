"""Job posting deduplication using Job ID and normalized secondary signals."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from agent.schemas import JobPosting
from utils.normalization import (
    canonicalize_url,
    normalize_company,
    normalize_location,
    normalize_title,
)


def deduplicate_postings(postings: List[JobPosting]) -> Tuple[List[JobPosting], Dict[str, int]]:
    """Remove duplicate job postings while preserving distinct opportunities.

    Deduplication priority:
    1. Exact `job_id` match.
    2. Canonical posting URL match (when non-empty).
    3. Exact composite match on `(normalized_title, normalized_company, normalized_location)`
       only when both company and location are known (non-empty), so distinct jobs with
       similar titles across different employers/locations are never collapsed.
    """
    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    seen_composite: Set[Tuple[str, str, str]] = set()

    unique: List[JobPosting] = []
    removed_by_id = 0
    removed_by_url = 0
    removed_by_composite = 0

    for posting in postings:
        pid = posting.job_id.strip()
        if pid in seen_ids:
            removed_by_id += 1
            continue

        c_url = canonicalize_url(posting.url)
        if c_url and c_url in seen_urls:
            removed_by_url += 1
            continue

        n_title = posting.normalized_title or normalize_title(posting.title)
        n_company = posting.normalized_company or normalize_company(posting.company)
        n_location = posting.normalized_location or normalize_location(posting.location)

        composite_key: Tuple[str, str, str] | None = None
        if n_title and n_company and n_location:
            composite_key = (n_title, n_company, n_location)
            if composite_key in seen_composite:
                removed_by_composite += 1
                continue

        seen_ids.add(pid)
        if c_url:
            seen_urls.add(c_url)
        if composite_key is not None:
            seen_composite.add(composite_key)
        unique.append(posting)

    stats = {
        "input_count": len(postings),
        "unique_count": len(unique),
        "duplicates_removed": len(postings) - len(unique),
        "removed_by_id": removed_by_id,
        "removed_by_url": removed_by_url,
        "removed_by_composite": removed_by_composite,
    }
    return unique, stats
