"""Optional live integration test against the real Adzuna API."""

from __future__ import annotations

import pytest

from tools.search_utils import AdzunaClient


@pytest.mark.skipif(
    not AdzunaClient().is_configured(),
    reason="Live Adzuna API credentials not configured in .env.",
)
def test_live_adzuna_api_search() -> None:
    client = AdzunaClient()
    result = client.search_page(role="Data Analyst", location="Bangalore", country="in", page=1, results_per_page=5)
    assert "postings" in result
    assert isinstance(result["postings"], list)
