"""Tests for Adzuna API normalization, error handling, empty responses, and tool calling."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import requests

from tools.adzuna_tool import search_jobs
from tools.search_utils import AdzunaAPIError, AdzunaClient, normalize_adzuna_record


def test_adzuna_response_normalization() -> None:
    raw = {
        "id": "998877",
        "title": "Senior Python Developer",
        "company": {"display_name": "Nimbus Tech Pvt Ltd"},
        "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
        "description": "Build APIs with Python, FastAPI, Docker, and AWS.",
        "salary_min": 1800000,
        "salary_max": 2400000,
        "salary_is_predicted": "0",
        "contract_type": "permanent",
        "contract_time": "full_time",
        "redirect_url": "https://www.adzuna.in/details/998877",
        "created": "2026-12-10T09:30:00Z",
    }
    posting = normalize_adzuna_record(raw, country="in", currency="INR")
    assert posting.job_id == "998877"
    assert posting.company == "Nimbus Tech Pvt Ltd"
    assert posting.normalized_company == "nimbus tech"
    assert posting.salary_period == "annual"
    assert posting.annual_salary_min == 1800000.0
    assert posting.source == "adzuna"
    assert posting.raw_record == raw


def test_adzuna_empty_api_response() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"count": 0, "results": []}
    mock_session.get.return_value = mock_resp

    client = AdzunaClient(app_id="test_id", app_key="test_key", session=mock_session)
    res = client.search_page(role="Obscure Astronaut", location="Bangalore", country="in")
    assert res["count"] == 0
    assert res["postings"] == []


def test_adzuna_http_error_and_retry_backoff(monkeypatch) -> None:
    monkeypatch.setattr("tools.search_utils.time.sleep", lambda *_args, **_kwargs: None)
    mock_session = MagicMock(spec=requests.Session)

    resp_429 = MagicMock()
    resp_429.status_code = 429
    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {
        "count": 1,
        "results": [
            {
                "id": "555",
                "title": "Data Analyst",
                "company": {"display_name": "Alpha"},
                "location": {"display_name": "Austin"},
                "description": "SQL and Python",
            }
        ],
    }
    mock_session.get.side_effect = [resp_429, resp_200]

    client = AdzunaClient(app_id="test_id", app_key="test_key", max_retries=2, session=mock_session)
    res = client.search_page(role="Data Analyst", location="Austin", country="us")
    assert len(res["postings"]) == 1
    assert mock_session.get.call_count == 2


def test_adzuna_auth_failure_does_not_retry() -> None:
    mock_session = MagicMock(spec=requests.Session)
    resp_401 = MagicMock()
    resp_401.status_code = 401
    mock_session.get.return_value = resp_401

    client = AdzunaClient(app_id="bad_id", app_key="bad_key", max_retries=2, session=mock_session)
    try:
        client.search_page(role="Python Developer", location="London", country="gb")
        assert False, "Expected AdzunaAPIError"
    except AdzunaAPIError as exc:
        assert exc.status_code == 401
        assert mock_session.get.call_count == 1


def test_search_jobs_langchain_tool_handles_missing_credentials(monkeypatch) -> None:
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    output_str = search_jobs.invoke({"role": "Data Analyst", "location": "Bangalore", "country": "in"})
    payload: dict[str, Any] = json.loads(output_str)
    assert payload["status"] == "error"
    assert payload["fetched_count"] == 0
    assert payload["postings"] == []
    assert "not configured" in payload["error"].lower()
