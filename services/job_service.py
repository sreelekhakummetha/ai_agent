"""Job retrieval parsing and pagination helpers."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Tuple

from langchain_core.messages import ToolMessage

from agent.schemas import JobPosting

logger = logging.getLogger(__name__)


def parse_tool_messages(tool_messages: List[ToolMessage]) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Parse JSON payloads returned by the search_jobs tool into JobPosting dicts.

    Returns:
        (postings_dicts, error_messages, max_total_available_reported)
    """
    postings: List[Dict[str, Any]] = []
    errors: List[str] = []
    max_available = 0

    for msg in tool_messages:
        content = msg.content
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
        try:
            payload = json.loads(str(content))
        except Exception as exc:
            errors.append(f"Failed to parse tool output JSON: {exc}")
            continue

        status = payload.get("status")
        if payload.get("error"):
            errors.append(str(payload["error"]))

        total_avail = int(payload.get("total_available") or 0)
        if total_avail > max_available:
            max_available = total_avail

        if status in ("ok", "empty"):
            for item in payload.get("postings") or []:
                try:
                    validated = JobPosting.model_validate(item)
                    postings.append(validated.model_dump())
                except Exception as exc:
                    logger.warning("Skipping invalid normalized JobPosting from tool output: %s", exc)

    return postings, errors, max_available
