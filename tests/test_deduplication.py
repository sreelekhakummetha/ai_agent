"""Tests for job deduplication and skill normalization."""

from __future__ import annotations

from agent.schemas import JobPosting
from utils.deduplication import deduplicate_postings
from utils.normalization import extract_skills_from_text, merge_skill_counts, normalize_skill_name


def test_duplicate_removal_by_id_url_and_composite() -> None:
    p1 = JobPosting(
        job_id="101",
        title="Python Developer",
        normalized_title="python developer",
        company="Acme Pvt Ltd",
        normalized_company="acme",
        location="Bangalore",
        normalized_location="bangalore",
        url="https://example.com/jobs/101?utm_source=a",
    )
    p2_dup_id = JobPosting(
        job_id="101",
        title="Python Developer",
        company="Acme Pvt Ltd",
        location="Bangalore",
    )
    p3_dup_url = JobPosting(
        job_id="102",
        title="Python Developer",
        company="Acme",
        location="Bangalore",
        url="https://example.com/jobs/101?utm_source=b",
    )
    p4_dup_composite = JobPosting(
        job_id="103",
        title="Python Developer",
        company="Acme Limited",
        location="Bangalore",
        url="https://example.com/jobs/103",
    )
    p5_distinct_company = JobPosting(
        job_id="104",
        title="Python Developer",  # same title, different company -> MUST NOT be dropped!
        company="Beta Systems",
        location="Bangalore",
        url="https://example.com/jobs/104",
    )

    unique, stats = deduplicate_postings([p1, p2_dup_id, p3_dup_url, p4_dup_composite, p5_distinct_company])
    assert [u.job_id for u in unique] == ["101", "104"]
    assert stats["duplicates_removed"] == 3
    assert stats["removed_by_id"] == 1
    assert stats["removed_by_url"] == 1
    assert stats["removed_by_composite"] == 1


def test_skill_normalization_and_single_count_per_posting() -> None:
    assert normalize_skill_name("postgres") == ("PostgreSQL", "technical")
    assert normalize_skill_name("PostgreSQL") == ("PostgreSQL", "technical")
    assert normalize_skill_name("js") == ("JavaScript", "technical")
    assert normalize_skill_name("Node") == ("Node.js", "technical")

    text1 = "Looking for Python, Python, Postgres, PostgreSQL, JS, JavaScript, Node, and communication."
    text2 = "Requires SQL, Node.js, and strong communication skills."

    s1 = extract_skills_from_text(text1)
    s2 = extract_skills_from_text(text2)

    assert "Python" in s1["technical"]
    assert "PostgreSQL" in s1["technical"]
    assert "JavaScript" in s1["technical"]
    assert "Node.js" in s1["technical"]
    assert "Communication" in s1["soft"]

    tech, soft = merge_skill_counts([("j1", s1), ("j2", s2)], total_postings=2)
    node_item = next(item for item in tech if item["skill"] == "Node.js")
    assert node_item["count"] == 2
    assert node_item["percentage"] == 100.0

    python_item = next(item for item in tech if item["skill"] == "Python")
    assert python_item["count"] == 1  # counted once per posting despite repeating twice in text1
