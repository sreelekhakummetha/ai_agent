"""Normalization helpers for job titles, companies, locations, dates, and skills."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse


# Configurable skill normalization dictionary: lowercase alias -> (Canonical Name, Category)
DEFAULT_SKILL_TAXONOMY: Dict[str, Tuple[str, str]] = {
    # Technical skills
    "python": ("Python", "technical"),
    "sql": ("SQL", "technical"),
    "postgresql": ("PostgreSQL", "technical"),
    "postgres": ("PostgreSQL", "technical"),
    "mysql": ("MySQL", "technical"),
    "sqlite": ("SQLite", "technical"),
    "mongodb": ("MongoDB", "technical"),
    "redis": ("Redis", "technical"),
    "java": ("Java", "technical"),
    "javascript": ("JavaScript", "technical"),
    "js": ("JavaScript", "technical"),
    "typescript": ("TypeScript", "technical"),
    "ts": ("TypeScript", "technical"),
    "react": ("React", "technical"),
    "reactjs": ("React", "technical"),
    "react.js": ("React", "technical"),
    "node": ("Node.js", "technical"),
    "nodejs": ("Node.js", "technical"),
    "node.js": ("Node.js", "technical"),
    "angular": ("Angular", "technical"),
    "vue": ("Vue.js", "technical"),
    "vue.js": ("Vue.js", "technical"),
    "django": ("Django", "technical"),
    "flask": ("Flask", "technical"),
    "fastapi": ("FastAPI", "technical"),
    "spring boot": ("Spring Boot", "technical"),
    "aws": ("AWS", "technical"),
    "amazon web services": ("AWS", "technical"),
    "azure": ("Azure", "technical"),
    "gcp": ("GCP", "technical"),
    "google cloud": ("GCP", "technical"),
    "docker": ("Docker", "technical"),
    "kubernetes": ("Kubernetes", "technical"),
    "k8s": ("Kubernetes", "technical"),
    "terraform": ("Terraform", "technical"),
    "git": ("Git", "technical"),
    "ci/cd": ("CI/CD", "technical"),
    "cicd": ("CI/CD", "technical"),
    "linux": ("Linux", "technical"),
    "machine learning": ("Machine Learning", "technical"),
    "ml": ("Machine Learning", "technical"),
    "deep learning": ("Deep Learning", "technical"),
    "nlp": ("NLP", "technical"),
    "natural language processing": ("NLP", "technical"),
    "llm": ("LLMs", "technical"),
    "llms": ("LLMs", "technical"),
    "generative ai": ("Generative AI", "technical"),
    "genai": ("Generative AI", "technical"),
    "langchain": ("LangChain", "technical"),
    "langgraph": ("LangGraph", "technical"),
    "tensorflow": ("TensorFlow", "technical"),
    "pytorch": ("PyTorch", "technical"),
    "scikit-learn": ("Scikit-learn", "technical"),
    "sklearn": ("Scikit-learn", "technical"),
    "pandas": ("Pandas", "technical"),
    "numpy": ("NumPy", "technical"),
    "spark": ("Apache Spark", "technical"),
    "apache spark": ("Apache Spark", "technical"),
    "pyspark": ("PySpark", "technical"),
    "kafka": ("Apache Kafka", "technical"),
    "airflow": ("Apache Airflow", "technical"),
    "snowflake": ("Snowflake", "technical"),
    "databricks": ("Databricks", "technical"),
    "power bi": ("Power BI", "technical"),
    "powerbi": ("Power BI", "technical"),
    "tableau": ("Tableau", "technical"),
    "excel": ("Excel", "technical"),
    "looker": ("Looker", "technical"),
    "dbt": ("dbt", "technical"),
    "etl": ("ETL", "technical"),
    "data modeling": ("Data Modeling", "technical"),
    "statistics": ("Statistics", "technical"),
    "a/b testing": ("A/B Testing", "technical"),
    "rest api": ("REST APIs", "technical"),
    "rest apis": ("REST APIs", "technical"),
    "graphql": ("GraphQL", "technical"),
    "microservices": ("Microservices", "technical"),
    "c++": ("C++", "technical"),
    "c#": ("C#", "technical"),
    ".net": (".NET", "technical"),
    "go": ("Go", "technical"),
    "golang": ("Go", "technical"),
    "rust": ("Rust", "technical"),
    "autocad": ("AutoCAD", "technical"),
    "solidworks": ("SolidWorks", "technical"),
    "cad": ("CAD", "technical"),
    # Soft skills
    "communication": ("Communication", "soft"),
    "communication skills": ("Communication", "soft"),
    "problem solving": ("Problem Solving", "soft"),
    "problem-solving": ("Problem Solving", "soft"),
    "analytical": ("Analytical Thinking", "soft"),
    "analytical skills": ("Analytical Thinking", "soft"),
    "collaboration": ("Collaboration", "soft"),
    "teamwork": ("Teamwork", "soft"),
    "leadership": ("Leadership", "soft"),
    "stakeholder management": ("Stakeholder Management", "soft"),
    "time management": ("Time Management", "soft"),
    "adaptability": ("Adaptability", "soft"),
    "mentoring": ("Mentoring", "soft"),
    "attention to detail": ("Attention to Detail", "soft"),
    "project management": ("Project Management", "soft"),
    "agile": ("Agile", "soft"),
    "critical thinking": ("Critical Thinking", "soft"),
    "presentation": ("Presentation Skills", "soft"),
}

_LEGAL_SUFFIXES = re.compile(
    r"\b(inc\.?|llc\.?|ltd\.?|limited|corp\.?|corporation|pvt\.?|private|plc|gmbh|co\.?)\b",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")
_PUNCT_KEEP_TECH = re.compile(r"[^\w\s+#./-]")


def clean_text(value: Optional[str], default: str = "") -> str:
    """Collapse whitespace and return default if blank."""
    if not value or not isinstance(value, str):
        return default
    cleaned = _WHITESPACE.sub(" ", value).strip()
    return cleaned if cleaned else default


def normalize_title(title: Optional[str]) -> str:
    """Normalize job title for comparison without stripping role-defining qualifiers."""
    text = clean_text(title, "").lower()
    if not text:
        return ""
    text = _PUNCT_KEEP_TECH.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_company(company: Optional[str]) -> str:
    """Normalize employer name by removing common legal entity suffixes."""
    text = clean_text(company, "").lower()
    if not text or text in {"unknown", "unknown employer", "confidential", "n/a", "none"}:
        return ""
    text = _LEGAL_SUFFIXES.sub(" ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalize_location(location: Optional[str]) -> str:
    """Normalize location string for matching."""
    text = clean_text(location, "").lower()
    if not text:
        return ""
    text = re.sub(r"[^\w\s,]", " ", text)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return ", ".join(parts)


def canonicalize_url(url: Optional[str]) -> str:
    """Strip tracking query parameters and fragments from a posting URL."""
    raw = clean_text(url, "")
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw.lower()
        return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))
    except Exception:
        return raw.lower()


def normalize_iso_date(date_str: Optional[str]) -> Optional[str]:
    """Parse common ISO date formats and return YYYY-MM-DD or full ISO string."""
    raw = clean_text(date_str, "")
    if not raw:
        return None
    try:
        normalized = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        match = re.search(r"(\d{4}-\d{2}-\d{2})", raw)
        return match.group(1) if match else None


def normalize_skill_name(
    raw_skill: str,
    taxonomy: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Optional[Tuple[str, str]]:
    """Map a raw skill string to (Canonical Skill, Category) using configurable dictionary."""
    mapping = taxonomy or DEFAULT_SKILL_TAXONOMY
    key = clean_text(raw_skill, "").lower()
    if not key:
        return None
    if key in mapping:
        return mapping[key]
    # Try stripping trailing punctuation
    stripped = key.strip(".,;:()[]{}")
    if stripped in mapping:
        return mapping[stripped]
    return None


def extract_skills_from_text(
    text: str,
    taxonomy: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Dict[str, Set[str]]:
    """Extract normalized technical and soft skills from a single posting text.

    Each skill is counted at most once per posting.
    """
    mapping = taxonomy or DEFAULT_SKILL_TAXONOMY
    cleaned = clean_text(text, "")
    found: Dict[str, Set[str]] = {"technical": set(), "soft": set()}
    if not cleaned:
        return found

    lowered = cleaned.lower()
    for alias, (canonical, category) in mapping.items():
        # Handle special symbolic tokens like c++, c#, .net safely
        escaped = re.escape(alias)
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found[category].add(canonical)
    return found


def merge_skill_counts(
    per_posting_skills: Iterable[Tuple[str, Dict[str, Set[str]]]],
    total_postings: int,
) -> Tuple[List[Dict], List[Dict]]:
    """Aggregate per-posting skill sets into sorted technical & soft skill lists."""
    tech_map: Dict[str, Set[str]] = {}
    soft_map: Dict[str, Set[str]] = {}

    for posting_id, skills in per_posting_skills:
        for skill in skills.get("technical", set()):
            tech_map.setdefault(skill, set()).add(posting_id)
        for skill in skills.get("soft", set()):
            soft_map.setdefault(skill, set()).add(posting_id)

    denom = max(total_postings, 1)

    def _build(skill_map: Dict[str, Set[str]], category: str) -> List[Dict]:
        items = [
            {
                "skill": name,
                "category": category,
                "count": len(ids),
                "percentage": round((len(ids) / denom) * 100.0, 2),
                "supporting_posting_ids": sorted(ids),
            }
            for name, ids in skill_map.items()
        ]
        items.sort(key=lambda x: (-x["count"], x["skill"]))
        return items

    return _build(tech_map, "technical"), _build(soft_map, "soft")
