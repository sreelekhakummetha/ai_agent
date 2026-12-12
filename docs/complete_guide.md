# Talent Market Scout Agent — Complete Developer & Walkthrough Guide

This document explains **every part of the system**, how all modules connect, why key engineering choices were made, and how to walk through the codebase in a technical interview.

---

## 1. Big-Picture Mental Model

**Talent Market Scout Agent** is an **interruptible, stateful AI workflow** built with **LangGraph**—not a stateless prompt wrapper or static dashboard.

It separates responsibilities into two strict layers:
1. **LLM Reasoning & Tool Orchestration** (`Google Gemini` default / `Groq` configurable):
   - Evaluates whether a hiring request is clear or ambiguous (`check_request_clarity`).
   - Generates a structured `SearchPlan` (`plan_search`).
   - Decides which `search_jobs` tool calls to execute (`fetch_jobs` via `.bind_tools([search_jobs])` + `ToolNode`).
   - Synthesizes executive summaries, insights, recommendations, and hiring outlook (`generate_market_brief`) strictly from pre-computed statistics.
2. **Deterministic Python Computation**:
   - Normalizes job titles, companies, locations, URLs, and ISO dates.
   - Deduplicates postings by ID, canonical URL, and `(title, company, location)`.
   - Separates observed salaries from predicted estimates, detects salary periods conservatively, and calculates min, P25, median, P75, max, and disclosure rate.
   - Extracts & normalizes skills once per posting using a configurable skill taxonomy dictionary.
   - Applies explicit configurable confidence thresholds (`HIGH`, `MEDIUM`, `LOW`).
   - Validates every report against a strict Pydantic v2 `MarketBrief` schema.

---

## 2. End-to-End Execution Walkthrough

When you enter a job role and location in `app.py` and click **Analyze Talent Market**:

```text
User Input (role, location, country, seniority, work_mode, currency, target_postings)
   │
   ▼
[1] intake_request           ──► Normalizes inputs, infers country & currency, initializes run_notes
   │
   ▼
[2] check_request_clarity    ──► Deterministic generic-role/broad-location check + LLM ClarificationResult
   │
   ├── (clarity_status == "ambiguous") ──► [3] clarify_request
   │                                           └─ Calls interrupt(questions) -> UI shows Q&A form
   │                                           └─ Resumes SAME thread_id via Command(resume=answers)
   │                                           └─ Updates role/location/seniority/assumptions
   │                                           └─ Proceeds to plan_search
   │
   └── (clarity_status == "clear") ──────► [4] plan_search
                                               └─ Generates structured SearchPlan
                                               │
                                               ▼
                                           [5] approve_search_plan
                                               └─ Calls interrupt(search_plan) -> UI shows editable plan
                                               └─ Resumes SAME thread_id via Command(resume=edited_plan)
                                               │
                                               ▼
                                           [6] fetch_jobs
                                               └─ LLM (.bind_tools([search_jobs])) + ToolNode
                                               └─ AdzunaClient calls Adzuna API with retries/backoff
                                               │
                                               ▼
                                           [7] deduplicate_jobs
                                               └─ Removes duplicates by job_id, canonical URL, composite key
                                               │
                                               ▼
                                           [8] check_posting_sufficiency
                                               ├─ (< min_sufficient AND retry_count < 2 AND non-fatal)
                                               │      └─► [9] broaden_search (retry 1 or 2) ─► back to fetch_jobs
                                               │
                                               ├─ (> 200 unique postings)
                                               │      └─► Send("analyze_market", batch) in parallel ─► [11] merge_analysis
                                               │
                                               └─ (<= 200 unique postings)
                                                      └─► [10] analyze_market ─► [11] merge_analysis
                                                                                    │
                                                                                    ▼
                                                                           [12] generate_market_brief
                                                                                    │
                                                                                    ▼
                                                                           [13] finalize_report ─► END
```

---

## 3. Module-by-Module Reference

### A. Configuration (`config.py`)
- Loads `.env` once at import time (`load_dotenv(BASE_DIR / ".env")`).
- `get_settings()` reads current environment variables dynamically into a `Settings` dataclass:
  - `llm_provider`: `"gemini"` (default) or `"groq"`.
  - `gemini_model`: `"gemini-2.5-flash"` by default.
  - `groq_model`: `"llama-3.3-70b-versatile"` by default.
  - `default_target_postings`: `25`, `min_sufficient_postings`: `5`, `max_search_retries`: capped at `2`.
  - `batch_analysis_threshold`: `200`, `batch_size`: `50`.
  - `ConfidenceThresholds`: explicit configurable heuristics:
    - `HIGH`: `supporting_count >= 15` **AND** `ratio >= 0.25` (25%)
    - `MEDIUM`: `supporting_count >= 5` **OR** `ratio >= 0.10` (10%)
    - `LOW`: below `MEDIUM` thresholds
    - `min_salary_sample_size`: `5`
- `SUPPORTED_COUNTRIES`: maps 12 Adzuna country codes (`in`, `us`, `gb`, `ca`, `au`, `de`, `fr`, `nl`, `sg`, `pl`, `br`, `za`) to default currencies.

### B. State & Schemas (`agent/state.py`, `agent/schemas.py`)
- **`ScoutState` (`agent/state.py`)**: A `TypedDict(total=False)` shared across all 13 nodes.
  - Uses a custom reducer `_replace_or_append_batches` on `batch_results` so:
    1. Multiple parallel `Send("analyze_market", ...)` invocations safely append their batch dictionaries in the same superstep without `InvalidUpdateError`.
    2. `fetch_jobs` resets stale batch results on a retry by emitting `[{"__reset__": True}]`.
- **Pydantic Models (`agent/schemas.py`)**:
  - `JobPosting`: Normalized job record retaining `raw_record` and `source` (`"adzuna"` or `"mock"`). Includes a validator fixing inverted `salary_max < salary_min`.
  - `ClarificationResult`: `is_clear`, `missing_dimensions`, `questions`, `assumptions`, `reasoning`.
  - `SearchPlan`: `search_titles`, `location`, `country`, `seniority`, `work_mode`, `currency`, `target_posting_count`, `max_days_old`, `radius_km`, `contract_type`, `full_time_only`, `broadening_notes`, `rationale`.
  - `SkillInsight`, `CompensationAnalysis`, `DemandAnalysis`, `MarketInsight`, `Recommendation`, `HiringOutlook`, `RunNotes`, `MarketBrief`.

### C. LangGraph Nodes, Routing & Compilation (`agent/nodes.py`, `agent/routing.py`, `agent/graph.py`)
- **Ambiguity Detection (`check_request_clarity`)**:
  - Checks `_GENERIC_ROLES` (`"engineer"`, `"developer"`, `"analyst"`, etc.) and `_BROAD_LOCATIONS` (`"texas"`, `"india"`, `"us"`, `"remote"`, etc.) deterministically **and** consults the LLM via `invoke_structured_output(ClarificationResult, ...)`.
  - Deterministic safety ensures clearly underspecified inputs like `"Engineer, Texas"` are never accidentally skipped even if an LLM call fails.
- **Human-in-the-Loop (`clarify_request` & `approve_search_plan`)**:
  - Both nodes invoke `langgraph.types.interrupt(payload)`.
  - `MemorySaver` snapshots the exact graph state at the interrupted node under `config["configurable"]["thread_id"]`.
  - When Streamlit (or a test) calls `graph.invoke(Command(resume=user_data), config=config)` with the **same `thread_id`**, LangGraph resumes execution from the exact interrupted node and returns `user_data` as the return value of `interrupt(...)`.
  - Incomplete clarification answers (e.g., blank fields) do not crash; they append explicit documented notes to `assumptions` and `run_notes["assumptions"]`.
- **Bounded Search Broadening (`check_posting_sufficiency` & `broaden_search`)**:
  - If `unique_postings < min_sufficient_postings` and `retry_count < 2` (and no fatal 401/403 auth error occurred):
    - **Retry 1**: Strips seniority prefixes (e.g., `Senior Python Developer` -> `Python Developer`), widens `max_days_old` to `60`, doubles `radius_km` (up to `100`).
    - **Retry 2**: Drops `full_time_only` and `contract_type` restrictions, extends `max_days_old` to `90`.
  - At `retry_count == 2`, `sufficiency_status` becomes `"proceed_with_limited"` so the graph never exceeds 2 retries.
- **Map-Reduce Batching (`route_after_sufficiency` -> `analyze_market` -> `merge_analysis`)**:
  - When `len(unique_postings) > 200`, `route_after_sufficiency` returns `[Send("analyze_market", {"batch_index": i, "batch_postings": slice}) ...]` in chunks of 50.
  - Crucially, `analyze_market` returns **only** `{"batch_results": [batch_output]}` (the reducer-annotated key), avoiding concurrent scalar state update collisions across parallel branches.
  - `merge_analysis` and `build_market_brief` merge `per_posting_skills` keyed by `job_id` so skills are never double-counted across batches.

### D. Adzuna Integration & LLM Tool Calling (`tools/`, `services/llm_service.py`, `services/job_service.py`)
- **`AdzunaClient` (`tools/search_utils.py`)**:
  - Calls `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`.
  - Handles timeouts (`API_TIMEOUT_SECONDS`), non-retryable auth failures (`401`/`403`), and retryable transient errors (`429`, `5xx`, network timeouts) with exponential backoff (`1s, 2s, 4s`).
  - `MockJobDataAdapter` is isolated solely for unit tests and marks every record `source="mock"`.
- **`@tool def search_jobs(...)` (`tools/adzuna_tool.py`)**:
  - Exposes structured parameters (`role`, `location`, `country`, `page`, `results_per_page`, `radius_km`, `max_days_old`, `contract_type`, `full_time_only`) and returns JSON with `status` (`"ok"`, `"empty"`, or `"error"`).
- **LLM Tool Calling (`services/llm_service.py`)**:
  - `get_chat_model()` configures `ChatGoogleGenerativeAI` (`max_output_tokens=8192`, `thinking_budget=512` for `gemini-2.5*`) or `ChatGroq`.
  - `run_tool_calling_cycle()` binds `[search_jobs]` via `chat_model.bind_tools(list(tools))`, loops up to `max_turns=6`, executes model-requested tool calls through LangGraph's `ToolNode`, appends `ToolMessage`s, and lets the model decide whether to paginate further or stop.
  - `invoke_structured_output()` uses `method="json_schema"` on `ChatGoogleGenerativeAI` for native schema-constrained JSON decoding.

### E. Data Cleaning, Compensation & Skills (`utils/`, `services/analysis_service.py`)
- **Deduplication (`utils/deduplication.py`)**:
  1. Primary key: `job_id`
  2. Secondary signal: canonical URL (`canonicalize_url()` strips UTM/query params)
  3. Tertiary composite: `(normalized_title, normalized_company, normalized_location)` only when company and location are non-empty (prevents collapsing different employers with similar job titles).
- **Compensation (`utils/salary_utils.py`)**:
  - `detect_salary_period()`: Checks explicit text cues (`per hour`, `/hr`, `per month`, `per annum`, `lpa`) and currency-specific annual floors. Ambiguous magnitudes stay `"unknown"` and are excluded from annual percentiles.
  - `annualize_salary_pair()`: Converts hourly (`x 2080`) and monthly (`x 12`) only when detected cleanly.
  - `analyze_compensation()`: Separates `salary_is_predicted == True` from observed salaries, computes `min`, `p25`, `median`, `p75`, `max`, `disclosure_rate`, and flags small samples (`< 5`).
- **Skills (`utils/normalization.py`)**:
  - `DEFAULT_SKILL_TAXONOMY` maps aliases (`postgres` -> `PostgreSQL`, `js` -> `JavaScript`, `node` -> `Node.js`, `k8s` -> `Kubernetes`, etc.) into canonical technical and soft skills.
  - `extract_skills_from_text()` uses boundary regexes and returns `set`s so each skill is counted **at most once per posting**.
- **Market Brief & Reporting (`services/analysis_service.py`)**:
  - `build_market_brief()` merges batch skill counts, runs demand & compensation analytics, computes deterministic fallback outlook/insights, calls `invoke_structured_output(NarrativeInsightsOutput, ...)` (with `_is_degenerate_text()` loop protection and deterministic fallback on LLM error), and validates everything through `MarketBrief`.
  - `render_market_brief_markdown()` produces the Markdown report.
  - `finalize_report` writes timestamped `.json` and `.md` files to `outputs/briefs/`.

### F. Streamlit Frontend (`app.py`)
- Caches the compiled `StateGraph` + `MemorySaver` in `@st.cache_resource` so interrupted threads survive Streamlit reruns.
- Tracks active `thread_id`, `run_phase` (`idle | interrupted | completed | error`), and `history` in `st.session_state`.
- Renders:
  - Sidebar configuration health indicators (without exposing secret values) and clickable session history.
  - Hiring Request Form -> Clarification Q&A Form (on `clarification` interrupt) -> Editable Search Plan Approval Form (on `approve_search_plan` interrupt).
  - Real workflow stage pills driven strictly by `state["stage_log"]`.
  - 5 KPI cards, 5 Plotly charts (Top Companies, Top 10 Technical Skills, Salary Distribution Histogram, Posting Trends Over Time, Location Donut), 6 report tabs, and JSON / Markdown / CSV downloads.

---

## 4. How the Test Suite Works (`tests/`)

Run all tests:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

| Test File | What It Verifies |
| :--- | :--- |
| `tests/test_schemas.py` | `ScoutState` initialization, `JobPosting` salary ordering & ID validation, `SearchPlan`, and strict `MarketBrief` Pydantic validation |
| `tests/test_salary.py` | Percentile math (`min`, `P25`, `median`, `P75`, `max`), hourly/monthly annualization, unknown period exclusion, and predicted vs. observed separation |
| `tests/test_deduplication.py` | Deduplication by ID, canonical URL, composite key, preservation of distinct employers, and once-per-posting normalized skill counting |
| `tests/test_tools.py` | Adzuna payload normalization, empty responses, HTTP 429 exponential backoff, non-retryable 401 auth errors, and missing credential handling in `search_jobs` |
| `tests/test_graph.py` | Clear vs. ambiguous routing, `interrupt()` + `Command(resume=...)` same-thread resumption, incomplete clarification assumptions, plan editing, max 2 broadening retries, zero-posting graceful report, and `> 200` posting `Send()` batching |
| `tests/test_integration.py` | Live Adzuna API call (automatically skipped if `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` are absent) |

---

## 5. Quick Interview Talking Points

1. **Why LangGraph instead of a linear chain?**
   Hiring scoping isn't linear: ambiguous requests require pausing mid-execution for human input (`interrupt()`), low-posting queries require bounded conditional retries (`broaden_search`, max 2), and large result sets (`> 200`) fan out via `Send()` map-reduce.
2. **How do you prevent LLM hallucinations in market statistics?**
   Every number (unique counts, employer shares, percentiles, disclosure rates, skill counts, confidence tags) is computed deterministically in Python first. The LLM only synthesizes narrative around verified JSON facts and real posting IDs, and the output is validated by Pydantic.
3. **Why separate observed vs. predicted salaries and cap retries?**
   Mixing predicted salaries with disclosed salaries distorts pay benchmarks, and infinite search retries waste API quota. Both are explicitly bounded and documented in `run_notes`.
