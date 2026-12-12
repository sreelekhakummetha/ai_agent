# System Architecture: Talent Market Scout Agent

## 1. Overview
The **Talent Market Scout Agent** is an end-to-end recruitment market intelligence application built with **LangGraph**, **LangChain**, **Pydantic**, **Adzuna Jobs API**, **Plotly**, and **Streamlit**. Rather than acting as a single-shot prompt wrapper, it models market research as a stateful, interruptible, multi-step workflow with deterministic analytics and structured outputs.

## 2. LangGraph StateGraph Topology

```mermaid
flowchart TD
    START([START]) --> intake_request
    intake_request --> check_request_clarity
    check_request_clarity -->|Ambiguous| clarify_request
    clarify_request -->|interrupt / Command resume| plan_search
    check_request_clarity -->|Clear| plan_search
    plan_search --> approve_search_plan
    approve_search_plan -->|interrupt / Command resume| fetch_jobs
    fetch_jobs --> deduplicate_jobs
    deduplicate_jobs --> check_posting_sufficiency
    check_posting_sufficiency -->|Too few postings and retries < 2| broaden_search
    broaden_search --> fetch_jobs
    check_posting_sufficiency -->|Sufficient or retries = 2, <= 200| analyze_market
    check_posting_sufficiency -->|Sufficient and > 200 postings| send_batches["Send() parallel batches"]
    send_batches --> analyze_market
    analyze_market --> merge_analysis
    merge_analysis --> generate_market_brief
    generate_market_brief --> finalize_report
    finalize_report --> END([END])
```

## 3. Typed State Schema (`ScoutState`)
Defined in `agent/state.py` using `TypedDict`:
- **Request inputs:** `role`, `location`, `country`, `seniority`, `work_mode`, `currency`, `target_postings`
- **HITL state:** `clarity_status`, `clarification_questions`, `user_answers`, `clarification_attempts`, `assumptions`
- **Planning & approval:** `search_plan`, `plan_approved`
- **Retrieval & retry control:** `job_postings`, `unique_postings`, `total_postings`, `retry_count`, `search_status`, `sufficiency_status`
- **Map-reduce batch analysis:** `batch_results` (annotated with `_replace_or_append_batches` reducer for safe parallel `Send` updates and clean resets)
- **Outputs & audit trail:** `analysis_results`, `final_brief`, `final_markdown`, `errors`, `run_notes`, `stage_log`

## 4. Human-in-the-Loop (HITL) Checkpointing
- Checkpointed with LangGraph `MemorySaver` and a per-session UUID `thread_id`.
- **Interrupt 1 (`clarify_request`):** Triggered only when `check_request_clarity` detects missing discipline or overly broad geography (e.g., `"Engineer, Texas"`).
- **Interrupt 2 (`approve_search_plan`):** Lets the recruiter review and modify `search_titles`, `location`, `country`, `target_posting_count`, `max_days_old`, `radius_km`, and contract filters prior to calling external APIs.
- Streamlit persists the compiled graph and `MemorySaver` via `@st.cache_resource`, ensuring `Command(resume=...)` resumes the exact paused node across Streamlit reruns.

## 5. Tool Calling & Adzuna API Layer
- `tools/adzuna_tool.py` exposes `@tool def search_jobs(...)`.
- `services/llm_service.py` binds `[search_jobs]` via `model.bind_tools(...)` and executes tool calls through LangGraph's `ToolNode` in `run_tool_calling_cycle()`.
- `tools/search_utils.py` (`AdzunaClient`) handles authentication (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`), timeouts, HTTP 401/403 non-retryable errors, HTTP 429/5xx exponential backoff retries, and Pydantic `JobPosting` normalization while retaining `raw_record` for traceability.

## 6. Deterministic Analytics & Batching
- **Deduplication (`utils/deduplication.py`):** Deduplicates by `job_id`, canonical URL (stripping tracking query strings), and `(normalized_title, normalized_company, normalized_location)` without collapsing distinct employers or locations.
- **Compensation (`utils/salary_utils.py`):** Separates observed vs. Adzuna-predicted salaries, detects hourly/monthly/annual periods conservatively, converts only when basis is documented, and computes min, P25, median, P75, max, and disclosure rate.
- **Skills (`utils/normalization.py`):** Uses a configurable skill dictionary (merging variations like `postgres`/`PostgreSQL`, `js`/`JavaScript`, `node`/`Node.js`) and counts each skill at most once per posting.
- **Large Volume Batching (>200 postings):** `route_after_sufficiency` fans out `Send("analyze_market", ...)` slices of 50 postings; `merge_analysis` and `build_market_brief` merge per-posting skill sets keyed by `job_id` so cross-batch duplicate counting cannot occur.
