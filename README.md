# Talent Market Scout Agent

An AI-powered recruitment market intelligence agent built with **LangGraph**, **LangChain**, **Google Gemini / Groq**, the **Adzuna Jobs API**, **Pydantic**, **Plotly**, and **Streamlit**.

## Problem Statement
Recruiters and hiring managers often begin market scoping with broad or underspecified requests (e.g., *"Engineer, Texas"*) and rely on scattered job boards for pay benchmarks and skill requirements. **Talent Market Scout Agent** automates end-to-end market research by detecting ambiguity, pausing for human-in-the-loop (HITL) clarification and search-plan approval, retrieving live job postings via LLM tool calling, removing duplicates, running deterministic compensation and skill analytics, and producing an evidence-backed `MarketBrief` in JSON, Markdown, and an interactive Streamlit dashboard.

---

## Key Features
- **Explicit 13-Node LangGraph `StateGraph`** with `TypedDict` state (`ScoutState`) and `MemorySaver` checkpointer.
- **Dual Human-in-the-Loop Checkpoints** using `interrupt()` and `Command(resume=...)` on a persistent `thread_id`:
  1. Conditional clarification for ambiguous roles or broad geographies (automatically skipped for clear requests).
  2. Pre-retrieval search plan review and editing before hitting external APIs.
- **Genuine LLM Tool Calling** using `.bind_tools([search_jobs])` and LangGraph `ToolNode` (supports **Google Gemini** by default and **Groq** via configuration).
- **Adzuna Jobs API Integration** with pagination, timeouts, 401/403 credential error handling, 429/5xx exponential backoff, and test-only mock isolation.
- **Bounded Self-Correction:** Automatically broadens search titles, lookback window, and radius up to **2 retries** when too few postings are found.
- **Large-Scale Batch Analysis:** Splits `> 200` unique postings into parallel `Send("analyze_market", ...)` batches and merges per-posting skill sets without double counting.
- **Evidence-Backed Analytics:** Deterministic demand metrics, observed-vs-predicted compensation percentiles (never fabricating missing salaries), normalized skill counts, configurable `HIGH`/`MEDIUM`/`LOW` confidence tags, and reasoned `HiringOutlook` (`Favourable` / `Competitive` / `Hard to fill`).
- **Interactive Streamlit Dashboard:** KPI cards, Plotly charts, posting explorer, and JSON / Markdown / CSV downloads.

---

## Project Structure

```text
talent-market-scout-agent/
├── app.py                     # Streamlit analytics dashboard & HITL UI
├── config.py                  # Centralized settings & configurable confidence thresholds
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes .env, caches, and confidential assessment PDFs
├── agent/
│   ├── state.py               # TypedDict ScoutState schema
│   ├── schemas.py             # Pydantic v2 models (JobPosting, SearchPlan, MarketBrief, ...)
│   ├── prompts.py             # System & user prompts
│   ├── nodes.py               # All 13 LangGraph workflow nodes
│   ├── routing.py             # Conditional edges & LangGraph Send() batch routing
│   └── graph.py               # Compiled StateGraph with MemorySaver
├── tools/
│   ├── adzuna_tool.py         # LangChain @tool search_jobs
│   └── search_utils.py        # AdzunaClient, normalization & test-only MockJobDataAdapter
├── services/
│   ├── llm_service.py         # Gemini/Groq model factory, structured output & tool-calling loop
│   ├── job_service.py         # ToolMessage parsing & validation
│   └── analysis_service.py    # Demand, batch skill merging, confidence, outlook & Markdown builder
├── utils/
│   ├── normalization.py       # Title/company/location/URL cleaning & skill taxonomy dictionary
│   ├── salary_utils.py        # Salary period detection, annualization & percentiles
│   └── deduplication.py       # ID, canonical URL & composite deduplication
├── samples/
│   ├── clear_request/         # Sample 1: Data Analyst, Bangalore
│   └── ambiguous_request/     # Sample 2: Engineer, Texas (HITL clarify + resume)
├── tests/                     # Pytest unit & integration tests
└── docs/
    ├── architecture.md        # Detailed architecture & Mermaid graph
    └── assessment_writeup.md  # Concise 1-page assessment summary
```

---

## LangGraph Workflow

1. `intake_request` — Normalizes inputs, infers Adzuna country code & currency.
2. `check_request_clarity` — Classifies request as `clear` or `ambiguous`.
3. `clarify_request` *(HITL)* — Pauses with `interrupt()` for ambiguous inputs; resumes with `Command(resume=...)`.
4. `plan_search` — Generates a structured `SearchPlan`.
5. `approve_search_plan` *(HITL)* — Pauses with `interrupt()` so user can review/edit titles, location, and filters.
6. `fetch_jobs` — Uses LLM `.bind_tools([search_jobs])` + `ToolNode` to retrieve real postings.
7. `deduplicate_jobs` — Removes duplicates by `job_id`, canonical URL, and `(title, company, location)`.
8. `check_posting_sufficiency` — Routes to `broaden_search` if `< min_sufficient_postings` and `retry_count < 2`.
9. `broaden_search` — Widens query titles, lookback days, and radius (capped at 2 retries).
10. `analyze_market` — Extracts normalized skills (fanned out in parallel via `Send()` when `> 200` postings).
11. `merge_analysis` — Consolidates per-posting results without duplicate counting.
12. `generate_market_brief` — Builds and validates `MarketBrief` (JSON + Markdown).
13. `finalize_report` — Saves JSON and Markdown reports to `outputs/briefs/`.

---

## Windows Setup & Running Instructions

### 1. Create and Activate Virtual Environment (PowerShell)
```powershell
cd d:\ai_agents\talent-market-scout-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Or using `uv`: `uv venv .venv --python 3.12` followed by `uv pip install -r requirements.txt`.)*

### 2. Configure API Keys
Copy `.env.example` to `.env` and fill in your credentials:
```powershell
Copy-Item .env.example .env
```
Required keys for live runs:
- `GOOGLE_API_KEY` (from Google AI Studio) — or set `LLM_PROVIDER=groq` and provide `GROQ_API_KEY`
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (from [developer.adzuna.com](https://developer.adzuna.com/))

### 3. Run the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
All unit tests run using mocked API responses. `tests/test_integration.py` automatically runs against the live Adzuna API when `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` are configured in `.env`.

---

## Limitations & Future Improvements
- **Market Signal Caveat:** Job posting counts measure employer hiring activity on Adzuna, not candidate supply.
- **Salary Coverage:** Many job ads omit compensation; predicted salaries are kept separate from observed salary statistics, and small samples (`< 5`) are flagged as directional.
- **Session Persistence:** `MemorySaver` stores checkpoints in memory; switching to `SqliteSaver` or `PostgresSaver` is recommended for multi-day persistence across server restarts.
"# ai_agent" 
