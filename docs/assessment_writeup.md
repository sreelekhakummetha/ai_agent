# Talent Market Scout Agent — Assessment Write-Up

## 1. Architecture and Graph Design
The system is designed as an explicit 13-node **LangGraph `StateGraph`** backed by a `TypedDict` state (`ScoutState`) and Pydantic v2 output schemas (`MarketBrief`, `SearchPlan`, `ClarificationResult`, `JobPosting`). Rather than embedding business logic inside a monolithic prompt, responsibilities are cleanly separated:
- **Reasoning & orchestration (LLM + LangGraph):** Ambiguity detection (`check_request_clarity`), search strategy generation (`plan_search`), tool-call selection (`fetch_jobs` via `model.bind_tools([search_jobs])` + `ToolNode`), and qualitative brief synthesis (`generate_market_brief`).
- **Deterministic computation (Python):** Deduplication (`job_id`, canonical URL, composite employer-title-location), salary period normalization, percentile statistics, per-posting skill counting, and confidence thresholding (`HIGH` / `MEDIUM` / `LOW` defined in `config.py`).
- **Scalable map-reduce:** When deduplicated postings exceed 200, `route_after_sufficiency` emits LangGraph `Send("analyze_market", ...)` tasks over 50-posting slices and merges per-posting skill dictionaries keyed by `job_id` in `merge_analysis` to guarantee zero double counting.

## 2. Human-in-the-Loop and Resumption
Two deliberate HITL checkpoints prevent wasted API calls and misaligned searches:
1. **Ambiguity Clarification (`clarify_request`):** Triggered conditionally when role discipline or geographic granularity is underspecified (e.g., `"Engineer, Texas"`), while clear requests (e.g., `"Senior Python Developer, Bangalore"`) bypass it automatically.
2. **Search Plan Approval (`approve_search_plan`):** Presents generated search titles, country/location, lookback window, radius, and target volume so the user can approve or edit parameters before any external Adzuna requests run.

Both checkpoints invoke LangGraph's `interrupt()` backed by a `MemorySaver` checkpointer and a per-run `thread_id`. In Streamlit, the compiled graph is cached via `@st.cache_resource`, allowing user form submissions to resume the exact paused thread via `Command(resume=...)` across UI reruns.

## 3. Failure Modes and Limitations
- **Posting Counts Are Not Candidate Supply:** Job advertisements measure active employer demand on Adzuna, not the number of available candidates; all `HiringOutlook` outputs carry this explicit caveat.
- **Salary Disclosure Sparsity & Period Ambiguity:** Many job postings omit salary or provide predicted estimates. The agent separates Adzuna-predicted salaries from observed salaries, refuses to fabricate missing values, and flags small sample sizes (`< 5` observed annual records).
- **Retry & Error Bounds:** Search broadening is capped at **2 retries** (`broaden_search`) and skipped on non-retryable 401/403 credential failures. HTTP 429/5xx errors use bounded exponential backoff. When LLM calls fail or keys are absent, narrative generation degrades gracefully to deterministic statistical reporting without inventing numbers.
- **In-Memory Checkpointing:** `MemorySaver` persists thread state within the running process; restarting the Streamlit server clears active threads.

## 4. Future Improvements
1. **Persistent Checkpointer:** Replace `MemorySaver` with `SqliteSaver` or `PostgresSaver` so interrupted investigations survive server restarts and scale horizontally.
2. **Multi-Source Job Feeds:** Add additional legal job APIs (e.g., Greenhouse/Lever public board APIs or regional aggregators) behind the same `JobPosting` normalization layer to reduce single-board bias.
3. **Semantic Skill Extraction:** Combine dictionary matching with periodic LLM batch extraction of emerging domain-specific skills (e.g., niche frameworks or certifications) mapped into the canonical taxonomy.
4. **Historical Trend Tracking:** Persist weekly `MarketBrief` snapshots to compare salary inflation and hiring outlook shifts over time.
