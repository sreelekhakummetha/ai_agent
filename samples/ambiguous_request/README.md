# Sample 2: Ambiguous Request (`Engineer, Texas`)

- **Input:** `role="Engineer"`, `location="Texas"`
- **Data Source:** Live Adzuna Jobs API (`us`) + Google Gemini (`gemini-2.5-flash`)
- **Execution Path:**
  1. `intake_request` -> inferred `country="us"`, `currency="USD"`
  2. `check_request_clarity` -> detected ambiguous generic role (`Engineer`) and broad state-level location (`Texas`)
  3. `clarify_request` -> paused execution via LangGraph `interrupt()` with targeted clarification questions
  4. Resumed **same `thread_id`** via `Command(resume={"discipline": "Software Engineer", "location": "Austin, Texas", "seniority": "Mid-level"})`
  5. `plan_search` -> generated `SearchPlan` for `Software Engineer` in `Austin, Texas`
  6. `approve_search_plan` -> paused via `interrupt()`, resumed via `Command(resume={"approved": True})`
  7. `fetch_jobs` -> LLM called `search_jobs` via `bind_tools` + `ToolNode`
  8. `deduplicate_jobs` -> retained **25 unique postings**
  9. `check_posting_sufficiency` -> `sufficient` -> `analyze_market` -> `merge_analysis` -> `generate_market_brief` -> `finalize_report`

Generated artifacts:
- [market_brief.json](market_brief.json)
- [market_brief.md](market_brief.md)
