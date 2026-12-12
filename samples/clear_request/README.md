# Sample 1: Clear Request (`Data Analyst, Bangalore`)

- **Input:** `role="Data Analyst"`, `location="Bangalore"`
- **Data Source:** Live Adzuna Jobs API (`in`) + Google Gemini (`gemini-2.5-flash`)
- **Execution Path:**
  1. `intake_request` -> inferred `country="in"`, `currency="INR"`
  2. `check_request_clarity` -> classified as `clear` (skipped `clarify_request`)
  3. `plan_search` -> generated `SearchPlan`
  4. `approve_search_plan` -> paused via `interrupt()`, resumed with `Command(resume={"approved": True})`
  5. `fetch_jobs` -> LLM called `search_jobs` via `bind_tools` + `ToolNode`
  6. `deduplicate_jobs` -> retained **24 unique postings**
  7. `check_posting_sufficiency` -> `sufficient`
  8. `analyze_market` -> `merge_analysis` -> `generate_market_brief` -> `finalize_report`

Generated artifacts:
- [market_brief.json](market_brief.json)
- [market_brief.md](market_brief.md)
