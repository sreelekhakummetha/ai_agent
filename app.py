"""Streamlit dashboard for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_scout_graph
from config import SUPPORTED_COUNTRIES, get_settings
from services.llm_service import is_llm_configured
from tools.search_utils import AdzunaClient

# ---------------------------------------------------------------------------
# Page & Styling Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #312e81 60%, #6d28d9 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #e2e8f0;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #6366f1;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .badge-high {
        background-color: #dcfce7;
        color: #166534;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-low {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .outlook-pill {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .stage-pill-done {
        display: inline-block;
        background: #ede9fe;
        color: #4c1d95;
        border: 1px solid #c4b5fd;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .stage-pill-pending {
        display: inline-block;
        background: #f1f5f9;
        color: #64748b;
        border: 1px solid #cbd5e1;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        margin: 0.2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Graph & Session Initialization
# ---------------------------------------------------------------------------
@st.cache_resource
def get_compiled_graph():
    """Compile the LangGraph StateGraph with a persistent MemorySaver checkpointer."""
    checkpointer = MemorySaver()
    return build_scout_graph(checkpointer=checkpointer)


def _init_session_state() -> None:
    defaults = {
        "thread_id": str(uuid.uuid4()),
        "run_phase": "idle",  # idle | interrupted | completed | error
        "interrupt_payload": None,
        "graph_state": {},
        "history": [],
        "selected_history_idx": None,
        "last_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()
graph = get_compiled_graph()
settings = get_settings()


def _reset_for_new_analysis() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.run_phase = "idle"
    st.session_state.interrupt_payload = None
    st.session_state.graph_state = {}
    st.session_state.selected_history_idx = None
    st.session_state.last_error = None


def _extract_interrupt_from_snapshot(snapshot: Any) -> Optional[Dict[str, Any]]:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if interrupts:
        first = interrupts[0]
        return getattr(first, "value", first)
    for task in getattr(snapshot, "tasks", None) or ():
        task_interrupts = getattr(task, "interrupts", None) or ()
        if task_interrupts:
            first = task_interrupts[0]
            return getattr(first, "value", first)
    return None


def _execute_graph_step(input_payload: Any) -> None:
    """Invoke or resume the graph on the active thread_id and inspect interrupts."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    try:
        with st.spinner("Running Talent Market Scout Agent workflow..."):
            graph.invoke(input_payload, config=config)

        snapshot = graph.get_state(config)
        state_values = dict(snapshot.values or {})
        st.session_state.graph_state = state_values

        interrupt_data = _extract_interrupt_from_snapshot(snapshot)
        if interrupt_data is not None:
            st.session_state.run_phase = "interrupted"
            st.session_state.interrupt_payload = interrupt_data
            return

        st.session_state.interrupt_payload = None
        if state_values.get("final_brief"):
            st.session_state.run_phase = "completed"
            record = {
                "thread_id": st.session_state.thread_id,
                "role": state_values.get("role", ""),
                "location": state_values.get("location", ""),
                "final_brief": state_values["final_brief"],
                "final_markdown": state_values.get("final_markdown", ""),
                "unique_postings": state_values.get("unique_postings", []),
                "stage_log": state_values.get("stage_log", []),
            }
            st.session_state.history.insert(0, record)
            st.session_state.selected_history_idx = 0
        else:
            st.session_state.run_phase = "error"
            st.session_state.last_error = "Workflow ended without generating a MarketBrief."
    except Exception as exc:
        st.session_state.run_phase = "error"
        st.session_state.last_error = str(exc)


# ---------------------------------------------------------------------------
# Sidebar Navigation & System Status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 Talent Market Scout")
    st.caption("LangGraph Recruitment Market Intelligence")

    if st.button("➕ New Market Analysis", use_container_width=True, type="primary"):
        _reset_for_new_analysis()
        st.rerun()

    st.divider()
    st.markdown("#### Configuration Status")
    adzuna_ok = AdzunaClient().is_configured()
    llm_ok = is_llm_configured()
    st.write(f"LLM ({settings.llm_provider.upper()}): {'🟢 Ready' if llm_ok else '🟡 Key missing'}")
    st.write(f"Adzuna API: {'🟢 Ready' if adzuna_ok else '🔴 Key missing'}")
    if not adzuna_ok or not llm_ok:
        st.caption("Configure `GOOGLE_API_KEY` (or `GROQ_API_KEY`), `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env` for live retrieval.")

    st.divider()
    st.markdown("#### Previous Results (Session)")
    if st.session_state.history:
        for idx, item in enumerate(st.session_state.history):
            label = f"{item['role']} — {item['location']}"
            if st.button(label, key=f"hist_{idx}", use_container_width=True):
                st.session_state.selected_history_idx = idx
                st.session_state.run_phase = "completed"
                st.session_state.graph_state = item
                st.rerun()
    else:
        st.caption("No completed analyses in this session yet.")

    st.divider()
    with st.expander("About This Project"):
        st.markdown(
            """
            **Talent Market Scout Agent** uses a 13-node **LangGraph** workflow with:
            - `interrupt()` & `Command(resume=...)` human-in-the-loop checkpoints
            - `MemorySaver` thread persistence
            - Genuine LLM tool calling (`bind_tools` + `ToolNode`) with Adzuna Jobs API
            - Deterministic compensation & deduplication analytics
            - Batch processing via LangGraph `Send` API for >200 postings
            - Pydantic-validated JSON & Markdown reporting
            """
        )


# ---------------------------------------------------------------------------
# Section 1: Welcome Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">Talent Market Scout Agent</p>
        <p class="hero-subtitle">AI-powered talent market intelligence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Section 5 Helper: Workflow Progress Tracker
# ---------------------------------------------------------------------------
ORDERED_STAGES = [
    "Understanding request",
    "Checking request clarity",
    "Planning search",
    "Search plan approved",
    "Fetching jobs",
    "Removing duplicates",
    "Analyzing compensation",
    "Extracting skills",
    "Generating report",
    "Completed",
]


def _render_stage_progress(stage_log: List[str]) -> None:
    if not stage_log:
        return
    st.markdown("#### Workflow Progress")
    pills = []
    completed_set = set(stage_log)
    for stage in ORDERED_STAGES:
        if stage in completed_set:
            pills.append(f'<span class="stage-pill-done">✓ {stage}</span>')
        else:
            pills.append(f'<span class="stage-pill-pending">○ {stage}</span>')
    for extra in stage_log:
        if extra not in ORDERED_STAGES:
            pills.append(f'<span class="stage-pill-done">✓ {extra}</span>')
    st.markdown("".join(pills), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section 2: Hiring Request Form
# ---------------------------------------------------------------------------
with st.container():
    st.markdown("### 1. Hiring Request")
    with st.form("hiring_request_form"):
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            role_input = st.text_input("Job Role *", placeholder="e.g., Python Developer or Engineer")
        with col2:
            location_input = st.text_input("Location *", placeholder="e.g., Bangalore or Texas")
        with col3:
            country_options = ["Auto-detect"] + sorted(SUPPORTED_COUNTRIES.keys())
            country_input = st.selectbox("Country", options=country_options, index=0)

        col4, col5, col6, col7 = st.columns(4)
        with col4:
            seniority_input = st.selectbox(
                "Experience Level",
                options=["Not specified", "Entry / Junior", "Mid-level", "Senior", "Lead / Principal"],
            )
        with col5:
            work_mode_input = st.selectbox("Work Mode", options=["Not specified", "Onsite", "Hybrid", "Remote"])
        with col6:
            currency_input = st.selectbox(
                "Currency",
                options=["Auto", "INR", "USD", "GBP", "EUR", "CAD", "AUD", "SGD"],
            )
        with col7:
            target_postings_input = st.slider("Target Postings", min_value=10, max_value=250, value=25, step=5)

        submitted = st.form_submit_button("Analyze Talent Market", type="primary", use_container_width=True)

    if submitted:
        if not role_input.strip() or not location_input.strip():
            st.error("Please provide both a **Job Role** and a **Location**.")
        else:
            _reset_for_new_analysis()
            initial_state = {
                "role": role_input.strip(),
                "location": location_input.strip(),
                "country": "" if country_input == "Auto-detect" else country_input,
                "seniority": None if seniority_input == "Not specified" else seniority_input,
                "work_mode": None if work_mode_input == "Not specified" else work_mode_input,
                "currency": "" if currency_input == "Auto" else currency_input,
                "target_postings": target_postings_input,
            }
            _execute_graph_step(initial_state)
            st.rerun()


# Show actual completed stages if a run is active
active_stage_log = st.session_state.graph_state.get("stage_log") or []
if active_stage_log:
    _render_stage_progress(active_stage_log)


# ---------------------------------------------------------------------------
# Section 3 & 4: Human-in-the-Loop Interrupt Handling
# ---------------------------------------------------------------------------
if st.session_state.run_phase == "interrupted" and st.session_state.interrupt_payload:
    payload = st.session_state.interrupt_payload
    itype = payload.get("type")

    if itype == "clarification":
        st.markdown("---")
        st.markdown("### 2. Clarification Needed (LangGraph Interrupt)")
        st.info(payload.get("message", "Please answer the clarification questions below to continue."))

        questions: List[str] = payload.get("questions") or []
        with st.form("clarification_form"):
            answers_dict: Dict[str, str] = {}
            for idx, q in enumerate(questions):
                answers_dict[f"q_{idx + 1}"] = st.text_input(f"Q{idx + 1}: {q}", key=f"clarify_q_{idx}")

            col_a, col_b = st.columns(2)
            with col_a:
                override_role = st.text_input(
                    "Refined Role Title (optional)",
                    value=st.session_state.graph_state.get("role", ""),
                )
            with col_b:
                override_loc = st.text_input(
                    "Refined City / Scope (optional)",
                    value=st.session_state.graph_state.get("location", ""),
                )

            submit_answers = st.form_submit_button("Submit Answers", type="primary")

        if submit_answers:
            if override_role.strip() and override_role.strip() != st.session_state.graph_state.get("role", ""):
                answers_dict["role"] = override_role.strip()
            if override_loc.strip() and override_loc.strip() != st.session_state.graph_state.get("location", ""):
                answers_dict["location"] = override_loc.strip()
            _execute_graph_step(Command(resume=answers_dict))
            st.rerun()

    elif itype == "approve_search_plan":
        st.markdown("---")
        st.markdown("### 3. Review & Approve Search Plan (Human-in-the-Loop)")
        plan = dict(payload.get("search_plan") or {})
        st.info(payload.get("message", "Confirm or adjust the generated search plan before querying Adzuna."))

        with st.form("approve_plan_form"):
            titles_str = st.text_input(
                "Search Titles (comma-separated)",
                value=", ".join(plan.get("search_titles") or []),
            )
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                plan_loc = st.text_input("Target Location", value=plan.get("location", ""))
            with c2:
                country_keys = sorted(SUPPORTED_COUNTRIES.keys())
                cur_country = (plan.get("country") or "us").lower()
                c_idx = country_keys.index(cur_country) if cur_country in country_keys else 0
                plan_country = st.selectbox("Country Code", options=country_keys, index=c_idx)
            with c3:
                plan_target = st.number_input(
                    "Target Postings",
                    min_value=5,
                    max_value=500,
                    value=int(plan.get("target_posting_count") or 25),
                )
            with c4:
                plan_days = st.number_input(
                    "Date Range (max days old)",
                    min_value=1,
                    max_value=365,
                    value=int(plan.get("max_days_old") or 30),
                )

            c5, c6, c7 = st.columns(3)
            with c5:
                plan_radius = st.number_input(
                    "Radius (km, 0 = none)",
                    min_value=0,
                    max_value=200,
                    value=int(plan.get("radius_km") or 0),
                )
            with c6:
                ct_opts = ["Any", "permanent", "contract"]
                cur_ct = plan.get("contract_type") or "Any"
                plan_contract = st.selectbox("Contract Type", options=ct_opts, index=ct_opts.index(cur_ct) if cur_ct in ct_opts else 0)
            with c7:
                plan_ft = st.checkbox("Full-time only", value=bool(plan.get("full_time_only", True)))

            if plan.get("rationale"):
                st.caption(f"**Strategy rationale:** {plan['rationale']}")

            approve_btn = st.form_submit_button("Approve & Fetch Live Jobs", type="primary", use_container_width=True)

        if approve_btn:
            parsed_titles = [t.strip() for t in titles_str.split(",") if t.strip()]
            edited_plan = {
                "search_titles": parsed_titles or plan.get("search_titles") or [st.session_state.graph_state.get("role", "")],
                "location": plan_loc.strip() or plan.get("location"),
                "country": plan_country,
                "target_posting_count": int(plan_target),
                "max_days_old": int(plan_days),
                "radius_km": int(plan_radius) if int(plan_radius) > 0 else None,
                "contract_type": None if plan_contract == "Any" else plan_contract,
                "full_time_only": plan_ft,
            }
            _execute_graph_step(Command(resume=edited_plan))
            st.rerun()


# ---------------------------------------------------------------------------
# Error Banner
# ---------------------------------------------------------------------------
if st.session_state.run_phase == "error" and st.session_state.last_error:
    st.error(f"Execution Error: {st.session_state.last_error}")


# ---------------------------------------------------------------------------
# Section 6 & 7: Market Report Dashboard & Downloads
# ---------------------------------------------------------------------------
active_brief = st.session_state.graph_state.get("final_brief")
if st.session_state.run_phase == "completed" and active_brief:
    brief = active_brief
    demand = brief["demand_analysis"]
    comp = brief["compensation_analysis"]
    outlook = brief["hiring_outlook"]
    recs = brief["recommendations"]
    run_notes = brief["run_notes"]
    postings_list = st.session_state.graph_state.get("unique_postings") or []

    st.markdown("---")
    st.markdown(f"## Market Intelligence Report: {brief['role']} — {brief['location']} ({brief['country']})")
    st.caption(f"Data Source: **{brief.get('data_source', 'Adzuna Jobs API')}** | Generated: {brief['generated_at']}")

    if demand["unique_postings"] == 0 and run_notes.get("api_errors"):
        st.error(f"Could not retrieve postings: {run_notes['api_errors'][0]}")

    # KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    median_display = (
        f"{comp['currency']} {comp['median_salary']:,.0f}"
        if comp.get("median_salary") is not None
        else "N/A"
    )
    kpis = [
        (k1, "Total Job Postings", f"{demand['total_fetched']:,}"),
        (k2, "Unique Job Postings", f"{demand['unique_postings']:,}"),
        (k3, "Employers Hiring", f"{demand['employers_count']:,}"),
        (k4, "Salary Disclosure Rate", f"{comp['disclosure_rate']:.1f}%"),
        (k5, "Median Annual Salary", median_display),
    ]
    for col, label, val in kpis:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Summary & Hiring Outlook
    col_sum, col_out = st.columns([2, 1])
    with col_sum:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Executive Market Summary")
        st.write(brief["summary"])
        st.markdown("</div>", unsafe_allow_html=True)

    with col_out:
        cls_name = outlook["classification"]
        pill_colors = {
            "Favourable": ("#dcfce7", "#166534"),
            "Competitive": ("#fef3c7", "#92400e"),
            "Hard to fill": ("#fee2e2", "#991b1b"),
        }
        bg, fg = pill_colors.get(cls_name, ("#e2e8f0", "#0f172a"))
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Hiring Outlook")
        st.markdown(
            f'<span class="outlook-pill" style="background:{bg};color:{fg};">{cls_name}</span>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.write(outlook["explanation"])
        st.caption(outlook.get("caveat", ""))
        st.markdown("</div>", unsafe_allow_html=True)

    # Charts Row 1: Top Employers & Top 10 Skills
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Top Hiring Companies")
        if demand.get("top_employers"):
            emp_df = pd.DataFrame(demand["top_employers"][:10])
            fig_emp = px.bar(
                emp_df.sort_values("count", ascending=True),
                x="count",
                y="company",
                orientation="h",
                color_discrete_sequence=["#4f46e5"],
                labels={"count": "Unique Postings", "company": "Employer"},
            )
            fig_emp.update_layout(margin=dict(l=10, r=10, t=20, b=20), height=340, plot_bgcolor="white")
            st.plotly_chart(fig_emp, use_container_width=True)
        else:
            st.info("No employer posting data available to chart.")

    with ch2:
        st.markdown("#### Top 10 Requested Technical Skills")
        tech_skills = brief.get("top_technical_skills") or []
        if tech_skills:
            sk_df = pd.DataFrame(tech_skills[:10])
            fig_sk = px.bar(
                sk_df.sort_values("count", ascending=True),
                x="count",
                y="skill",
                orientation="h",
                text="percentage",
                color_discrete_sequence=["#7c3aed"],
                labels={"count": "Postings Mentioning Skill", "skill": "Skill"},
            )
            fig_sk.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_sk.update_layout(margin=dict(l=10, r=30, t=20, b=20), height=340, plot_bgcolor="white")
            st.plotly_chart(fig_sk, use_container_width=True)
        else:
            st.info("No technical skills extracted from retrieved job descriptions.")

    # Charts Row 2: Salary Distribution & Posting Trends + Demand Breakdown
    ch3, ch4, ch5 = st.columns(3)
    with ch3:
        st.markdown("#### Salary Distribution")
        sal_vals = [
            (p["annual_salary_min"] + (p["annual_salary_max"] or p["annual_salary_min"])) / 2.0
            for p in postings_list
            if p.get("annual_salary_min") is not None and not p.get("salary_is_predicted")
        ]
        if sal_vals:
            fig_sal = px.histogram(
                x=sal_vals,
                nbins=min(12, max(4, len(sal_vals))),
                color_discrete_sequence=["#1e293b"],
                labels={"x": f"Observed Annual Salary ({comp['currency']})"},
            )
            fig_sal.update_layout(margin=dict(l=10, r=10, t=20, b=20), height=300, plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig_sal, use_container_width=True)
        else:
            st.info("Insufficient observed annual salary disclosures to render a salary distribution.")

    with ch4:
        st.markdown("#### Posting Trends Over Time")
        date_dist = demand.get("posting_date_distribution") or {}
        if date_dist:
            dt_df = pd.DataFrame({"Date": list(date_dist.keys()), "Postings": list(date_dist.values())})
            fig_dt = px.line(
                dt_df,
                x="Date",
                y="Postings",
                markers=True,
                color_discrete_sequence=["#6366f1"],
            )
            fig_dt.update_layout(margin=dict(l=10, r=10, t=20, b=20), height=300, plot_bgcolor="white")
            st.plotly_chart(fig_dt, use_container_width=True)
        else:
            st.info("No posting creation dates available.")

    with ch5:
        st.markdown("#### Job Demand Distribution (Location)")
        if postings_list:
            loc_series = pd.Series([p.get("location", "Unknown") for p in postings_list]).value_counts().head(8)
            fig_loc = px.pie(
                names=loc_series.index,
                values=loc_series.values,
                hole=0.45,
                color_discrete_sequence=px.colors.sequential.Purples_r,
            )
            fig_loc.update_layout(margin=dict(l=10, r=10, t=20, b=20), height=300)
            st.plotly_chart(fig_loc, use_container_width=True)
        else:
            st.info("No location distribution data available.")

    # Detailed Report Tabs
    tab_insights, tab_comp, tab_skills, tab_recs, tab_notes, tab_raw = st.tabs(
        [
            "Evidence-Backed Insights",
            "Compensation Analysis",
            "Skills Breakdown",
            "Recommendations",
            "Data Sources & Run Notes",
            "Retrieved Postings",
        ]
    )

    with tab_insights:
        for ins in brief.get("insights") or []:
            conf = ins["confidence"]
            badge_cls = f"badge-{conf.lower()}"
            st.markdown(
                f"""
                <div class="section-card">
                    <span class="{badge_cls}">{conf} CONFIDENCE</span>
                    &nbsp;<strong>{ins['finding']}</strong>
                    <p style="margin-top:0.5rem;margin-bottom:0.25rem;">{ins['explanation']}</p>
                    <small style="color:#64748b;">Supporting postings: {ins['supporting_count']} | Evidence IDs: {', '.join(ins.get('supporting_posting_ids') or ['N/A'])}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_comp:
        c_left, c_right = st.columns(2)
        with c_left:
            st.write(f"**Currency:** {comp['currency']}")
            st.write(f"**Disclosed Postings:** {comp['disclosed_count']} / {comp['total_postings']} ({comp['disclosure_rate']:.1f}%)")
            st.write(f"**Comparable Observed Annual Sample:** {comp['annualized_sample_size']}")
            st.write(f"**Predicted-Only Records Excluded:** {comp.get('predicted_only_count', 0)}")
        with c_right:
            min_disp = f"{comp['currency']} {comp['min_salary']:,.0f}" if comp.get("min_salary") is not None else "N/A"
            p25_disp = f"{comp['currency']} {comp['p25_salary']:,.0f}" if comp.get("p25_salary") is not None else "N/A"
            p75_disp = f"{comp['currency']} {comp['p75_salary']:,.0f}" if comp.get("p75_salary") is not None else "N/A"
            st.write(f"**Minimum:** {min_disp}")
            st.write(f"**25th Percentile (P25):** {p25_disp}")
            st.write(f"**Median (P50):** {median_display}")
            st.write(f"**75th Percentile (P75):** {p75_disp}")
            st.write(f"**Middle 50% Range:** {comp.get('middle_50_range') or 'N/A'}")
        for note in comp.get("notes") or []:
            st.info(note)

    with tab_skills:
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.markdown("**Top Technical Skills**")
            if brief.get("top_technical_skills"):
                st.dataframe(
                    pd.DataFrame(brief["top_technical_skills"])[["skill", "count", "percentage"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No technical skills detected.")
        with s_col2:
            st.markdown("**Top Soft Skills**")
            if brief.get("top_soft_skills"):
                st.dataframe(
                    pd.DataFrame(brief["top_soft_skills"])[["skill", "count", "percentage"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No soft skills detected.")

    with tab_recs:
        st.markdown(f"**Suggested Job Title:** {recs['suggested_job_title']}")
        st.markdown(f"**Recommended Salary Band:** {recs['recommended_salary_band']}")
        st.markdown(f"**Top Skills to Emphasize:** {', '.join(recs.get('top_skills_to_emphasize') or [])}")
        if recs.get("rationale"):
            st.markdown(f"**Rationale:** {recs['rationale']}")

    with tab_notes:
        st.write(f"**Questions Asked:** {len(run_notes.get('questions_asked') or [])}")
        for q in run_notes.get("questions_asked") or []:
            st.write(f"- {q}")
        if run_notes.get("answers_received"):
            st.json(run_notes["answers_received"])
        st.write(f"**Search Retries:** {run_notes.get('search_retries', 0)} / 2")
        if run_notes.get("assumptions"):
            st.markdown("**Assumptions**")
            for a in run_notes["assumptions"]:
                st.write(f"- {a}")
        if run_notes.get("data_limitations"):
            st.markdown("**Data Limitations**")
            for lim in run_notes["data_limitations"]:
                st.write(f"- {lim}")

    with tab_raw:
        if postings_list:
            df_postings = pd.DataFrame(postings_list)
            display_cols = [
                c
                for c in [
                    "job_id",
                    "title",
                    "company",
                    "location",
                    "salary_min",
                    "salary_max",
                    "salary_period",
                    "salary_is_predicted",
                    "currency",
                    "created_at",
                    "source",
                    "url",
                ]
                if c in df_postings.columns
            ]
            st.dataframe(df_postings[display_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No unique postings retrieved.")

    # Section 7: Downloads
    st.markdown("### Export Report & Evidence")
    d1, d2, d3 = st.columns(3)
    json_bytes = json.dumps(brief, indent=2).encode("utf-8")
    md_bytes = (st.session_state.graph_state.get("final_markdown") or "").encode("utf-8")
    csv_bytes = (
        pd.DataFrame(postings_list).drop(columns=["raw_record"], errors="ignore").to_csv(index=False).encode("utf-8")
        if postings_list
        else b"job_id,title,company,location\n"
    )

    with d1:
        st.download_button(
            "Download JSON Report",
            data=json_bytes,
            file_name="talent_market_brief.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download Markdown Report",
            data=md_bytes,
            file_name="talent_market_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Download Postings CSV",
            data=csv_bytes,
            file_name="talent_market_postings.csv",
            mime="text/csv",
            use_container_width=True,
        )
