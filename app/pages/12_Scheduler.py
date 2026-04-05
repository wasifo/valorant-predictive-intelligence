from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, page_header, section_label, status_badge
from src import state
from src.scheduler import is_running, start_scheduler, status, stop_scheduler


st.set_page_config(
    page_title="Scheduler · VAL INTEL",
    page_icon="⏱️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

with st.sidebar:
    render_sidebar_navigation("scheduler")

page_header("Scheduler", "Background automation health, cadence, and recent scheduler events.")

if st.session_state.pop("scheduler_start_now", False):
    start_scheduler()
    st.rerun()

if st.session_state.pop("scheduler_stop_now", False):
    stop_scheduler()
    st.rerun()

scheduler_info = status()
scheduler_logs = pd.DataFrame([row for row in state.get_logs(60) if row.get("source") == "scheduler"])

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(status_badge("RUNNING" if is_running() else "STOPPED", "ok" if is_running() else "warn"), unsafe_allow_html=True)
    st.caption("Scheduler State")
with c2:
    st.metric("Cadence", f"{scheduler_info.get('interval_hours', 0):.0f}h")
with c3:
    st.metric("Thread", scheduler_info.get("thread_name") or "Not started")

st.caption("Scheduler state is process-local. Starting it here starts the background worker for this running Streamlit process.")

btn_start, btn_stop = st.columns(2)
with btn_start:
    if st.button("Start Scheduler", width="stretch", disabled=is_running()):
        st.session_state["scheduler_start_now"] = True
        st.rerun()
with btn_stop:
    if st.button("Stop Scheduler", width="stretch", disabled=not is_running()):
        st.session_state["scheduler_stop_now"] = True
        st.rerun()

section_label("Automation Scope")
st.markdown(
    """
    - Bootstrap check on first process start.
    - Maintenance update every configured interval.
    - Daily Intel generation during maintenance runs.
    - Uses the shared app state log for traceability.
    """
)

section_label("Recent Scheduler Events")
if scheduler_logs.empty:
    st.caption("No scheduler log entries yet.")
else:
    st.dataframe(scheduler_logs, width="stretch", hide_index=True)
