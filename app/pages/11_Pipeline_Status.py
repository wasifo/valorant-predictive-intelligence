from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.prediction_utils import predictions_age_hours
from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, page_header, section_label, status_badge
from config import PipelineStatus
from src import state
from src.auto_pipeline import get_dashboard_summary


st.set_page_config(
    page_title="Pipeline Status · VAL INTEL",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


_STATUS_BADGES = {
    PipelineStatus.EMPTY: ("EMPTY", "warn"),
    PipelineStatus.BOOTSTRAPPING: ("BOOTSTRAPPING", "info"),
    PipelineStatus.BUILDING_FEATURES: ("BUILDING", "info"),
    PipelineStatus.TRAINING: ("TRAINING", "info"),
    PipelineStatus.GENERATING_PREDICTIONS: ("PREDICTING", "info"),
    PipelineStatus.READY: ("READY", "ok"),
    PipelineStatus.UPDATING: ("UPDATING", "info"),
    PipelineStatus.ERROR: ("ERROR", "error"),
}


with st.sidebar:
    render_sidebar_navigation("pipeline_status")

page_header("Pipeline Status", "Pipeline health, freshness, counts, and recent activity.")

summary = get_dashboard_summary()
counts = state.get_counts()
logs = pd.DataFrame(state.get_logs(40))
details = pd.DataFrame([state.get_state().get("last_update_details", {})]).dropna(axis=1, how="all")
pred_age = predictions_age_hours()

status_label, status_color = _STATUS_BADGES.get(summary.get("pipeline_status"), ("UNKNOWN", "warn"))

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(status_badge(status_label, status_color), unsafe_allow_html=True)
    st.caption("Pipeline")
with c2:
    st.markdown(status_badge("READY" if summary.get("model_trained") else "UNTRAINED", "ok" if summary.get("model_trained") else "warn"), unsafe_allow_html=True)
    st.caption("Model")
with c3:
    st.markdown(status_badge("RUNNING" if summary.get("scheduler_running") else "STOPPED", "ok" if summary.get("scheduler_running") else "warn"), unsafe_allow_html=True)
    st.caption("Scheduler")
with c4:
    if pred_age is None:
        st.markdown(status_badge("NO DATA", "warn"), unsafe_allow_html=True)
    elif pred_age < 1:
        st.markdown(status_badge("FRESH", "ok"), unsafe_allow_html=True)
    elif pred_age < 4:
        st.markdown(status_badge(f"{pred_age:.0f}h OLD", "info"), unsafe_allow_html=True)
    else:
        st.markdown(status_badge("STALE", "warn"), unsafe_allow_html=True)
    st.caption("Predictions")

if summary.get("pipeline_message"):
    st.info(str(summary["pipeline_message"]))

section_label("Latest Timestamps")
t1, t2, t3 = st.columns(3)
with t1:
    st.metric("Last Update", summary.get("last_update") or "Never")
with t2:
    st.metric("Last Train", summary.get("last_train") or "Never")
with t3:
    st.metric("Last Predict", state.last_predict_str())

section_label("Entity Counts")
count_cols = st.columns(5)
count_pairs = [
    ("Matches", counts.get("matches", 0)),
    ("Maps", counts.get("maps", 0)),
    ("Teams", counts.get("teams", 0)),
    ("Players", counts.get("players", 0)),
    ("Predictions", counts.get("predictions", 0)),
]
for col, (label, value) in zip(count_cols, count_pairs):
    with col:
        st.metric(label, f"{int(value):,}" if value else "0")

section_label("Last Update Details")
if details.empty:
    st.caption("No persisted update details yet.")
else:
    st.dataframe(details, width="stretch", hide_index=True)

section_label("Recent Activity")
if logs.empty:
    st.caption("No activity logs recorded yet.")
else:
    st.dataframe(logs, width="stretch", hide_index=True)
