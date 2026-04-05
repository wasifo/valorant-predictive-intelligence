from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

import config
from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, page_header, section_label
from src import state


st.set_page_config(
    page_title="Update Data · VAL INTEL",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

with st.sidebar:
    render_sidebar_navigation("update_data")

page_header("Update Data", "Run focused refresh jobs without digging through the broader lab pages.")

pages_input = st.number_input(
    "Recent pages to scrape",
    min_value=1,
    max_value=100,
    value=5,
    step=1,
    help="Each completed-match page is roughly 20 match results.",
)

event_keys = list(config.VCT_EVENT_IDS.keys())
selected_event = st.selectbox(
    "Specific VCT event (optional)",
    options=["(use recent pages)"] + event_keys,
)

force_retrain = st.checkbox("Force retrain during full update", value=False)
stats_limit = st.number_input(
    "Stats refresh match cap",
    min_value=0,
    max_value=5000,
    value=250,
    step=50,
    help="0 means refresh all cached completed matches.",
)


def _render_log(lines: list[str]) -> None:
    for line in lines:
        if line.strip():
            st.write(line)


section_label("Update Actions")
col_full, col_ingest, col_stats, col_predict = st.columns(4)

with col_full:
    if st.button("Full Update Pipeline", width="stretch"):
        with st.status("Running full update…", expanded=True) as status_box:
            from src.auto_pipeline import update_pipeline

            result = update_pipeline(
                pages=int(pages_input),
                event_id=None if selected_event == "(use recent pages)" else config.VCT_EVENT_IDS.get(selected_event, selected_event),
                retrain=True,
                force_retrain=force_retrain,
            )
            _render_log(result.get("log", []))
            status_box.update(
                label=f"Update complete · {result.get('new_matches', 0)} new matches · {result.get('predictions', 0)} predictions",
                state="complete" if not result.get("errors") else "error",
            )

with col_ingest:
    if st.button("Ingest Only", width="stretch"):
        with st.status("Ingesting data…", expanded=True) as status_box:
            from src.ingest import Ingestor

            ingestor = Ingestor()
            if selected_event == "(use recent pages)":
                new_matches = ingestor.ingest_recent_pages(n=int(pages_input))
            else:
                event_id = config.VCT_EVENT_IDS.get(selected_event, selected_event)
                new_matches = ingestor.ingest_event(event_id)
            state.refresh_db_counts()
            st.write(f"New matches ingested: {int(new_matches or 0)}")
            status_box.update(label="Ingest complete", state="complete")

with col_stats:
    if st.button("Refresh Stats Cache", width="stretch"):
        with st.status("Refreshing stats facts…", expanded=True) as status_box:
            from src.ingest import Ingestor

            ingestor = Ingestor()
            refresh_result = ingestor.refresh_completed_stats(limit=None if int(stats_limit) == 0 else int(stats_limit))
            for key, value in refresh_result.items():
                st.write(f"{key}: {value}")
            status_box.update(label="Stats refresh complete", state="complete")

with col_predict:
    if st.button("Predict Upcoming", width="stretch"):
        with st.status("Generating upcoming predictions…", expanded=True) as status_box:
            from src.auto_pipeline import generate_predictions

            pred_df = generate_predictions()
            st.write(f"Predictions generated: {len(pred_df)}")
            status_box.update(label="Prediction refresh complete", state="complete")

section_label("Current State")
st.caption(f"Last update: {state.last_update_str()} · Last train: {state.last_train_str()} · Last predict: {state.last_predict_str()}")
