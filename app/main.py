"""
Valorant Predictive Intelligence — Home Dashboard

Entry point:  streamlit run app/main.py

On first load:
  - Starts the background scheduler (which triggers auto_init_if_empty)
  - Shows a live pipeline status banner while bootstrapping
  - Auto-refreshes every 15s while bootstrapping

Once READY:
  - Shows live match data, Elo leaderboard, latest predictions, entity counts
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

import config
from app.prediction_utils import (
    apply_prediction_filters,
    event_options as prediction_event_options,
    format_local_match_time,
    format_match_eta,
    load_predictions,
    local_today,
    local_timezone_label,
)
from config import PipelineStatus
from app.styles import inject_css, section_label, status_badge

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VAL INTEL",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


# ─────────────────────────────────────────────────────────────────────────────
#  START BACKGROUND SCHEDULER (exactly once per process)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def _start_scheduler():
    from src.scheduler import start_scheduler
    start_scheduler()
    return True

_start_scheduler()


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD LIVE DATA
# ─────────────────────────────────────────────────────────────────────────────

from src.auto_pipeline import get_dashboard_summary
data = get_dashboard_summary()
predictions_df = load_predictions()

pipeline_status  = data["pipeline_status"]
pipeline_message = data["pipeline_message"]
is_bootstrapping = pipeline_status in (
    PipelineStatus.BOOTSTRAPPING,
    PipelineStatus.BUILDING_FEATURES,
    PipelineStatus.TRAINING,
    PipelineStatus.GENERATING_PREDICTIONS,
)

today_local = local_today()
home_event_options = prediction_event_options(predictions_df)


# ─────────────────────────────────────────────────────────────────────────────
#  AUTO-REFRESH while bootstrapping
# ─────────────────────────────────────────────────────────────────────────────

if is_bootstrapping:
    st.markdown(
        '<meta http-equiv="refresh" content="15">',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

# Status badge helper
STATUS_BADGE_MAP = {
    PipelineStatus.EMPTY:                  ("EMPTY",        "warn"),
    PipelineStatus.BOOTSTRAPPING:          ("BOOTSTRAPPING","info"),
    PipelineStatus.BUILDING_FEATURES:      ("BUILDING",     "info"),
    PipelineStatus.TRAINING:               ("TRAINING",     "info"),
    PipelineStatus.GENERATING_PREDICTIONS: ("PREDICTING",   "info"),
    PipelineStatus.READY:                  ("READY",        "ok"),
    PipelineStatus.UPDATING:               ("UPDATING",     "info"),
    PipelineStatus.ERROR:                  ("ERROR",        "error"),
}
ps_label, ps_color = STATUS_BADGE_MAP.get(pipeline_status, ("UNKNOWN", "warn"))

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding:1.2rem 0 1rem;">
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.6rem;
                        font-weight:700; letter-spacing:0.12em; color:#ff4655;">
                ◈ VAL INTEL
            </div>
            <div style="font-size:0.7rem; color:#8888aa; letter-spacing:0.18em;
                        text-transform:uppercase; margin-top:2px;">
                Predictive Intelligence
            </div>
        </div>
        <hr style="border-color:rgba(255,70,85,0.2);">
        """,
        unsafe_allow_html=True,
    )

    model_ok = data["model_trained"]
    sched_ok = data["scheduler_running"]

    st.markdown(
        f"""
        <div style="padding:0.4rem 0; font-size:0.82rem; line-height:2.3;">
            Pipeline &nbsp;{status_badge(ps_label, ps_color)}<br>
            Model &nbsp;&nbsp;&nbsp;{status_badge("READY" if model_ok else "UNTRAINED",
                                      "ok" if model_ok else "warn")}<br>
            Scheduler &nbsp;{status_badge("RUNNING" if sched_ok else "STOPPED",
                                          "ok" if sched_ok else "warn")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pipeline_message:
        st.markdown(
            f'<div style="font-size:0.78rem; color:#8888aa; padding:0.3rem 0;">'
            f'{pipeline_message}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)

    if not is_bootstrapping:
        if st.button("⚡ Full Update Now", use_container_width=True,
                     help="Ingest → Elo → Features → Train → Predict"):
            st.session_state["run_full_update"] = True

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)
    st.caption(f"© 2026 VAL INTEL · {datetime.utcnow():%H:%M UTC}")


# ─────────────────────────────────────────────────────────────────────────────
#  FULL UPDATE (sidebar button)
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.pop("run_full_update", False):
    with st.status("Running full pipeline…", expanded=True) as _s:
        from src.auto_pipeline import update_pipeline
        _res = update_pipeline(retrain=True)
        for _line in _res.get("log", []):
            st.write(_line)
        _s.update(
            label=(
                f"Update complete — {_res['new_matches']} new matches, "
                f"{_res['predictions']} predictions"
            ),
            state="complete" if not _res["errors"] else "error",
        )
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="padding:1.8rem 0 0.4rem;">
        <div style="font-family:'Rajdhani',sans-serif; font-size:2.5rem; font-weight:700;
                    letter-spacing:0.08em; color:#e8e8f5; line-height:1.1;">
            VALORANT <span style="color:#ff4655;">2026</span>
        </div>
        <div style="font-family:'Rajdhani',sans-serif; font-size:1rem; font-weight:500;
                    letter-spacing:0.2em; color:#8888aa; text-transform:uppercase; margin-top:2px;">
            Match Prediction Intelligence Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<hr style='border-color:rgba(255,70,85,0.2); margin:0.6rem 0 1.2rem;'>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
#  BOOTSTRAP BANNER
# ─────────────────────────────────────────────────────────────────────────────

if is_bootstrapping:
    BOOTSTRAP_MSGS = {
        PipelineStatus.BOOTSTRAPPING:          "Ingesting VCT match history 2021→present…",
        PipelineStatus.BUILDING_FEATURES:      "Building feature matrix…",
        PipelineStatus.TRAINING:               "Training prediction models…",
        PipelineStatus.GENERATING_PREDICTIONS: "Generating predictions for upcoming matches…",
    }
    detail = BOOTSTRAP_MSGS.get(pipeline_status, pipeline_message or "Working…")

    st.markdown(
        f"""
        <div style="background:rgba(0,212,255,0.08); border:1px solid rgba(0,212,255,0.3);
                    border-radius:4px; padding:1.2rem 1.5rem; margin-bottom:1.5rem;">
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.1rem; font-weight:600;
                        letter-spacing:0.06em; color:#00d4ff; margin-bottom:0.4rem;">
                ⏳ FIRST-TIME SETUP IN PROGRESS
            </div>
            <div style="font-size:0.9rem; color:#8888aa; margin-bottom:0.5rem;">
                {detail}
            </div>
            <div style="font-size:0.82rem; color:#666688;">
                Ingesting all major VCT events from 2021 to present.
                This runs <b style="color:#e8e8f5;">once</b> and takes 20–60 minutes depending
                on internet speed. The page auto-refreshes every 15 seconds.
                You can monitor progress in the Activity Log below.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif pipeline_status == PipelineStatus.EMPTY:
    st.warning(
        "Database is empty and no bootstrap is running. "
        "Go to **Data Update** and click **Full Update Pipeline** to initialise.",
        icon="⚠️",
    )

elif pipeline_status == PipelineStatus.ERROR:
    st.error(
        f"Pipeline error: {pipeline_message}. "
        "Check the Activity Log below and try **Data Update → Full Update**.",
        icon="🚨",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  DASHBOARD FILTERS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="margin:0.3rem 0 0.85rem;">
        <div style="font-family:'Rajdhani',sans-serif; font-size:0.86rem; font-weight:700;
                    letter-spacing:0.16em; color:#8888aa; text-transform:uppercase;">
            Dashboard Filters
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

filter_col1, filter_col2, filter_col3 = st.columns([2.2, 3.1, 1.8], gap="medium")
with filter_col1:
    home_event_filter = st.selectbox(
        "Event",
        home_event_options,
        index=0,
        key="home_event_filter",
    )
with filter_col2:
    home_date_mode = st.radio(
        "Date filter",
        ["Preset", "Exact Date", "Date Range"],
        horizontal=True,
        key="home_date_mode",
    )
with filter_col3:
    home_min_conf = st.slider(
        "Min. confidence (%)",
        min_value=50,
        max_value=95,
        value=50,
        step=5,
        key="home_min_conf",
    )

date_control_col, _ = st.columns([2.2, 4.9], gap="medium")
with date_control_col:
    if home_date_mode == "Preset":
        home_date_preset = st.selectbox(
            "Preset",
            ["All Dates", "Today", "Next 7 Days", "This Month"],
            index=0,
            key="home_date_preset",
        )
        home_exact_date = today_local
        home_date_range = (today_local, today_local + timedelta(days=6))
    elif home_date_mode == "Exact Date":
        home_exact_date = st.date_input(
            "Match date",
            value=today_local,
            key="home_exact_date",
        )
        home_date_preset = "All Dates"
        home_date_range = (today_local, today_local + timedelta(days=6))
    else:
        home_date_range = st.date_input(
            "Match date range",
            value=(today_local, today_local + timedelta(days=6)),
            key="home_date_range",
        )
        home_date_preset = "All Dates"
        home_exact_date = today_local

filtered_predictions_df, home_active_date_label, home_filter_bits = apply_prediction_filters(
    predictions_df,
    min_conf=home_min_conf,
    event_filter=home_event_filter,
    date_filter_mode=home_date_mode,
    date_preset=home_date_preset,
    exact_date=home_exact_date,
    date_range=home_date_range,
)
preview_limit = 8
preview_matches = filtered_predictions_df.head(preview_limit)

filter_summary = []
if not predictions_df.empty:
    filter_summary.append(f"{len(filtered_predictions_df)} matches match current filters")
if home_active_date_label != "All Dates":
    filter_summary.append(home_active_date_label)
if home_event_filter != "All":
    filter_summary.append(home_event_filter)
filter_summary.append(f"Times shown in {local_timezone_label()}")
st.caption(" · ".join(filter_summary))


# ─────────────────────────────────────────────────────────────────────────────
#  STATS STRIP — 6 entity count metrics
# ─────────────────────────────────────────────────────────────────────────────

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.metric("Matches",     f"{data['total_matches']:,}" if data['total_matches'] else "—")
with c2:
    st.metric("Teams",       f"{data['total_teams']:,}"   if data['total_teams']   else "—")
with c3:
    st.metric("Maps Played", f"{data['total_maps']:,}"    if data['total_maps']    else "—")
with c4:
    st.metric("Players",     f"{data['total_players']:,}" if data['total_players'] else "—")
with c5:
    acc = data.get("model_accuracy")
    model_disp = (
        data["model_name"].replace("_"," ").title()
        if data["model_trained"] else "None"
    )
    st.metric("Model",       model_disp)
with c6:
    st.metric("Predictions", f"{data['prediction_count']:,}" if data['prediction_count'] else "—")

st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN COLUMNS — predictions + Elo leaderboard
# ─────────────────────────────────────────────────────────────────────────────

col_left, col_right = st.columns([3, 2], gap="large")


# ── LEFT: Latest Predictions ──────────────────────────────────────────────────
with col_left:
    section_label(f"Latest Predictions · {len(filtered_predictions_df)} matches")

    if predictions_df.empty:
        empty_msg = (
            "Predictions will appear here after bootstrap completes."
            if is_bootstrapping else
            "No predictions yet — go to the Predictions page to generate them."
        )
        st.markdown(
            f"""
            <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                        border-radius:4px; padding:2rem; text-align:center; color:#8888aa;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">🎯</div>
                <div style="font-family:'Rajdhani',sans-serif; letter-spacing:0.08em;
                            font-size:1.05rem;">No predictions yet</div>
                <div style="font-size:0.83rem; margin-top:0.4rem;">{empty_msg}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif preview_matches.empty:
        st.markdown(
            f"""
            <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                        border-radius:4px; padding:2rem; text-align:center; color:#8888aa;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">🗂️</div>
                <div style="font-family:'Rajdhani',sans-serif; letter-spacing:0.08em;
                            font-size:1.05rem;">No matches in view</div>
                <div style="font-size:0.83rem; margin-top:0.4rem;">
                    No prediction cards match the current filters ({' · '.join(home_filter_bits)}).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for _, row in preview_matches.iterrows():
            team_a = str(row.get("team_a", "Team A"))
            team_b = str(row.get("team_b", "Team B"))
            prob_a = float(row.get("team_a_win_prob", 0.5))
            prob_b = 1.0 - prob_a
            pct_a = f"{prob_a*100:.1f}%"
            pct_b = f"{prob_b*100:.1f}%"
            a_bold = "font-weight:700; color:#ff4655;" if prob_a >= prob_b else "color:#8888aa;"
            b_bold = "font-weight:700; color:#00d4ff;" if prob_b > prob_a else "color:#8888aa;"
            event_name = str(row.get("_event_name", "")).strip()
            stage_name = str(row.get("event_series") or row.get("stage") or "").strip()
            local_time_text = format_local_match_time(row.get("_match_dt_local", pd.NaT))
            eta_text = format_match_eta(row.get("_match_dt_local", pd.NaT), row.get("status", ""))

            meta_parts = []
            if stage_name and stage_name != event_name:
                meta_parts.append(stage_name)
            if local_time_text:
                meta_parts.append(local_time_text)
            if eta_text:
                meta_parts.append(eta_text)

            meta_html = ""
            if event_name or meta_parts:
                meta_html = (
                    '<div style="margin-top:0.42rem;">'
                    + (
                        f'<div style="font-size:0.8rem; color:#e8e8f5;">{event_name}</div>'
                        if event_name else ""
                    )
                    + (
                        '<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.72rem; '
                        'color:#8888aa; margin-top:0.18rem;">'
                        + " &nbsp;·&nbsp; ".join(meta_parts)
                        + "</div>"
                        if meta_parts else ""
                    )
                    + "</div>"
                )

            st.markdown(
                f"""
                <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                            border-radius:4px; padding:0.75rem 1rem; margin-bottom:0.45rem;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.35rem;">
                        <span style="font-family:'Rajdhani',sans-serif; font-size:0.95rem;
                                     letter-spacing:0.04em; {a_bold}">{team_a}</span>
                        <span style="font-family:'Rajdhani',sans-serif; font-size:0.95rem;
                                     letter-spacing:0.04em; {b_bold}">{team_b}</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span style="font-family:'Share Tech Mono',monospace; font-size:0.8rem;
                                     color:#ff4655; min-width:40px;">{pct_a}</span>
                        <div style="flex:1; height:6px; background:#2a2a50;
                                    border-radius:3px; overflow:hidden;">
                            <div style="width:{pct_a}; height:100%;
                                        background:linear-gradient(90deg,#ff4655,#ff8c94);
                                        border-radius:3px;"></div>
                        </div>
                        <span style="font-family:'Share Tech Mono',monospace; font-size:0.8rem;
                                     color:#00d4ff; min-width:40px; text-align:right;">{pct_b}</span>
                    </div>
                    {meta_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        if len(filtered_predictions_df) > len(preview_matches):
            st.caption(
                f"+ {len(filtered_predictions_df) - len(preview_matches)} more matching cards on the Predictions page"
            )


# ── RIGHT: Elo Leaderboard + Status ──────────────────────────────────────────
with col_right:
    section_label("Team Elo Leaderboard")

    elo_teams = data["elo_top_teams"]

    if not elo_teams:
        st.markdown(
            """
            <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                        border-radius:4px; padding:1.5rem; text-align:center; color:#8888aa;">
                <div style="font-family:'Rajdhani',sans-serif; letter-spacing:0.08em;">
                    No Elo data yet
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        max_elo   = float(max(t["elo"] for t in elo_teams))
        floor_elo = min(float(min(t["elo"] for t in elo_teams)), 1400.0)
        elo_range = max(max_elo - floor_elo, 1)

        for rank, team in enumerate(elo_teams, 1):
            elo_val = float(team["elo"])
            bar_pct = (elo_val - floor_elo) / elo_range * 100
            rank_color = (
                "#ffd700" if rank == 1 else
                "#c0c0c0" if rank == 2 else
                "#cd7f32" if rank == 3 else "#8888aa"
            )
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:8px; padding:0.32rem 0;
                            border-bottom:1px solid rgba(255,255,255,0.04);">
                    <span style="font-family:'Share Tech Mono',monospace; font-size:0.75rem;
                                 color:{rank_color}; min-width:24px;">#{rank}</span>
                    <div style="flex:1; min-width:0;">
                        <div style="font-family:'Rajdhani',sans-serif; font-size:0.9rem;
                                    font-weight:600; color:#e8e8f5; white-space:nowrap;
                                    overflow:hidden; text-overflow:ellipsis;">
                            {team['team_name']}
                        </div>
                        <div style="height:3px; background:#2a2a50; border-radius:2px; margin-top:3px;">
                            <div style="width:{bar_pct:.1f}%; height:100%;
                                        background:linear-gradient(90deg,#ff4655,#7e5bef);
                                        border-radius:2px;"></div>
                        </div>
                    </div>
                    <span style="font-family:'Share Tech Mono',monospace; font-size:0.82rem;
                                 color:#ff4655; min-width:52px; text-align:right;">
                        {elo_val:.0f}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Pipeline timestamps + model accuracy ──────────────────────────────────
    st.markdown("<div style='margin-top:1.4rem;'></div>", unsafe_allow_html=True)
    section_label("Pipeline Status")

    acc_str = f"{data['model_accuracy']:.1%}" if data.get("model_accuracy") else "—"
    ll_str  = f"{data['model_log_loss']:.4f}" if data.get("model_log_loss")  else "—"

    st.markdown(
        f"""
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-radius:4px; padding:0.8rem 1rem;
                    font-family:'Share Tech Mono',monospace; font-size:0.78rem;
                    color:#8888aa; line-height:2.1;">
            Status &nbsp;&nbsp;&nbsp;<span style="color:#e8e8f5;">{ps_label}</span><br>
            Last update &nbsp;<span style="color:#e8e8f5;">{data['last_update']}</span><br>
            Last train &nbsp;&nbsp;<span style="color:#e8e8f5;">{data['last_train']}</span><br>
            Accuracy &nbsp;&nbsp;&nbsp;<span style="color:#00ff94;">{acc_str}</span>
            &nbsp; Log-loss &nbsp;<span style="color:#00ff94;">{ll_str}</span><br>
            Scheduler &nbsp;&nbsp;{status_badge(
                "RUNNING" if data['scheduler_running'] else "STOPPED",
                "ok" if data['scheduler_running'] else "warn"
            )}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  RECENT MATCHES
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:2rem 0 1rem;'>",
    unsafe_allow_html=True,
)
section_label("Recent Match Results")

if not data["recent_matches"]:
    st.info(
        "No match data yet. "
        + ("Bootstrap is running — check back in a few minutes." if is_bootstrapping
           else "Use Data Update to ingest matches.")
    )
else:
    rdf = pd.DataFrame(data["recent_matches"])
    rdf["Score"] = rdf["team_a_score"].astype(str) + " – " + rdf["team_b_score"].astype(str)
    rdf["Date"]  = rdf["date"].str[:10]
    rdf["Match"] = rdf["team_a"] + " vs " + rdf["team_b"]
    st.dataframe(
        rdf[["Date", "Match", "Score", "winner", "event"]].rename(
            columns={"winner": "Winner", "event": "Event"}
        ).reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  ENTITY COUNTS BAR
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1rem 0 1rem;'>",
    unsafe_allow_html=True,
)
section_label("Database Summary")

ec1, ec2, ec3, ec4, ec5 = st.columns(5)
labels = ["Matches", "Teams", "Maps", "Players", "Feature Rows"]
values = [
    data["total_matches"],
    data["total_teams"],
    data["total_maps"],
    data["total_players"],
    data["feature_rows"],
]
for col, lbl, val in zip([ec1, ec2, ec3, ec4, ec5], labels, values):
    with col:
        st.markdown(
            f"""
            <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                        border-radius:4px; padding:0.6rem 0.8rem; text-align:center;">
                <div style="font-family:'Rajdhani',sans-serif; font-size:0.72rem;
                            letter-spacing:0.1em; color:#8888aa; text-transform:uppercase;">
                    {lbl}
                </div>
                <div style="font-family:'Share Tech Mono',monospace; font-size:1.4rem;
                            color:#ff4655; margin-top:2px;">
                    {f"{val:,}" if val else "—"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  ACTIVITY LOG
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
    unsafe_allow_html=True,
)

with st.expander(
    f"Activity Log  ({len(data['logs'])} entries)",
    expanded=is_bootstrapping,
):
    logs = data["logs"]
    if not logs:
        st.caption("No activity recorded yet.")
    else:
        STATUS_COLORS = {
            "success":  "#00ff94",
            "complete": "#00ff94",
            "error":    "#ff4655",
            "started":  "#00d4ff",
            "partial":  "#ffb347",
            "skipped":  "#8888aa",
        }
        for entry in logs:
            color = STATUS_COLORS.get(entry.get("status", ""), "#8888aa")
            st.markdown(
                f"""
                <div style="display:flex; gap:10px; padding:0.28rem 0;
                            border-bottom:1px solid rgba(255,255,255,0.04);
                            font-family:'Share Tech Mono',monospace; font-size:0.75rem;">
                    <span style="color:#666688; min-width:140px;">
                        {entry.get('ts','')[:16]}</span>
                    <span style="color:{color}; min-width:65px; font-weight:600;">
                        {entry.get('status','').upper()}</span>
                    <span style="color:#8888aa; min-width:130px;">
                        {entry.get('action','')}</span>
                    <span style="color:#aaaacc; word-break:break-all;">
                        {entry.get('details','')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding:2rem 0 1rem; color:#444466;
                font-size:0.72rem; letter-spacing:0.1em; text-transform:uppercase;
                font-family:'Share Tech Mono',monospace;
                border-top:1px solid rgba(255,255,255,0.04); margin-top:2rem;">
        VAL INTEL · Data sourced from VLR.gg · Not affiliated with Riot Games
        · Auto-updates every 6h
    </div>
    """,
    unsafe_allow_html=True,
)
