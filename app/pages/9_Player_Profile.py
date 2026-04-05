from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import plotly.express as px
import pandas as pd
import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.stats_ui import display_frame, load_stats_bundle, render_empty_state, render_page_shell, render_stat_post_card, select_columns
from app.styles import intel_card, section_label, status_badge
from src.stats_center import PLAYER_METRICS
from src.stats_profiles import PROFILE_TREND_METRICS, build_player_profile, list_player_options


st.set_page_config(
    page_title="Player Profile · VAL INTEL",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()
player_options = list_player_options(facts.get("player_facts"))

with st.sidebar:
    render_sidebar_navigation("player_profile")

render_page_shell("Player Profile", "Historical player overview with trends, map splits, event splits, and stat cards.")
st.page_link("pages/5_Player_Explorer.py", label="Back to Player Explorer", icon="↩️")

if player_options.empty:
    render_empty_state("No player profiles are available yet.")
    st.stop()

query_player_id = st.query_params.get("player_id")
option_ids = player_options["player_id"].tolist()
default_index = option_ids.index(query_player_id) if query_player_id in option_ids else 0

selected_player_id = st.selectbox(
    "Player",
    options=option_ids,
    index=default_index,
    format_func=lambda player_id: player_options.loc[player_options["player_id"] == player_id, "label"].iloc[0],
)
st.query_params["player_id"] = selected_player_id

profile = build_player_profile(facts, selected_player_id)
if not profile:
    render_empty_state("The selected player does not have profile data in the current scope.")
    st.stop()

overview = profile["overview"]


def _fmt(value, pattern: str, suffix: str = "") -> str:
    return f"{pattern.format(value)}{suffix}" if pd.notna(value) else "—"


cards = st.columns(5)
summary = [
    ("Rating", _fmt(overview.get("rating"), "{:.2f}"), profile["player_name"], "#ff4655"),
    ("ACS", _fmt(overview.get("acs"), "{:.1f}"), profile["team_name"], "#00d4ff"),
    ("KAST", _fmt(overview.get("kast"), "{:.1f}", "%"), f"{int(overview.get('maps', 0))} maps", "#00ff94"),
    ("Entry%", _fmt(overview.get("entry_success_pct"), "{:.1%}"), "First blood success", "#ffd700"),
    ("HS%", _fmt(overview.get("headshot_pct"), "{:.1f}", "%"), "Headshot rate", "#ffb347"),
]
for col, (title, value, subtitle, accent) in zip(cards, summary):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

# ── Freshness indicator strip ────────────────────────────────────────────────
freshness = profile.get("freshness", {})
_latest = freshness.get("latest_match_date")
_oldest = freshness.get("oldest_match_date")
_staleness = freshness.get("staleness_days")
_total_maps = freshness.get("total_maps", 0)
_total_matches = freshness.get("total_matches", 0)
_latest_match_team = freshness.get("latest_match_team", "")

_latest_str = _latest.strftime("%Y-%m-%d") if _latest is not None else "unknown"
_oldest_str = _oldest.strftime("%Y-%m-%d") if _oldest is not None else "unknown"

_stale_warning = ""
if _staleness is not None and _staleness > 90:
    _stale_warning = (
        f' &nbsp;{status_badge(f"⚠ DATA MAY BE STALE — newest record is {_staleness} days old", "warn")}'
    )

_team_badge = ""
if _latest_match_team:
    _team_badge = f' &nbsp;{status_badge(f"Latest team: {_latest_match_team}", "ok")}'

st.markdown(
    f'<div style="display:flex; flex-wrap:wrap; gap:0.7rem; align-items:center; '
    f'padding:0.5rem 0 0.7rem; font-size:0.78rem; color:#8888aa; '
    f'font-family:\'Share Tech Mono\',monospace;">'
    f'{status_badge(f"Latest match: {_latest_str}", "ok" if _staleness is not None and _staleness <= 90 else "warn")}'
    f' &nbsp;{status_badge(f"{_total_maps} maps · {_total_matches} matches", "info")}'
    f' &nbsp;{status_badge(f"{_oldest_str} → {_latest_str}", "info")}'
    f'{_team_badge}'
    f'{_stale_warning}'
    f'</div>',
    unsafe_allow_html=True,
)

if _staleness is not None and _staleness > 90:
    st.caption(
        "This player's stats data may be incomplete. To refresh, run: "
        "`python run_pipeline.py ingest --event vct_2025_americas_stage2` "
        "then `python run_pipeline.py elo && python run_pipeline.py features`"
    )

tab_trends, tab_maps, tab_events, tab_recent, tab_cards = st.tabs(["Trends", "Map Splits", "Event Splits", "Recent Maps", "Stat Cards"])

with tab_trends:
    section_label("Trend Lines")
    metric = st.selectbox(
        "Trend metric",
        options=list(PROFILE_TREND_METRICS.keys()),
        format_func=lambda key: PROFILE_TREND_METRICS[key]["label"],
        key="player_profile_metric",
    )
    trend = profile["trend"].copy()
    if trend.empty:
        st.info("No trend rows are available.")
    else:
        fig = px.line(trend, x="date", y=metric, markers=True, title=f"{profile['player_name']} · {PROFILE_TREND_METRICS[metric]['label']}")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e8f5"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Player side splits and clutch trend are not source-backed yet from the current VLR cache.")

with tab_maps:
    section_label("Map Splits")
    st.dataframe(
        display_frame(select_columns(profile["map_splits"], ["rank", "map_name", "maps", "rounds", "rating", "acs", "kast", "entry_success_pct", "kills"])),
        width="stretch",
        hide_index=True,
    )

with tab_events:
    section_label("Event Splits")
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(
            display_frame(select_columns(profile["event_splits"], ["rank", "event_name", "maps", "rounds", "rating", "acs", "kast", "entry_success_pct"])),
            width="stretch",
            hide_index=True,
        )
    with c2:
        st.dataframe(
            display_frame(select_columns(profile["stage_splits"], ["rank", "stage_bucket", "maps", "rounds", "rating", "acs", "kast", "entry_success_pct"])),
            width="stretch",
            hide_index=True,
        )

with tab_recent:
    section_label("Recent Maps")
    st.dataframe(
        display_frame(profile["recent_maps"]),
        width="stretch",
        hide_index=True,
    )

with tab_cards:
    section_label("Willminder-Style Stat Cards")
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Best Maps for Player", profile["map_splits"], label_col="map_name", metric_col="rating", metrics=PLAYER_METRICS, accent="#ff4655")
    with c2:
        render_stat_post_card("Best Events for Player", profile["event_splits"], label_col="event_name", metric_col="rating", metrics=PLAYER_METRICS, accent="#00d4ff", footer="Clutch cards remain unavailable until the DB gains clutch-attempt event data.")
