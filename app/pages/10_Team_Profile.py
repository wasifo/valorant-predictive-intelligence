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
from src.stats_center import TEAM_METRICS
from src.stats_profiles import TEAM_RELIANCE_METRICS, build_team_profile, build_team_side_split_table, list_team_options


st.set_page_config(
    page_title="Team Profile · VAL INTEL",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()
team_options = list_team_options(facts.get("team_map_facts"))

with st.sidebar:
    render_sidebar_navigation("team_profile")

render_page_shell("Team Profile", "Overview metrics, player reliance, map pool, and event history for a team.")
st.page_link("pages/6_Team_Analytics.py", label="Back to Team Explorer", icon="↩️")

if team_options.empty:
    render_empty_state("No team profiles are available yet.")
    st.stop()

query_team_id = st.query_params.get("team_id")
option_ids = team_options["team_id"].tolist()
default_index = option_ids.index(query_team_id) if query_team_id in option_ids else 0

selected_team_id = st.selectbox(
    "Team",
    options=option_ids,
    index=default_index,
    format_func=lambda team_id: team_options.loc[team_options["team_id"] == team_id, "label"].iloc[0],
)
st.query_params["team_id"] = selected_team_id

profile = build_team_profile(facts, selected_team_id)
if not profile:
    render_empty_state("The selected team does not have profile data in the current scope.")
    st.stop()

overview = profile["overview"]


def _fmt(value, pattern: str) -> str:
    return pattern.format(value) if pd.notna(value) else "—"


cards = st.columns(5)
summary = [
    ("Match Win%", _fmt(overview.get("match_win_pct"), "{:.1%}"), profile["team_name"], "#ff4655"),
    ("Map Win%", _fmt(overview.get("map_win_pct"), "{:.1%}"), f"{int(overview.get('maps', 0))} maps", "#00d4ff"),
    ("Attack Win%", _fmt(overview.get("attack_round_win_pct"), "{:.1%}"), "Attack rounds", "#00ff94"),
    ("Defense Win%", _fmt(overview.get("defense_round_win_pct"), "{:.1%}"), "Defense rounds", "#ffd700"),
    ("Pistol Win%", _fmt(overview.get("pistol_win_pct"), "{:.1%}"), "Pistol rounds", "#ffb347"),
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

_latest_str = _latest.strftime("%Y-%m-%d") if _latest is not None else "unknown"
_oldest_str = _oldest.strftime("%Y-%m-%d") if _oldest is not None else "unknown"
_span_days = freshness.get("data_span_days", 0)

_stale_warning = ""
if _staleness is not None and _staleness > 90:
    _stale_warning = (
        f' &nbsp;{status_badge(f"⚠ DATA MAY BE STALE — newest record is {_staleness} days old", "warn")}'
    )

st.markdown(
    f'<div style="display:flex; flex-wrap:wrap; gap:0.7rem; align-items:center; '
    f'padding:0.5rem 0 0.7rem; font-size:0.78rem; color:#8888aa; '
    f'font-family:\'Share Tech Mono\',monospace;">'
    f'{status_badge(f"Latest: {_latest_str}", "ok" if _staleness is not None and _staleness <= 90 else "warn")}'
    f' &nbsp;{status_badge(f"{_total_maps} maps · {_total_matches} matches", "info")}'
    f' &nbsp;{status_badge(f"{_oldest_str} → {_latest_str}", "info")}'
    f'{_stale_warning}'
    f'</div>',
    unsafe_allow_html=True,
)

if _staleness is not None and _staleness > 90:
    st.caption(
        "This team's stats data may be incomplete. To refresh, run: "
        "`python run_pipeline.py ingest --pages 10` then `python run_pipeline.py stats-refresh`"
    )

tab_contrib, tab_map_pool, tab_events, tab_cards = st.tabs(["Contributions", "Map Pool", "Events", "Stat Cards"])

with tab_contrib:
    section_label("Player Contribution")
    contrib = profile["contribution"]
    st.dataframe(
        display_frame(select_columns(contrib, ["player", "maps", "matches", "kills", "first_kills", "kill_share", "entry_share", "rating", "acs"])),
        width="stretch",
        hide_index=True,
    )
    if not contrib.empty:
        fig = px.bar(contrib.head(8), x="player", y="kill_share", title=f"{profile['team_name']} · Kill Share by Player")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e8f5"))
        st.plotly_chart(fig, width="stretch")
    st.dataframe(
        display_frame(build_team_side_split_table(facts["team_map_facts"][facts["team_map_facts"]["team_id"] == selected_team_id])),
        width="stretch",
        hide_index=True,
    )

with tab_map_pool:
    section_label("Map Pool Overview")
    st.dataframe(
        display_frame(select_columns(profile["map_pool"], ["map_name", "maps", "matches", "map_win_pct", "avg_round_diff"])),
        width="stretch",
        hide_index=True,
    )

with tab_events:
    section_label("Event History")
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(
            display_frame(select_columns(profile["event_history"], ["rank", "event_name", "maps", "matches", "map_win_pct", "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct"])),
            width="stretch",
            hide_index=True,
        )
    with c2:
        st.dataframe(
            display_frame(select_columns(profile["recent_matches"], ["date", "event_name", "stage_name", "opponent", "maps", "map_wins", "round_diff"])),
            width="stretch",
            hide_index=True,
        )

with tab_cards:
    section_label("Willminder-Style Cards")
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Best Event Windows", profile["event_history"], label_col="event_name", metric_col="map_win_pct", metrics=TEAM_METRICS, accent="#00d4ff")
        render_stat_post_card("Map Pool Strength", profile["map_pool"], label_col="map_name", metric_col="map_win_pct", metrics={"map_win_pct": TEAM_METRICS["map_win_pct"]}, accent="#00ff94")
    with c2:
        render_stat_post_card("Team Reliance", profile["contribution"], label_col="player", metric_col="kill_share", metrics={"kill_share": TEAM_RELIANCE_METRICS["top_player_kill_share"]}, accent="#ffd700", footer="Kill-share reliance is live. Clutch conversion remains unavailable until richer round events are scraped.")
