from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.stats_ui import (
    display_frame,
    load_stats_bundle,
    render_empty_state,
    render_metric_note,
    render_page_shell,
    render_stat_post_card,
    render_top_filters,
    select_columns,
)
from app.styles import intel_card, section_label
from src.stats_center import TEAM_METRICS
from src.stats_profiles import EVENT_PLAYER_METRICS, build_event_day_leaderboard, build_event_stage_leaderboard, build_team_event_comparison, with_stage_bucket


st.set_page_config(
    page_title="Event Explorer · VAL INTEL",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()

with st.sidebar:
    render_sidebar_navigation("event_explorer")

render_page_shell("Event Explorer", "Best players by event, day, and stage bucket.")

filters       = render_top_filters(facts, key_prefix="event_explorer", include_agent_filter=False)
player_view   = filters["player_view"]
team_map_view = filters["team_map_view"]
thresholds    = filters["thresholds"]

if player_view.empty or team_map_view.empty:
    render_empty_state("No event-level analytics are available for the current filter set.")
    st.stop()

event_metric = st.selectbox(
    "Event leaderboard metric",
    options=list(EVENT_PLAYER_METRICS.keys()),
    format_func=lambda key: EVENT_PLAYER_METRICS[key]["label"],
    key="event_explorer_metric",
)
render_metric_note(event_metric if event_metric != "kast" else "kast_pct")

event_lb      = build_event_stage_leaderboard(player_view, event_metric, scope_col="event_name",   min_maps=max(1, thresholds["min_maps"] // 2), min_rounds=max(24, thresholds["min_rounds"] // 2))
day_lb        = build_event_day_leaderboard(player_view, event_metric,                             min_maps=1, min_rounds=24)
stage_lb      = build_event_stage_leaderboard(with_stage_bucket(player_view), event_metric, scope_col="stage_bucket", min_maps=1, min_rounds=24)
team_event_lb = build_team_event_comparison(team_map_view, "map_win_pct", scope_col="event_name",  min_maps=1)

summary_cols = st.columns(4)
summary_cards = [
    ("Best Event Player", event_lb.iloc[0]["player"]       if not event_lb.empty      else "No data", str(event_lb.iloc[0]["event_name"])       if not event_lb.empty      else "—", "#ff4655"),
    ("Best Event-Day",    day_lb.iloc[0]["player"]         if not day_lb.empty        else "No data", str(day_lb.iloc[0]["scope_day"])           if not day_lb.empty        else "—", "#00d4ff"),
    ("Best Stage Bucket", stage_lb.iloc[0]["player"]       if not stage_lb.empty      else "No data", str(stage_lb.iloc[0]["stage_bucket"])     if not stage_lb.empty      else "—", "#00ff94"),
    ("Best Team Event",   team_event_lb.iloc[0]["team"]    if not team_event_lb.empty else "No data", str(team_event_lb.iloc[0]["event_name"])  if not team_event_lb.empty else "—", "#ffb347"),
]
for col, (title, subtitle, value, accent) in zip(summary_cols, summary_cards):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)

tab_events, tab_days, tab_stages, tab_cards = st.tabs(["Events", "Event Days", "Stages", "Stat Cards"])

with tab_events:
    section_label("Best Players By Event")
    st.dataframe(
        display_frame(select_columns(event_lb, ["rank", "event_name", "player", "team", "maps", "rounds", event_metric, "rating", "acs", "kast", "entry_success_pct"])),
        use_container_width=True, hide_index=True,
    )
    section_label("Best Teams By Event")
    st.dataframe(
        display_frame(select_columns(team_event_lb, ["rank", "event_name", "team", "maps", "matches", "map_win_pct", "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct"])),
        use_container_width=True, hide_index=True,
    )

with tab_days:
    section_label("Event-Day Top Performers")
    st.dataframe(
        display_frame(select_columns(day_lb, ["rank", "event_name", "scope_day", "player", "team", "maps", "rounds", event_metric, "rating", "acs", "kast"])),
        use_container_width=True, hide_index=True,
    )

with tab_stages:
    section_label("Playoffs vs Group / Regular")
    st.dataframe(
        display_frame(select_columns(stage_lb, ["rank", "stage_bucket", "player", "team", "maps", "rounds", event_metric, "rating", "acs", "kast"])),
        use_container_width=True, hide_index=True,
    )

with tab_cards:
    section_label("Willminder-Style Cards")
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Top Event Players", event_lb, label_col="player", metric_col=event_metric, metrics=EVENT_PLAYER_METRICS, accent="#ff4655")
        render_stat_post_card("Event-Day Top Performers", day_lb, label_col="player", metric_col=event_metric, metrics=EVENT_PLAYER_METRICS, accent="#00d4ff", footer="Daily event recaps are fully supported from match-date scope.")
    with c2:
        render_stat_post_card("Playoff vs Group Bucket", stage_lb, label_col="player", metric_col=event_metric, metrics=EVENT_PLAYER_METRICS, accent="#00ff94")
        render_stat_post_card("Best Teams by Event", team_event_lb, label_col="team", metric_col="map_win_pct", metrics=TEAM_METRICS, accent="#ffb347")
