from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from app.sidebar_nav import render_sidebar_navigation, safe_page_link
from app.stats_ui import (
    bar_chart,
    display_frame,
    load_stats_bundle,
    render_active_badges,
    render_empty_state,
    render_metric_note,
    render_page_shell,
    render_stat_post_card,
    render_top_filters,
    select_columns,
)
from app.styles import intel_card, section_label
from src.stats_center import PLAYER_METRICS, build_player_leaderboard
from src.stats_profiles import EVENT_PLAYER_METRICS, build_event_day_leaderboard, build_player_scope_leaderboard, list_player_options, with_stage_bucket


st.set_page_config(
    page_title="Player Explorer · VAL INTEL",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()

with st.sidebar:
    render_sidebar_navigation("player_explorer")

render_page_shell("Player Explorer", "Leaderboards, event splits, and event-day performance for players.")

filters = render_top_filters(facts, key_prefix="player_explorer")
player_view = filters["player_view"]
thresholds = filters["thresholds"]

if player_view.empty:
    render_empty_state("No player stats found for the current filter set.")
    st.stop()

profile_options = list_player_options(player_view)
if not profile_options.empty:
    selector_col, link_col = st.columns([1.8, 0.9])
    selected_player_id = selector_col.selectbox(
        "Open player profile",
        options=profile_options["player_id"].tolist(),
        format_func=lambda player_id: profile_options.loc[profile_options["player_id"] == player_id, "label"].iloc[0],
        key="player_explorer_profile_id",
    )
    with link_col:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        safe_page_link(
            "app/pages/9_Player_Profile.py",
            label="Open Profile",
            icon="👤",
            use_container_width=True,
            query_params={"player_id": selected_player_id},
        )

top_rating = build_player_leaderboard(player_view, "rating", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"], min_rounds=thresholds["min_rounds"])
top_kast = build_player_leaderboard(player_view, "kast", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"], min_rounds=thresholds["min_rounds"])
top_entries = build_player_leaderboard(player_view, "entry_success_pct", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"], min_rounds=thresholds["min_rounds"])
top_first_bloods = build_player_leaderboard(player_view, "kills", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"], min_rounds=thresholds["min_rounds"])

summary_cols = st.columns(4)
summary_cards = [
    ("Best Rating",  top_rating.iloc[0]["player"]       if not top_rating.empty       else "No data", f"{top_rating.iloc[0]['rating']:.2f}"              if not top_rating.empty       else "—", "#ff4655"),
    ("Best KAST",    top_kast.iloc[0]["player"]         if not top_kast.empty         else "No data", f"{top_kast.iloc[0]['kast']:.1f}%"                  if not top_kast.empty         else "—", "#00d4ff"),
    ("Best Entry%",  top_entries.iloc[0]["player"]      if not top_entries.empty      else "No data", f"{top_entries.iloc[0]['entry_success_pct']:.1%}"   if not top_entries.empty      else "—", "#00ff94"),
    ("Most Kills",   top_first_bloods.iloc[0]["player"] if not top_first_bloods.empty else "No data", f"{int(top_first_bloods.iloc[0]['kills'])}"          if not top_first_bloods.empty else "—", "#ffb347"),
]
for col, (title, subtitle, value, accent) in zip(summary_cols, summary_cards):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)

tab_lb, tab_scope, tab_event, tab_day, tab_cards = st.tabs([
    "Leaderboards", "Scope Table", "Event Splits", "Event-Day Performers", "Stat Cards",
])

with tab_lb:
    section_label("Player Leaderboards")
    lb_col = st.selectbox(
        "Sort metric",
        options=list(PLAYER_METRICS.keys()),
        format_func=lambda k: PLAYER_METRICS[k]["label"],
        key="player_explorer_lb_metric",
    )
    render_metric_note(lb_col)
    lb = build_player_leaderboard(
        player_view, lb_col,
        min_maps=thresholds["min_maps"],
        min_matches=thresholds["min_matches"],
        min_rounds=thresholds["min_rounds"],
    )
    lb_cols = ["rank", "player", "team", "region", "maps", "matches", lb_col]
    st.dataframe(display_frame(select_columns(lb, lb_cols)), hide_index=True, use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(bar_chart(top_rating, label_col="player", value_col="rating", title="Top Rating", color="#ff4655"), use_container_width=True)
    with chart_col2:
        st.plotly_chart(bar_chart(top_kast, label_col="player", value_col="kast", title="Top KAST%", color="#00d4ff"), use_container_width=True)

with tab_scope:
    section_label("Player Scope Table")
    scope_metric = st.selectbox(
        "Metric",
        options=list(PLAYER_METRICS.keys()),
        format_func=lambda k: PLAYER_METRICS[k]["label"],
        key="player_explorer_scope_metric",
    )
    scope_lb = build_player_scope_leaderboard(
        player_view, scope_metric,
        min_maps=thresholds["min_maps"],
        min_matches=thresholds["min_matches"],
        min_rounds=thresholds["min_rounds"],
    )
    st.dataframe(display_frame(scope_lb), hide_index=True, use_container_width=True)

with tab_event:
    section_label("Event Splits")
    event_metric = st.selectbox(
        "Metric",
        options=list(EVENT_PLAYER_METRICS.keys()),
        format_func=lambda k: EVENT_PLAYER_METRICS[k]["label"],
        key="player_explorer_event_metric",
    )
    ev_lb = build_event_day_leaderboard(
        with_stage_bucket(player_view), event_metric,
        min_maps=thresholds["min_maps"],
        min_rounds=thresholds["min_rounds"],
    )
    st.dataframe(display_frame(ev_lb), hide_index=True, use_container_width=True)

with tab_day:
    section_label("Event-Day Performers")
    day_metric = st.selectbox(
        "Metric",
        options=list(EVENT_PLAYER_METRICS.keys()),
        format_func=lambda k: EVENT_PLAYER_METRICS[k]["label"],
        key="player_explorer_day_metric",
    )
    day_lb = build_event_day_leaderboard(
        with_stage_bucket(player_view), day_metric,
        min_maps=thresholds["min_maps"],
        min_rounds=thresholds["min_rounds"],
    )
    st.dataframe(display_frame(day_lb), hide_index=True, use_container_width=True)

with tab_cards:
    section_label("Stat Cards")
    card_col1, card_col2 = st.columns(2)
    with card_col1:
        render_stat_post_card("Top Rating", top_rating, label_col="player", metric_col="rating", metrics=PLAYER_METRICS, accent="#ff4655")
    with card_col2:
        render_stat_post_card("Top KAST%", top_kast, label_col="player", metric_col="kast", metrics=PLAYER_METRICS, accent="#00d4ff")
