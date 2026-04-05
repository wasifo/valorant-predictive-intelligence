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
    render_empty_state,
    render_metric_note,
    render_page_shell,
    render_stat_post_card,
    render_top_filters,
    select_columns,
)
from app.styles import intel_card, section_label
from src.stats_center import TEAM_METRICS, build_team_leaderboard
from src.stats_profiles import TEAM_RELIANCE_METRICS, build_team_event_comparison, build_team_reliance_rows, build_team_reliance_summary, build_team_side_split_table, list_team_options


st.set_page_config(
    page_title="Team Explorer · VAL INTEL",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()

with st.sidebar:
    render_sidebar_navigation("team_explorer")

render_page_shell("Team Explorer", "Team performance, player reliance, side splits, and event comparisons.")

filters = render_top_filters(
    facts, key_prefix="team_analytics",
    include_player_filter=False, include_agent_filter=False,
)
player_view   = filters["player_view"]
team_map_view = filters["team_map_view"]
thresholds    = filters["thresholds"]

if player_view.empty or team_map_view.empty:
    render_empty_state("No team analytics are available for the current filter set.")
    st.stop()

team_options = list_team_options(team_map_view)
if not team_options.empty:
    selector_col, link_col = st.columns([1.8, 0.9])
    selected_team_id = selector_col.selectbox(
        "Open team profile",
        options=team_options["team_id"].tolist(),
        format_func=lambda team_id: team_options.loc[team_options["team_id"] == team_id, "label"].iloc[0],
        key="team_explorer_profile_id",
    )
    with link_col:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        safe_page_link(
            "app/pages/10_Team_Profile.py",
            label="Open Profile",
            icon="🛡️",
            use_container_width=True,
            query_params={"team_id": selected_team_id},
        )

team_metric    = "match_win_pct"
team_lb        = build_team_leaderboard(team_map_view, team_metric, min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"])
reliance_summary = build_team_reliance_summary(player_view, min_maps=thresholds["min_maps"])

summary_cols = st.columns(4)
cards = [
    ("Best Match Win%",  team_lb.iloc[0]["team"]       if not team_lb.empty        else "No data", f"{team_lb.iloc[0]['match_win_pct']:.1%}"         if not team_lb.empty        else "—", "#ff4655"),
    ("Best Map Win%",    team_lb.iloc[0]["team"]       if not team_lb.empty        else "No data", f"{team_lb.iloc[0]['map_win_pct']:.1%}"           if not team_lb.empty        else "—", "#00d4ff"),
    ("Highest Reliance", reliance_summary.iloc[0]["team"] if not reliance_summary.empty else "No data", f"{reliance_summary.iloc[0]['top_player_kill_share']:.1%}" if not reliance_summary.empty else "—", "#ffd700"),
    ("Best Pistol%",     team_lb.iloc[0]["team"]       if not team_lb.empty        else "No data", f"{team_lb.iloc[0]['pistol_win_pct']:.1%}"         if not team_lb.empty        else "—", "#00ff94"),
]
for col, (title, subtitle, value, accent) in zip(summary_cols, cards):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)

tab_metrics, tab_reliance, tab_events, tab_cards = st.tabs(["Team Metrics", "Reliance", "Event Compare", "Stat Cards"])

with tab_metrics:
    section_label("Team Leaderboards")
    selected_metric = st.selectbox(
        "Team metric",
        options=list(TEAM_METRICS.keys()),
        format_func=lambda key: TEAM_METRICS[key]["label"],
        key="team_analytics_metric",
    )
    render_metric_note(selected_metric)
    metric_lb = build_team_leaderboard(team_map_view, selected_metric, min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"])
    if metric_lb.empty:
        st.info("No teams meet the current thresholds.")
    else:
        st.plotly_chart(
            bar_chart(metric_lb, label_col="team", value_col=selected_metric, title=f"Top Teams · {TEAM_METRICS[selected_metric]['label']}", color="#00d4ff"),
            use_container_width=True,
        )
        st.dataframe(
            display_frame(select_columns(metric_lb, ["rank", "team", "region", "matches", "maps", "rounds", selected_metric, "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct", "best_map", "worst_map"])),
            use_container_width=True, hide_index=True,
        )
        section_label("Stage Buckets")
        st.dataframe(display_frame(build_team_side_split_table(team_map_view)), use_container_width=True, hide_index=True)

with tab_reliance:
    section_label("Player Reliance")
    render_metric_note("top_player_kill_share")
    if reliance_summary.empty:
        st.info("No reliance summary is available for the current scope.")
    else:
        c1, c2 = st.columns([1.1, 1.1])
        with c1:
            st.dataframe(
                display_frame(select_columns(reliance_summary, ["team", "primary_player", "top_player_kill_share", "top_player_entry_share", "top_two_kill_share", "top_player_rating", "maps"])),
                use_container_width=True, hide_index=True,
            )
        with c2:
            st.plotly_chart(
                bar_chart(reliance_summary, label_col="team", value_col="top_player_kill_share", title="Most Reliant Teams · Top Player Kill Share", color="#ffd700"),
                use_container_width=True,
            )

    team_options2 = list_team_options(team_map_view)
    if not team_options2.empty:
        drill_team_id = st.selectbox(
            "Team contribution drilldown",
            options=team_options2["team_id"].tolist(),
            index=0,
            format_func=lambda tid: team_options2.loc[team_options2["team_id"] == tid, "label"].iloc[0],
            key="team_analytics_team_detail",
        )
        if drill_team_id:
            team_rows = build_team_reliance_rows(player_view)
            detail_rows = team_rows[team_rows["team_id"] == drill_team_id].copy()
            if not detail_rows.empty:
                st.dataframe(
                    display_frame(select_columns(detail_rows, ["player", "maps", "matches", "kills", "first_kills", "kill_share", "entry_share", "rating", "acs"])),
                    use_container_width=True, hide_index=True,
                )

with tab_events:
    section_label("Event Comparison")
    event_metric = st.selectbox(
        "Event comparison metric",
        options=["map_win_pct", "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct"],
        format_func=lambda key: TEAM_METRICS[key]["label"],
        key="team_analytics_event_metric",
    )
    event_rows = build_team_event_comparison(team_map_view, event_metric, scope_col="event_name", min_maps=1)
    if event_rows.empty:
        st.info("No event comparison rows are available.")
    else:
        st.dataframe(
            display_frame(select_columns(event_rows, ["rank", "event_name", "team", "maps", "matches", event_metric, "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct"])),
            use_container_width=True, hide_index=True,
        )

with tab_cards:
    section_label("Willminder-Style Cards")
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Top Team Match Win%", team_lb, label_col="team", metric_col="match_win_pct", metrics=TEAM_METRICS, accent="#ff4655")
        render_stat_post_card("Best Attack Sides", build_team_leaderboard(team_map_view, "attack_round_win_pct", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"]), label_col="team", metric_col="attack_round_win_pct", metrics=TEAM_METRICS, accent="#00d4ff")
    with c2:
        render_stat_post_card("Best Pistol Teams", build_team_leaderboard(team_map_view, "pistol_win_pct", min_maps=thresholds["min_maps"], min_matches=thresholds["min_matches"]), label_col="team", metric_col="pistol_win_pct", metrics=TEAM_METRICS, accent="#00ff94")
        render_stat_post_card("Most Reliant Teams", reliance_summary, label_col="team", metric_col="top_player_kill_share", metrics=TEAM_RELIANCE_METRICS, accent="#ffd700", footer="Top-player kill share is live. Clutch conversion remains unsupported until deeper round-event data exists.")
