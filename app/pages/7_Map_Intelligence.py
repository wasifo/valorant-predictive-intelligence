from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.stats_ui import (
    bar_chart,
    display_frame,
    load_stats_bundle,
    render_empty_state,
    render_page_shell,
    render_stat_post_card,
    render_top_filters,
    select_columns,
)
from app.styles import intel_card, section_label
from src.stats_center import MAP_PLAYER_METRICS, MAP_TEAM_METRICS, PLAYER_METRICS, TEAM_METRICS, build_common_comps, build_map_bias_table, build_player_map_leaderboard, build_team_map_leaderboard


st.set_page_config(
    page_title="Map Intelligence · VAL INTEL",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

facts = load_stats_bundle()

with st.sidebar:
    render_sidebar_navigation("map_intelligence")

render_page_shell("Map Intelligence", "Map win rates, player specialists, team specialists, and attack-vs-defense tendencies.")

filters       = render_top_filters(facts, key_prefix="map_intel", include_player_filter=False, include_team_filter=False, include_agent_filter=False)
player_view   = filters["player_view"]
team_map_view = filters["team_map_view"]
comp_view     = filters["comp_view"]
thresholds    = filters["thresholds"]

if player_view.empty or team_map_view.empty:
    render_empty_state("No map intelligence rows are available for the current filter set.")
    st.stop()

map_bias      = build_map_bias_table(team_map_view)
team_map_lb   = build_team_map_leaderboard(team_map_view, "map_win_pct",       min_maps=max(2, thresholds["min_maps"] // 2))
player_map_lb = build_player_map_leaderboard(player_view, "acs",               min_maps=max(2, thresholds["min_maps"] // 2), min_rounds=max(48, thresholds["min_rounds"] // 2))
comp_lb       = build_common_comps(comp_view, min_uses=max(2, thresholds["min_maps"] // 2))

cards = st.columns(4)
summary = [
    ("Most Attack-Sided", map_bias.iloc[0]["map_name"]  if not map_bias.empty      else "No data", f"{map_bias.iloc[0]['attack_win_pct']:.1%}"   if not map_bias.empty      else "—", "#ff4655"),
    ("Best Team Map Win%", team_map_lb.iloc[0]["team"]  if not team_map_lb.empty   else "No data", f"{team_map_lb.iloc[0]['map_win_pct']:.1%}"   if not team_map_lb.empty   else "—", "#00d4ff"),
    ("Best Player ACS",   player_map_lb.iloc[0]["player"] if not player_map_lb.empty else "No data", f"{player_map_lb.iloc[0]['acs']:.1f}"       if not player_map_lb.empty else "—", "#00ff94"),
    ("Common Comp Uses",  comp_lb.iloc[0]["comp"]       if not comp_lb.empty       else "No data", f"{int(comp_lb.iloc[0]['uses'])}"              if not comp_lb.empty       else "—", "#ffb347"),
]
for col, (title, subtitle, value, accent) in zip(cards, summary):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)

tab_bias, tab_specialists, tab_comps, tab_cards = st.tabs(["Map Bias", "Specialists", "Comps", "Stat Cards"])

with tab_bias:
    section_label("Attack vs Defense Tendencies")
    st.dataframe(
        display_frame(select_columns(map_bias, ["map_name", "maps", "attack_win_pct", "defense_win_pct", "avg_rounds", "overtime_rate"])),
        use_container_width=True, hide_index=True,
    )

with tab_specialists:
    section_label("Best Teams Per Map")
    team_metric = st.selectbox(
        "Team-on-map metric",
        options=list(MAP_TEAM_METRICS.keys()),
        format_func=lambda key: MAP_TEAM_METRICS[key]["label"],
        key="map_intel_team_metric",
    )
    map_team_metric_lb = build_team_map_leaderboard(team_map_view, team_metric, min_maps=max(2, thresholds["min_maps"] // 2))
    if not map_team_metric_lb.empty:
        chart_df = map_team_metric_lb.copy()
        chart_df["label"] = chart_df["team"] + " · " + chart_df["map_name"]
        st.plotly_chart(
            bar_chart(chart_df, label_col="label", value_col=team_metric, title=f"Top Team-Map Rows · {MAP_TEAM_METRICS[team_metric]['label']}", color="#00d4ff"),
            use_container_width=True,
        )
        st.dataframe(
            display_frame(select_columns(map_team_metric_lb, ["rank", "map_name", "team", "region", "maps", "matches", team_metric, "avg_round_diff"])),
            use_container_width=True, hide_index=True,
        )

    section_label("Best Players Per Map")
    player_metric = st.selectbox(
        "Player-on-map metric",
        options=list(MAP_PLAYER_METRICS.keys()),
        format_func=lambda key: MAP_PLAYER_METRICS[key]["label"],
        key="map_intel_player_metric",
    )
    map_player_metric_lb = build_player_map_leaderboard(player_view, player_metric, min_maps=max(2, thresholds["min_maps"] // 2), min_rounds=max(48, thresholds["min_rounds"] // 2))
    if not map_player_metric_lb.empty:
        st.dataframe(
            display_frame(select_columns(map_player_metric_lb, ["rank", "map_name", "player", "team", "maps", "rounds", player_metric, "acs", "rating", "entry_success_pct"])),
            use_container_width=True, hide_index=True,
        )

with tab_comps:
    section_label("Common Team Compositions")
    if comp_lb.empty:
        st.info("No comp rows are available with the current filters.")
    else:
        st.dataframe(
            display_frame(select_columns(comp_lb, ["map_name", "comp", "uses", "win_rate", "event_region"])),
            use_container_width=True, hide_index=True,
        )

with tab_cards:
    section_label("Willminder-Style Cards")
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Best Teams by Map Win%", team_map_lb, label_col="team", metric_col="map_win_pct", metrics=MAP_TEAM_METRICS, accent="#00d4ff")
        render_stat_post_card("Top Player ACS by Map", player_map_lb, label_col="player", metric_col="acs", metrics=MAP_PLAYER_METRICS, accent="#ff4655")
    with c2:
        render_stat_post_card("Entry Specialists by Map", build_player_map_leaderboard(player_view, "entry_success_pct", min_maps=max(2, thresholds["min_maps"] // 2), min_rounds=max(48, thresholds["min_rounds"] // 2)), label_col="player", metric_col="entry_success_pct", metrics=MAP_PLAYER_METRICS, accent="#00ff94")
        render_stat_post_card("Map Bias Snapshot", map_bias.rename(columns={"map_name": "scope"}), label_col="scope", metric_col="attack_win_pct", metrics={"attack_win_pct": TEAM_METRICS["attack_round_win_pct"]}, accent="#ffb347")
