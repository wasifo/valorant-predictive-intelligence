"""
Stats Center — raw performance intelligence across players, teams, agents, and maps.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.stats_ui import (
    load_stats_bundle,
    render_empty_state,
    render_family_cards,
    render_page_shell,
    render_stat_post_card,
    render_top_filters,
)
from app.styles import inject_css, intel_card, page_header, section_label, status_badge
from src.stats_center import (
    AGENT_METRICS,
    MAP_PLAYER_METRICS,
    MAP_TEAM_METRICS,
    PLAYER_METRICS,
    TEAM_METRICS,
    apply_stats_filters,
    available_filter_options,
    build_agent_leaderboard,
    build_best_players_by_agent,
    build_common_comps,
    build_map_bias_table,
    build_player_leaderboard,
    build_player_map_leaderboard,
    build_team_leaderboard,
    build_team_map_leaderboard,
    format_metric_value,
    load_stats_facts,
)
from src.stats_profiles import EVENT_PLAYER_METRICS, build_event_day_leaderboard


st.set_page_config(
    page_title="Stats Center · VAL INTEL",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


def _bar_chart(df: pd.DataFrame, *, label_col: str, value_col: str, title: str, color: str) -> go.Figure:
    chart_df = df.head(10).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=chart_df[value_col],
            y=chart_df[label_col],
            orientation="h",
            marker=dict(color=color, line=dict(color="rgba(255,255,255,0.08)", width=1)),
            text=chart_df[value_col].round(3),
            textposition="outside",
            hovertemplate=f"%{{y}}<br>{value_col}: %{{x}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=24, t=48, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f5"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zeroline=False),
        yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
        height=360,
    )
    return fig


def _display_frame(df: pd.DataFrame, *, metric_col: str | None = None) -> pd.DataFrame:
    table = df.copy()
    table = table.loc[:, ~table.columns.duplicated()].copy()
    for col in ("acs", "adr", "kills_per_map", "assists_per_map", "deaths_per_map", "avg_round_diff", "avg_rounds"):
        if col in table.columns:
            table[col] = table[col].map(lambda x: round(float(x), 1) if pd.notna(x) else x)
    for col in ("kd", "rating", "first_kills_per_map", "first_deaths_per_map", "attack_bias"):
        if col in table.columns:
            table[col] = table[col].map(lambda x: round(float(x), 2) if pd.notna(x) else x)

    pct_map = {
        "map_win_pct": True, "match_win_pct": True, "attack_round_win_pct": True,
        "defense_round_win_pct": True, "pistol_win_pct": True, "closing_pct": True,
        "comeback_pct": True, "pick_rate": True, "win_rate": True, "entry_success_pct": True,
        "attack_win_pct": True, "defense_win_pct": True, "overtime_rate": True,
    }
    for col in pct_map:
        if col in table.columns:
            table[col] = table[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    if "headshot_pct" in table.columns:
        table["headshot_pct"] = table["headshot_pct"].map(lambda x: f"{x:.1%}" if pd.notna(x) and x <= 1 else (f"{x:.1f}%" if pd.notna(x) else "—"))
    if "entry_success_pct" in table.columns:
        table["entry_success_pct"] = table["entry_success_pct"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    if "kast" in table.columns:
        table["kast"] = table["kast"].map(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
    return table


def _select_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.reindex(columns=list(dict.fromkeys(columns)))


def _top_item(df: pd.DataFrame, name_col: str, metric_col: str, metrics: dict, fallback: str = "No data") -> tuple[str, str]:
    if df.empty:
        return fallback, "—"
    row = df.iloc[0]
    return str(row.get(name_col, fallback)), format_metric_value(metric_col, metrics, row.get(metric_col))


# ── Load data + sidebar nav ───────────────────────────────────────────────────

facts          = load_stats_bundle()
player_facts   = facts.get("player_facts",  pd.DataFrame())
team_map_facts = facts.get("team_map_facts", pd.DataFrame())
comp_facts     = facts.get("comp_facts",     pd.DataFrame())

with st.sidebar:
    render_sidebar_navigation("stats_center")

render_page_shell("Stats Center", "Raw performance intelligence across players, teams, agents, and maps")

if player_facts.empty or team_map_facts.empty:
    render_empty_state("No stats data yet. Run the pipeline to ingest matches and build the stats tables.")
    st.stop()

# ── Top filter bar ────────────────────────────────────────────────────────────

filters       = render_top_filters(facts, key_prefix="stats_center")
player_view   = filters["player_view"]
team_map_view = filters["team_map_view"]
comp_view     = filters["comp_view"]
filtered      = filters["filtered"]
thresholds    = filters["thresholds"]
min_maps      = thresholds["min_maps"]
min_matches   = thresholds["min_matches"]
min_rounds    = thresholds["min_rounds"]
min_agent_picks = thresholds["min_agent_picks"]

# ── Cache button (small, right-aligned) ───────────────────────────────────────
_, cb_col = st.columns([6, 1])
with cb_col:
    if st.button("↺ Refresh Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if player_view.empty or team_map_view.empty:
    render_empty_state("No stats found for the current filter set — try broadening the date range or removing some filters.")
    st.stop()


# ── Build leaderboards ────────────────────────────────────────────────────────

player_hs     = build_player_leaderboard(player_view, "headshot_pct",     min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
player_acs    = build_player_leaderboard(player_view, "acs",              min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
player_kd     = build_player_leaderboard(player_view, "kd",               min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
player_rating = build_player_leaderboard(player_view, "rating",           min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
player_kast   = build_player_leaderboard(player_view, "kast",             min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
player_entry  = build_player_leaderboard(player_view, "entry_success_pct",min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
team_wins     = build_team_leaderboard(team_map_view, "match_win_pct",    min_maps=min_maps, min_matches=min_matches)
team_attack   = build_team_leaderboard(team_map_view, "attack_round_win_pct", min_maps=min_maps, min_matches=min_matches)
agent_wins    = build_agent_leaderboard(player_view, "win_rate",          min_picks=min_agent_picks)
event_day_rating = build_event_day_leaderboard(player_view, "rating",     min_maps=1, min_rounds=24)


# ── Highlights strip ──────────────────────────────────────────────────────────

hs_name,    hs_value    = _top_item(player_hs,    "player", "headshot_pct",     PLAYER_METRICS)
acs_name,   acs_value   = _top_item(player_acs,   "player", "acs",              PLAYER_METRICS)
kd_name,    kd_value    = _top_item(player_kd,    "player", "kd",               PLAYER_METRICS)
entry_name, entry_value = _top_item(player_entry, "player", "entry_success_pct",PLAYER_METRICS)
team_name,  team_value  = _top_item(team_wins,    "team",   "match_win_pct",    TEAM_METRICS)
agent_name, agent_value = _top_item(agent_wins,   "agent",  "win_rate",         AGENT_METRICS)

section_label("Highlights")
highlight_cols = st.columns(6)
cards = [
    ("Highest HS%",     hs_value,    hs_name,    "#00d4ff"),
    ("Best ACS",        acs_value,   acs_name,   "#ff4655"),
    ("Best K/D",        kd_value,    kd_name,    "#ffd700"),
    ("Best Entry %",    entry_value, entry_name, "#00ff94"),
    ("Best Team Win %", team_value,  team_name,  "#7e5bef"),
    ("Best Agent Win %",agent_value, agent_name, "#ffb347"),
]
for col, (title, value, subtitle, accent) in zip(highlight_cols, cards):
    with col:
        st.markdown(intel_card(title, value, subtitle, accent=accent), unsafe_allow_html=True)

st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)

section_label("Stat Families")
render_family_cards()

family_perf, family_entry, family_side, family_event, family_gaps = st.tabs(
    ["Performance", "Entry", "Side / Map", "Event / Day", "Coverage Gaps"]
)

with family_perf:
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Top Rated Players",  player_rating, label_col="player", metric_col="rating", metrics=PLAYER_METRICS, subtitle="Core player-performance family.", accent="#ff4655")
    with c2:
        render_stat_post_card("Best KAST%",         player_kast,   label_col="player", metric_col="kast",   metrics=PLAYER_METRICS, accent="#00d4ff")

with family_entry:
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Entry Success Leaders", player_entry, label_col="player", metric_col="entry_success_pct", metrics=PLAYER_METRICS, accent="#00ff94")
    with c2:
        render_stat_post_card("Top ACS Players",       player_acs,   label_col="player", metric_col="acs",               metrics=PLAYER_METRICS, accent="#ffb347")

with family_side:
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Best Attack-Side Teams", team_attack, label_col="team",  metric_col="attack_round_win_pct", metrics=TEAM_METRICS, accent="#7e5bef")
    with c2:
        render_stat_post_card("Best Agent Win Rates",   agent_wins,  label_col="agent", metric_col="win_rate",             metrics=AGENT_METRICS, accent="#00d4ff")

with family_event:
    c1, c2 = st.columns(2)
    with c1:
        render_stat_post_card("Event-Day Top Performers", event_day_rating, label_col="player", metric_col="rating", metrics=EVENT_PLAYER_METRICS, accent="#ff4655", footer="Daily event recaps are sourced from match-date splits in the current DB.")
    with c2:
        render_stat_post_card("Best Match Win% Teams",    team_wins,        label_col="team",   metric_col="match_win_pct", metrics=TEAM_METRICS, accent="#00ff94")

with family_gaps:
    st.markdown(
        '<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06); border-radius:4px; padding:1.1rem 1.2rem; color:#8888aa;">'
        '<div style="font-family:\'Rajdhani\',sans-serif; font-size:1rem; letter-spacing:0.08em; text-transform:uppercase; color:#e8e8f5; margin-bottom:0.35rem;">Not Source-Backed Yet</div>'
        '<div style="font-size:0.84rem; line-height:1.7;">Clutch%, 1vX splits, retake success, eco / anti-eco, post-plant, weapon-level kills, '
        'and attack-vs-defense player first-blood splits require richer round-event or OCR-grade image data.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

tab_players, tab_teams, tab_agents, tab_maps, tab_leaderboards = st.tabs(
    ["Players", "Teams", "Agents", "Maps", "Leaderboards"]
)

with tab_players:
    section_label("Player Leaderboards")
    player_metric = st.selectbox(
        "Player ranking metric",
        options=list(PLAYER_METRICS.keys()),
        format_func=lambda key: PLAYER_METRICS[key]["label"],
        key="stats_player_metric",
    )
    player_lb = build_player_leaderboard(player_view, player_metric, min_maps=min_maps, min_matches=min_matches, min_rounds=min_rounds)
    if player_lb.empty:
        st.info("No player rows meet the current sample thresholds.")
    else:
        st.plotly_chart(_bar_chart(player_lb, label_col="player", value_col=player_metric, title=f"Top Players · {PLAYER_METRICS[player_metric]['label']}", color="#ff4655"), use_container_width=True)
        st.dataframe(_display_frame(_select_columns(player_lb, ["rank", "player", "team", "region", "maps", "matches", "rounds", player_metric, "kills", "deaths", "assists", "first_kills", "first_deaths"]), metric_col=player_metric), use_container_width=True, hide_index=True)

with tab_teams:
    section_label("Team Leaderboards")
    team_metric = st.selectbox(
        "Team ranking metric",
        options=list(TEAM_METRICS.keys()),
        format_func=lambda key: TEAM_METRICS[key]["label"],
        key="stats_team_metric",
    )
    team_lb = build_team_leaderboard(team_map_view, team_metric, min_maps=min_maps, min_matches=min_matches)
    if team_lb.empty:
        st.info("No team rows meet the current sample thresholds.")
    else:
        st.plotly_chart(_bar_chart(team_lb, label_col="team", value_col=team_metric, title=f"Top Teams · {TEAM_METRICS[team_metric]['label']}", color="#00d4ff"), use_container_width=True)
        st.dataframe(_display_frame(_select_columns(team_lb, ["rank", "team", "region", "matches", "maps", "rounds", team_metric, "map_win_pct", "attack_round_win_pct", "defense_round_win_pct", "pistol_win_pct", "best_map", "worst_map"]), metric_col=team_metric), use_container_width=True, hide_index=True)

with tab_agents:
    section_label("Agent Leaderboards")
    agent_metric = st.selectbox(
        "Agent ranking metric",
        options=list(AGENT_METRICS.keys()),
        format_func=lambda key: AGENT_METRICS[key]["label"],
        key="stats_agent_metric",
    )
    agent_lb      = build_agent_leaderboard(player_view, agent_metric, min_picks=min_agent_picks)
    best_on_agent = build_best_players_by_agent(player_view, min_picks=max(3, min_maps))
    if agent_lb.empty:
        st.info("No agent rows meet the current pick threshold.")
    else:
        chart_col, detail_col = st.columns([1.6, 1.1])
        with chart_col:
            st.plotly_chart(_bar_chart(agent_lb, label_col="agent", value_col=agent_metric, title=f"Agent Board · {AGENT_METRICS[agent_metric]['label']}", color="#7e5bef"), use_container_width=True)
        with detail_col:
            st.dataframe(_display_frame(_select_columns(agent_lb, ["rank", "agent", "picks", agent_metric, "pick_rate", "win_rate", "acs", "adr", "kd", "kast", "best_player", "best_player_team"]), metric_col=agent_metric), use_container_width=True, hide_index=True)
        if not best_on_agent.empty:
            st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
            section_label("Best Player On Each Agent")
            st.dataframe(_display_frame(_select_columns(best_on_agent, ["agent", "player", "team", "picks", "acs", "adr", "kd"])), use_container_width=True, hide_index=True)

with tab_maps:
    section_label("Map Intelligence")
    map_bias = build_map_bias_table(team_map_view)
    chosen_map = st.selectbox("Map spotlight", ["All Maps"] + available_filter_options(filtered)["maps"], key="stats_map_spotlight")
    map_player_metric = st.selectbox("Player-on-map metric", options=list(MAP_PLAYER_METRICS.keys()), format_func=lambda key: MAP_PLAYER_METRICS[key]["label"], key="stats_map_player_metric")
    map_team_metric   = st.selectbox("Team-on-map metric",   options=list(MAP_TEAM_METRICS.keys()),   format_func=lambda key: MAP_TEAM_METRICS[key]["label"],   key="stats_map_team_metric")

    focused_player_view = player_view   if chosen_map == "All Maps" else player_view[player_view["map_name"] == chosen_map].copy()
    focused_team_view   = team_map_view if chosen_map == "All Maps" else team_map_view[team_map_view["map_name"] == chosen_map].copy()
    focused_comp_view   = comp_view     if chosen_map == "All Maps" else comp_view[comp_view["map_name"] == chosen_map].copy()

    team_map_lb   = build_team_map_leaderboard(focused_team_view, map_team_metric, min_maps=max(2, min_maps // 2))
    player_map_lb = build_player_map_leaderboard(focused_player_view, map_player_metric, min_maps=max(2, min_maps // 2), min_rounds=max(48, min_rounds // 2))
    comp_lb       = build_common_comps(focused_comp_view, min_uses=max(2, min_maps // 2))

    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(_display_frame(_select_columns(map_bias, ["map_name", "maps", "attack_win_pct", "defense_win_pct", "avg_rounds", "overtime_rate"])), use_container_width=True, hide_index=True)
    with c2:
        if not team_map_lb.empty:
            chart_df = team_map_lb.copy()
            chart_df["label"] = chart_df["team"] + " · " + chart_df["map_name"]
            st.plotly_chart(_bar_chart(chart_df, label_col="label", value_col=map_team_metric, title=f"Map Specialists · {MAP_TEAM_METRICS[map_team_metric]['label']}", color="#00ff94"), use_container_width=True)

    if not player_map_lb.empty:
        section_label("Player Specialists By Map")
        st.dataframe(_display_frame(_select_columns(player_map_lb, ["rank", "map_name", "player", "team", "maps", "rounds", map_player_metric]), metric_col=map_player_metric), use_container_width=True, hide_index=True)
    if not comp_lb.empty:
        section_label("Common Team Comps")
        st.dataframe(_display_frame(_select_columns(comp_lb, ["map_name", "comp", "uses", "win_rate", "event_region"])), use_container_width=True, hide_index=True)

with tab_leaderboards:
    section_label("Cross-Market Snapshot")
    lead_cols = st.columns(3)
    snapshot_frames = [
        ("Players", _select_columns(player_acs.head(8), ["rank", "player", "team", "acs"]),            "acs"),
        ("Teams",   _select_columns(team_wins.head(8),  ["rank", "team", "match_win_pct", "best_map"]), "match_win_pct"),
        ("Agents",  _select_columns(agent_wins.head(8), ["rank", "agent", "win_rate", "pick_rate"]),   "win_rate"),
    ]
    for col, (title, frame, metric_col) in zip(lead_cols, snapshot_frames):
        with col:
            st.markdown(f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.9rem; letter-spacing:0.08em; text-transform:uppercase; color:#8888aa; margin-bottom:0.35rem;">{title}</div>', unsafe_allow_html=True)
            st.dataframe(_display_frame(frame, metric_col=metric_col), use_container_width=True, hide_index=True)

    st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06); border-radius:4px; padding:1rem 1.1rem; color:#8888aa;">'
        '<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.9rem; letter-spacing:0.08em; text-transform:uppercase; color:#e8e8f5; margin-bottom:0.35rem;">Source Coverage Notes</div>'
        '<div style="font-size:0.84rem; line-height:1.65;">Supported today: player ACS / ADR / K/D / KAST / HS% / entries, team-side round splits, pistol rounds, overtime, map specialists, and common team comps.<br>'
        'Not source-backed yet: clutch rate, 1vX clutch splits, eco / anti-eco, post-plant success, and multikill rates.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
