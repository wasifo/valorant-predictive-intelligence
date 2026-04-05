"""
Stats Center data access and leaderboard helpers.

This module builds a durable analytics layer on top of the match database.
It is intentionally separate from Streamlit so the same queries can back
CLI checks, tests, and future API endpoints.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.database import db_conn, initialize_db


PLAYER_METRICS: dict[str, dict[str, Any]] = {
    "headshot_pct": {"label": "Headshot %", "ascending": False, "format": "raw_pct1"},
    "acs": {"label": "ACS", "ascending": False, "format": "float1"},
    "adr": {"label": "ADR", "ascending": False, "format": "float1"},
    "kd": {"label": "K/D", "ascending": False, "format": "float2"},
    "kast": {"label": "KAST", "ascending": False, "format": "raw_pct1"},
    "entry_success_pct": {"label": "Entry Success %", "ascending": False, "format": "pct1"},
    "rating": {"label": "Rating", "ascending": False, "format": "float2"},
    "kills_per_map": {"label": "Kills / Map", "ascending": False, "format": "float1"},
    "assists_per_map": {"label": "Assists / Map", "ascending": False, "format": "float1"},
    "deaths_per_map": {"label": "Deaths / Map", "ascending": True, "format": "float1"},
    "first_kills_per_map": {"label": "First Kills / Map", "ascending": False, "format": "float2"},
    "first_deaths_per_map": {"label": "First Deaths / Map", "ascending": True, "format": "float2"},
    "kills": {"label": "Total Kills", "ascending": False, "format": "int"},
    "assists": {"label": "Total Assists", "ascending": False, "format": "int"},
}

TEAM_METRICS: dict[str, dict[str, Any]] = {
    "match_win_pct": {"label": "Match Win %", "ascending": False, "format": "pct1"},
    "map_win_pct": {"label": "Map Win %", "ascending": False, "format": "pct1"},
    "attack_round_win_pct": {"label": "Attack Win %", "ascending": False, "format": "pct1"},
    "defense_round_win_pct": {"label": "Defense Win %", "ascending": False, "format": "pct1"},
    "pistol_win_pct": {"label": "Pistol Win %", "ascending": False, "format": "pct1"},
    "closing_pct": {"label": "Closeout %", "ascending": False, "format": "pct1"},
    "comeback_pct": {"label": "Comeback %", "ascending": False, "format": "pct1"},
    "avg_round_diff": {"label": "Avg Round Diff", "ascending": False, "format": "float2"},
    "overtime_win_pct": {"label": "OT Win %", "ascending": False, "format": "pct1"},
}

AGENT_METRICS: dict[str, dict[str, Any]] = {
    "pick_rate": {"label": "Pick Rate", "ascending": False, "format": "pct1"},
    "win_rate": {"label": "Win Rate", "ascending": False, "format": "pct1"},
    "acs": {"label": "ACS", "ascending": False, "format": "float1"},
    "adr": {"label": "ADR", "ascending": False, "format": "float1"},
    "kd": {"label": "K/D", "ascending": False, "format": "float2"},
    "kast": {"label": "KAST", "ascending": False, "format": "raw_pct1"},
    "headshot_pct": {"label": "Headshot %", "ascending": False, "format": "raw_pct1"},
}

MAP_PLAYER_METRICS: dict[str, dict[str, Any]] = {
    "acs": {"label": "ACS", "ascending": False, "format": "float1"},
    "adr": {"label": "ADR", "ascending": False, "format": "float1"},
    "kd": {"label": "K/D", "ascending": False, "format": "float2"},
    "headshot_pct": {"label": "Headshot %", "ascending": False, "format": "raw_pct1"},
    "entry_success_pct": {"label": "Entry Success %", "ascending": False, "format": "pct1"},
}

MAP_TEAM_METRICS: dict[str, dict[str, Any]] = {
    "map_win_pct": {"label": "Map Win %", "ascending": False, "format": "pct1"},
    "avg_round_diff": {"label": "Avg Round Diff", "ascending": False, "format": "float2"},
}


def load_stats_facts() -> dict[str, pd.DataFrame]:
    initialize_db()

    with db_conn() as conn:
        player_df = pd.read_sql_query(
            """
            SELECT
                m.match_id,
                m.date,
                COALESCE(NULLIF(m.event_name, ''), m.event, 'Unknown') AS event_name,
                COALESCE(NULLIF(m.stage_name, ''), m.stage, 'Unknown') AS stage_name,
                COALESCE(NULLIF(m.event_region, ''), 'Unknown') AS event_region,
                COALESCE(NULLIF(m.event_tier, ''), 'Unknown') AS event_tier,
                mp.map_id,
                mp.map_number,
                COALESCE(NULLIF(mp.map_name, ''), 'Unknown') AS map_name,
                mp.team_a_rounds,
                mp.team_b_rounds,
                mp.winner_id AS map_winner_id,
                pms.player_id,
                COALESCE(NULLIF(p.player_handle, ''), pms.player_id) AS player_name,
                COALESCE(NULLIF(p.country, ''), '') AS player_country,
                pms.team_id,
                COALESCE(NULLIF(t.team_name, ''), pms.team_id) AS team_name,
                COALESCE(NULLIF(pms.agent, ''), 'Unknown') AS agent,
                pms.rating,
                pms.acs,
                pms.kills,
                pms.deaths,
                pms.assists,
                pms.plus_minus,
                pms.kd_ratio,
                pms.adr,
                pms.kast,
                pms.headshot_pct,
                pms.first_kills,
                pms.first_deaths
            FROM player_map_stats pms
            JOIN maps mp ON pms.map_id = mp.map_id
            JOIN matches m ON mp.match_id = m.match_id
            LEFT JOIN players p ON pms.player_id = p.player_id
            LEFT JOIN teams t ON pms.team_id = t.team_id
            WHERE m.winner_id IS NOT NULL
            ORDER BY m.date ASC, mp.map_number ASC, pms.stat_id ASC
            """,
            conn,
        )

        map_df = pd.read_sql_query(
            """
            SELECT
                m.match_id,
                m.date,
                COALESCE(NULLIF(m.event_name, ''), m.event, 'Unknown') AS event_name,
                COALESCE(NULLIF(m.stage_name, ''), m.stage, 'Unknown') AS stage_name,
                COALESCE(NULLIF(m.event_region, ''), 'Unknown') AS event_region,
                COALESCE(NULLIF(m.event_tier, ''), 'Unknown') AS event_tier,
                m.winner_id AS match_winner_id,
                m.team_a_id,
                COALESCE(NULLIF(ta.team_name, ''), m.team_a_id) AS team_a_name,
                m.team_b_id,
                COALESCE(NULLIF(tb.team_name, ''), m.team_b_id) AS team_b_name,
                mp.map_id,
                mp.map_number,
                COALESCE(NULLIF(mp.map_name, ''), 'Unknown') AS map_name,
                mp.team_a_rounds,
                mp.team_b_rounds,
                mp.winner_id AS map_winner_id
            FROM maps mp
            JOIN matches m ON mp.match_id = m.match_id
            LEFT JOIN teams ta ON m.team_a_id = ta.team_id
            LEFT JOIN teams tb ON m.team_b_id = tb.team_id
            WHERE m.winner_id IS NOT NULL
            ORDER BY m.date ASC, mp.map_number ASC
            """,
            conn,
        )

        round_df = pd.read_sql_query(
            """
            SELECT
                mr.map_id,
                mr.round_number,
                mr.winning_team_id,
                COALESCE(mr.winning_side, '') AS winning_side,
                COALESCE(mr.win_type, '') AS win_type,
                mr.score_a_after,
                mr.score_b_after
            FROM map_rounds mr
            ORDER BY mr.map_id ASC, mr.round_number ASC
            """,
            conn,
        )

    player_df = _prepare_player_facts(player_df)
    team_map_df = _prepare_team_map_facts(map_df, round_df)
    comp_df = _prepare_comp_facts(player_df)
    return {
        "player_facts": player_df,
        "team_map_facts": team_map_df,
        "comp_facts": comp_df,
    }


def available_filter_options(facts: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    player_df = facts.get("player_facts", pd.DataFrame())
    team_map_df = facts.get("team_map_facts", pd.DataFrame())

    base = player_df if not player_df.empty else team_map_df
    if base.empty:
        return {
            "events": [],
            "regions": [],
            "tiers": [],
            "maps": [],
            "agents": [],
            "teams": [],
            "players": [],
            "stages": [],
        }

    return {
        "events": _sorted_nonempty(base.get("event_name")),
        "regions": _sorted_nonempty(base.get("event_region")),
        "tiers": _sorted_nonempty(base.get("event_tier")),
        "maps": _sorted_nonempty(base.get("map_name")),
        "agents": _sorted_nonempty(player_df.get("agent")),
        "teams": _sorted_nonempty(base.get("team_name")),
        "players": _sorted_nonempty(player_df.get("player_name")),
        "stages": _sorted_nonempty(base.get("stage_name")),
    }


def apply_stats_filters(
    facts: dict[str, pd.DataFrame],
    *,
    start_date=None,
    end_date=None,
    events: list[str] | None = None,
    regions: list[str] | None = None,
    tiers: list[str] | None = None,
    maps: list[str] | None = None,
    agents: list[str] | None = None,
    teams: list[str] | None = None,
    players: list[str] | None = None,
    stages: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    events = set(events or [])
    regions = set(regions or [])
    tiers = set(tiers or [])
    maps = set(maps or [])
    agents = set(agents or [])
    teams = set(teams or [])
    players = set(players or [])
    stages = set(stages or [])

    player_df = facts.get("player_facts", pd.DataFrame()).copy()
    team_map_df = facts.get("team_map_facts", pd.DataFrame()).copy()
    comp_df = facts.get("comp_facts", pd.DataFrame()).copy()

    player_df = _filter_frame(
        player_df,
        start_date=start_date,
        end_date=end_date,
        events=events,
        regions=regions,
        tiers=tiers,
        maps=maps,
        teams=teams,
        stages=stages,
    )
    if agents and "agent" in player_df.columns:
        player_df = player_df[player_df["agent"].isin(agents)].copy()
    if players and "player_name" in player_df.columns:
        player_df = player_df[player_df["player_name"].isin(players)].copy()

    team_map_df = _filter_frame(
        team_map_df,
        start_date=start_date,
        end_date=end_date,
        events=events,
        regions=regions,
        tiers=tiers,
        maps=maps,
        teams=teams,
        stages=stages,
    )

    comp_df = _filter_frame(
        comp_df,
        start_date=start_date,
        end_date=end_date,
        events=events,
        regions=regions,
        tiers=tiers,
        maps=maps,
        teams=teams,
        stages=stages,
    )

    if agents and "comp" in comp_df.columns:
        agent_mask = comp_df["comp"].apply(
            lambda comp: all(agent in str(comp).split(" / ") for agent in agents)
        )
        comp_df = comp_df[agent_mask].copy()

    return {
        "player_facts": player_df,
        "team_map_facts": team_map_df,
        "comp_facts": comp_df,
    }


def build_player_leaderboard(
    player_df: pd.DataFrame,
    metric_key: str,
    *,
    min_maps: int = 5,
    min_matches: int = 2,
    min_rounds: int = 120,
) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    agg = _aggregate_player_rows(player_df)
    agg = agg[
        (agg["maps"] >= min_maps)
        & (agg["matches"] >= min_matches)
        & (agg["rounds"] >= min_rounds)
    ].copy()
    return _rank_frame(agg, metric_key, PLAYER_METRICS)


def build_team_leaderboard(
    team_map_df: pd.DataFrame,
    metric_key: str,
    *,
    min_maps: int = 5,
    min_matches: int = 3,
) -> pd.DataFrame:
    if team_map_df.empty:
        return pd.DataFrame()

    agg = _aggregate_team_rows(team_map_df)
    agg = agg[(agg["maps"] >= min_maps) & (agg["matches"] >= min_matches)].copy()
    return _rank_frame(agg, metric_key, TEAM_METRICS)


def build_agent_leaderboard(
    player_df: pd.DataFrame,
    metric_key: str,
    *,
    min_picks: int = 20,
) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    agg = _aggregate_agent_rows(player_df)
    agg = agg[agg["picks"] >= min_picks].copy()
    return _rank_frame(agg, metric_key, AGENT_METRICS)


def build_team_map_leaderboard(
    team_map_df: pd.DataFrame,
    metric_key: str,
    *,
    min_maps: int = 3,
) -> pd.DataFrame:
    if team_map_df.empty:
        return pd.DataFrame()

    grouped = (
        team_map_df
        .sort_values(["date", "team_name"])
        .groupby(["map_name", "team_id"], dropna=False)
        .agg(
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            round_diff_total=("round_diff", "sum"),
            wins=("map_win", "sum"),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(grouped, ["maps", "matches", "round_diff_total", "wins"])
    grouped["map_win_pct"] = _safe_ratio(grouped["wins"], grouped["maps"])
    grouped["avg_round_diff"] = _safe_ratio(grouped["round_diff_total"], grouped["maps"])
    grouped = grouped[grouped["maps"] >= min_maps].copy()
    return _rank_frame(grouped, metric_key, MAP_TEAM_METRICS)


def build_player_map_leaderboard(
    player_df: pd.DataFrame,
    metric_key: str,
    *,
    min_maps: int = 3,
    min_rounds: int = 72,
) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    df = player_df.copy()
    df["hs_weighted"] = df["headshot_pct"].fillna(0) * df["kills"].fillna(0).clip(lower=0)
    grouped = (
        df.sort_values(["date", "player_name"])
        .groupby(["map_name", "player_id"], dropna=False)
        .agg(
            player=("player_name", "last"),
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            rounds=("rounds_played", "sum"),
            kills=("kills", "sum"),
            deaths=("deaths", "sum"),
            first_kills=("first_kills", "sum"),
            first_deaths=("first_deaths", "sum"),
            acs=("acs", "mean"),
            adr=("adr", "mean"),
            hs_weighted=("hs_weighted", "sum"),
            hs_weight=("kills", _positive_sum),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(
        grouped,
        ["maps", "matches", "rounds", "kills", "deaths", "first_kills", "first_deaths", "acs", "adr", "hs_weighted", "hs_weight"],
    )
    grouped["kd"] = _safe_ratio(grouped["kills"], grouped["deaths"])
    grouped["headshot_pct"] = _weighted_ratio(grouped["hs_weighted"], grouped["hs_weight"])
    grouped["entry_success_pct"] = _safe_ratio(grouped["first_kills"], grouped["first_kills"] + grouped["first_deaths"])
    grouped = grouped[(grouped["maps"] >= min_maps) & (grouped["rounds"] >= min_rounds)].copy()
    return _rank_frame(grouped, metric_key, MAP_PLAYER_METRICS)


def build_map_bias_table(team_map_df: pd.DataFrame) -> pd.DataFrame:
    if team_map_df.empty:
        return pd.DataFrame()

    grouped = (
        team_map_df
        .groupby("map_name", dropna=False)
        .agg(
            maps=("map_id", "nunique"),
            avg_rounds=("rounds_played", "mean"),
            attack_rounds_won=("attack_rounds_won", "sum"),
            attack_rounds_played=("attack_rounds_played", "sum"),
            defense_rounds_won=("defense_rounds_won", "sum"),
            defense_rounds_played=("defense_rounds_played", "sum"),
            overtime_rate=("is_overtime", "mean"),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(
        grouped,
        [
            "maps",
            "avg_rounds",
            "attack_rounds_won",
            "attack_rounds_played",
            "defense_rounds_won",
            "defense_rounds_played",
            "overtime_rate",
        ],
    )
    grouped["attack_win_pct"] = _safe_ratio(grouped["attack_rounds_won"], grouped["attack_rounds_played"])
    grouped["defense_win_pct"] = _safe_ratio(grouped["defense_rounds_won"], grouped["defense_rounds_played"])
    grouped["attack_bias"] = grouped["attack_win_pct"] - 0.5
    grouped = grouped.sort_values(["maps", "attack_bias"], ascending=[False, False]).reset_index(drop=True)
    return grouped


def build_common_comps(
    comp_df: pd.DataFrame,
    *,
    min_uses: int = 3,
) -> pd.DataFrame:
    if comp_df.empty:
        return pd.DataFrame()

    grouped = (
        comp_df
        .groupby(["map_name", "comp"], dropna=False)
        .agg(
            uses=("map_id", "count"),
            wins=("map_win", "sum"),
            event_region=("event_region", _mode_nonempty),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(grouped, ["uses", "wins"])
    grouped["win_rate"] = _safe_ratio(grouped["wins"], grouped["uses"])
    grouped = grouped[grouped["uses"] >= min_uses].copy()
    grouped = grouped.sort_values(["uses", "win_rate"], ascending=[False, False]).reset_index(drop=True)
    return grouped


def build_best_players_by_agent(
    player_df: pd.DataFrame,
    *,
    min_picks: int = 5,
) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    df = player_df.copy()
    grouped = (
        df.sort_values(["date", "player_name"])
        .groupby(["agent", "player_id"], dropna=False)
        .agg(
            player=("player_name", "last"),
            team=("team_name", "last"),
            picks=("map_id", "count"),
            acs=("acs", "mean"),
            adr=("adr", "mean"),
            kills=("kills", "sum"),
            deaths=("deaths", "sum"),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(grouped, ["picks", "acs", "adr", "kills", "deaths"])
    grouped["kd"] = _safe_ratio(grouped["kills"], grouped["deaths"])
    grouped = grouped[grouped["picks"] >= min_picks].copy()
    grouped = grouped.sort_values(["agent", "acs", "kd"], ascending=[True, False, False])
    grouped["rank_on_agent"] = grouped.groupby("agent").cumcount() + 1
    return grouped[grouped["rank_on_agent"] == 1].reset_index(drop=True)


def format_metric_value(metric_key: str, metric_groups: dict[str, dict[str, Any]], value) -> str:
    if value is None or pd.isna(value):
        return "—"
    fmt = metric_groups.get(metric_key, {}).get("format", "float1")
    if fmt == "pct1":
        return f"{float(value):.1%}"
    if fmt == "raw_pct1":
        return f"{float(value):.1f}%"
    if fmt == "float2":
        return f"{float(value):.2f}"
    if fmt == "float1":
        return f"{float(value):.1f}"
    if fmt == "int":
        return f"{int(round(float(value))):,}"
    return str(value)


def _prepare_player_facts(player_df: pd.DataFrame) -> pd.DataFrame:
    if player_df.empty:
        return player_df

    player_df = player_df.copy()
    player_df["date"] = pd.to_datetime(player_df["date"], errors="coerce")
    player_df["rounds_played"] = (
        player_df["team_a_rounds"].fillna(0) + player_df["team_b_rounds"].fillna(0)
    )
    player_df["map_win"] = player_df["team_id"] == player_df["map_winner_id"]
    return player_df


def _prepare_team_map_facts(map_df: pd.DataFrame, round_df: pd.DataFrame) -> pd.DataFrame:
    if map_df.empty:
        return map_df

    map_df = map_df.copy()
    map_df["date"] = pd.to_datetime(map_df["date"], errors="coerce")
    round_stats = _build_round_stats(map_df, round_df)

    rows: list[dict[str, Any]] = []
    for row in map_df.to_dict("records"):
        total_rounds = int((row.get("team_a_rounds") or 0) + (row.get("team_b_rounds") or 0))
        is_overtime = total_rounds > 24

        team_payloads = [
            {
                "team_id": row["team_a_id"],
                "team_name": row["team_a_name"],
                "opponent_id": row["team_b_id"],
                "opponent_name": row["team_b_name"],
                "rounds_won": row.get("team_a_rounds") or 0,
                "rounds_lost": row.get("team_b_rounds") or 0,
            },
            {
                "team_id": row["team_b_id"],
                "team_name": row["team_b_name"],
                "opponent_id": row["team_a_id"],
                "opponent_name": row["team_a_name"],
                "rounds_won": row.get("team_b_rounds") or 0,
                "rounds_lost": row.get("team_a_rounds") or 0,
            },
        ]

        for payload in team_payloads:
            team_id = payload["team_id"]
            round_key = (row["map_id"], team_id)
            team_rounds = round_stats.get(round_key, {})
            rows.append({
                "match_id": row["match_id"],
                "date": row["date"],
                "event_name": row["event_name"],
                "stage_name": row["stage_name"],
                "event_region": row["event_region"],
                "event_tier": row["event_tier"],
                "map_id": row["map_id"],
                "map_number": row["map_number"],
                "map_name": row["map_name"],
                "team_id": team_id,
                "team_name": payload["team_name"],
                "opponent_id": payload["opponent_id"],
                "opponent_name": payload["opponent_name"],
                "rounds_won": int(payload["rounds_won"]),
                "rounds_lost": int(payload["rounds_lost"]),
                "round_diff": int(payload["rounds_won"]) - int(payload["rounds_lost"]),
                "rounds_played": total_rounds,
                "map_win": team_id == row["map_winner_id"],
                "match_win": team_id == row["match_winner_id"],
                "is_overtime": is_overtime,
                **team_rounds,
            })

    team_map_df = pd.DataFrame(rows)
    for col in (
        "attack_rounds_won",
        "attack_rounds_played",
        "defense_rounds_won",
        "defense_rounds_played",
        "pistol_rounds_won",
        "pistol_rounds_played",
        "close_chances",
        "closed_after_11",
        "comeback_chances",
        "comeback_wins",
    ):
        if col not in team_map_df.columns:
            team_map_df[col] = 0
        team_map_df[col] = team_map_df[col].fillna(0).astype(int)
    return team_map_df


def _prepare_comp_facts(player_df: pd.DataFrame) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    comp_rows = []
    comp_source = player_df.dropna(subset=["agent"]).copy()
    group_cols = [
        "match_id",
        "map_id",
        "date",
        "event_name",
        "stage_name",
        "event_region",
        "event_tier",
        "map_name",
        "team_id",
        "team_name",
        "map_win",
    ]
    for keys, group in comp_source.groupby(group_cols, dropna=False):
        key_map = dict(zip(group_cols, keys))
        agents = sorted(str(agent).strip() for agent in group["agent"] if str(agent).strip())
        comp_rows.append({
            **key_map,
            "comp": " / ".join(agents),
        })
    return pd.DataFrame(comp_rows)


def _build_round_stats(map_df: pd.DataFrame, round_df: pd.DataFrame) -> dict[tuple[int, str], dict[str, int]]:
    if map_df.empty:
        return {}

    stats: dict[tuple[int, str], dict[str, int]] = {}
    if round_df.empty:
        for row in map_df.to_dict("records"):
            for team_id in (row["team_a_id"], row["team_b_id"]):
                stats[(row["map_id"], team_id)] = _empty_round_stats()
        return stats

    map_lookup = {
        int(row["map_id"]): row
        for row in map_df.to_dict("records")
    }

    for map_id, group in round_df.groupby("map_id", dropna=False):
        base = map_lookup.get(int(map_id))
        if not base:
            continue

        team_a_id = base["team_a_id"]
        team_b_id = base["team_b_id"]
        team_stats = {
            team_a_id: _empty_round_stats(),
            team_b_id: _empty_round_stats(),
        }

        first_to_11: str | None = None
        halftime_row = None
        group = group.sort_values("round_number")

        for round_row in group.to_dict("records"):
            winner_id = round_row.get("winning_team_id")
            winner_side = str(round_row.get("winning_side", "")).strip().upper()
            loser_id = team_b_id if winner_id == team_a_id else team_a_id if winner_id == team_b_id else None
            if winner_id not in team_stats or loser_id not in team_stats:
                continue

            if winner_side == "T":
                team_stats[winner_id]["attack_rounds_won"] += 1
                team_stats[winner_id]["attack_rounds_played"] += 1
                team_stats[loser_id]["defense_rounds_played"] += 1
            elif winner_side == "CT":
                team_stats[winner_id]["defense_rounds_won"] += 1
                team_stats[winner_id]["defense_rounds_played"] += 1
                team_stats[loser_id]["attack_rounds_played"] += 1

            if int(round_row.get("round_number") or 0) in (1, 13):
                team_stats[team_a_id]["pistol_rounds_played"] += 1
                team_stats[team_b_id]["pistol_rounds_played"] += 1
                team_stats[winner_id]["pistol_rounds_won"] += 1

            score_a = round_row.get("score_a_after")
            score_b = round_row.get("score_b_after")
            if int(round_row.get("round_number") or 0) == 12:
                halftime_row = (score_a, score_b)

            if first_to_11 is None:
                if score_a == 11 and (score_b or 0) < 11:
                    first_to_11 = team_a_id
                elif score_b == 11 and (score_a or 0) < 11:
                    first_to_11 = team_b_id

        if first_to_11 in team_stats:
            team_stats[first_to_11]["close_chances"] = 1
            winner_id = base.get("map_winner_id")
            if winner_id == first_to_11:
                team_stats[first_to_11]["closed_after_11"] = 1

        if halftime_row and halftime_row[0] is not None and halftime_row[1] is not None:
            score_a, score_b = halftime_row
            if score_a > score_b:
                team_stats[team_b_id]["comeback_chances"] = 1
                if base.get("map_winner_id") == team_b_id:
                    team_stats[team_b_id]["comeback_wins"] = 1
            elif score_b > score_a:
                team_stats[team_a_id]["comeback_chances"] = 1
                if base.get("map_winner_id") == team_a_id:
                    team_stats[team_a_id]["comeback_wins"] = 1

        for team_id, payload in team_stats.items():
            stats[(int(map_id), team_id)] = payload

    return stats


def _aggregate_player_rows(player_df: pd.DataFrame) -> pd.DataFrame:
    df = player_df.copy()
    df["hs_weighted"] = df["headshot_pct"].fillna(0) * df["kills"].fillna(0).clip(lower=0)
    grouped = (
        df.sort_values(["date", "player_name"])
        .groupby("player_id", dropna=False)
        .agg(
            player=("player_name", "last"),
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
            country=("player_country", _latest_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            rounds=("rounds_played", "sum"),
            kills=("kills", "sum"),
            deaths=("deaths", "sum"),
            assists=("assists", "sum"),
            first_kills=("first_kills", "sum"),
            first_deaths=("first_deaths", "sum"),
            rating=("rating", "mean"),
            acs=("acs", "mean"),
            adr=("adr", "mean"),
            kast=("kast", "mean"),
            plus_minus=("plus_minus", "sum"),
            hs_weighted=("hs_weighted", "sum"),
            hs_weight=("kills", _positive_sum),
        )
        .reset_index(drop=True)
    )

    grouped = _coerce_numeric_columns(
        grouped,
        [
            "maps",
            "matches",
            "rounds",
            "kills",
            "deaths",
            "assists",
            "first_kills",
            "first_deaths",
            "rating",
            "acs",
            "adr",
            "kast",
            "plus_minus",
            "hs_weighted",
            "hs_weight",
        ],
    )
    grouped["kd"] = _safe_ratio(grouped["kills"], grouped["deaths"])
    grouped["headshot_pct"] = _weighted_ratio(grouped["hs_weighted"], grouped["hs_weight"])
    grouped["entry_attempts"] = grouped["first_kills"] + grouped["first_deaths"]
    grouped["entry_success_pct"] = _safe_ratio(grouped["first_kills"], grouped["entry_attempts"])
    grouped["kills_per_map"] = _safe_ratio(grouped["kills"], grouped["maps"])
    grouped["assists_per_map"] = _safe_ratio(grouped["assists"], grouped["maps"])
    grouped["deaths_per_map"] = _safe_ratio(grouped["deaths"], grouped["maps"])
    grouped["first_kills_per_map"] = _safe_ratio(grouped["first_kills"], grouped["maps"])
    grouped["first_deaths_per_map"] = _safe_ratio(grouped["first_deaths"], grouped["maps"])
    return grouped


def _aggregate_team_rows(team_map_df: pd.DataFrame) -> pd.DataFrame:
    df = team_map_df.copy()
    match_rows = df.drop_duplicates(subset=["match_id", "team_id"]).copy()

    grouped = (
        df.sort_values(["date", "team_name"])
        .groupby("team_id", dropna=False)
        .agg(
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            rounds=("rounds_played", "sum"),
            map_wins=("map_win", "sum"),
            round_diff_total=("round_diff", "sum"),
            attack_rounds_won=("attack_rounds_won", "sum"),
            attack_rounds_played=("attack_rounds_played", "sum"),
            defense_rounds_won=("defense_rounds_won", "sum"),
            defense_rounds_played=("defense_rounds_played", "sum"),
            pistol_rounds_won=("pistol_rounds_won", "sum"),
            pistol_rounds_played=("pistol_rounds_played", "sum"),
            close_chances=("close_chances", "sum"),
            closed_after_11=("closed_after_11", "sum"),
            comeback_chances=("comeback_chances", "sum"),
            comeback_wins=("comeback_wins", "sum"),
        )
        .reset_index()
    )

    grouped = _coerce_numeric_columns(
        grouped,
        [
            "maps",
            "matches",
            "rounds",
            "map_wins",
            "round_diff_total",
            "attack_rounds_won",
            "attack_rounds_played",
            "defense_rounds_won",
            "defense_rounds_played",
            "pistol_rounds_won",
            "pistol_rounds_played",
            "close_chances",
            "closed_after_11",
            "comeback_chances",
            "comeback_wins",
        ],
    )

    match_wins = pd.to_numeric(match_rows.groupby("team_id")["match_win"].mean(), errors="coerce").rename("match_win_pct")
    overtime_rows = pd.to_numeric(
        df[df["is_overtime"]].groupby("team_id")["map_win"].mean(),
        errors="coerce",
    ).rename("overtime_win_pct")

    grouped = grouped.merge(match_wins, on="team_id", how="left")
    grouped = grouped.merge(overtime_rows, on="team_id", how="left")
    grouped["map_win_pct"] = _safe_ratio(grouped["map_wins"], grouped["maps"])
    grouped["attack_round_win_pct"] = _safe_ratio(grouped["attack_rounds_won"], grouped["attack_rounds_played"])
    grouped["defense_round_win_pct"] = _safe_ratio(grouped["defense_rounds_won"], grouped["defense_rounds_played"])
    grouped["pistol_win_pct"] = _safe_ratio(grouped["pistol_rounds_won"], grouped["pistol_rounds_played"])
    grouped["closing_pct"] = _safe_ratio(grouped["closed_after_11"], grouped["close_chances"])
    grouped["comeback_pct"] = _safe_ratio(grouped["comeback_wins"], grouped["comeback_chances"])
    grouped["avg_round_diff"] = _safe_ratio(grouped["round_diff_total"], grouped["maps"])

    map_labels = _best_worst_map_labels(df)
    grouped = grouped.merge(map_labels, on="team_id", how="left")
    grouped["best_map"] = grouped["best_map"].fillna("—")
    grouped["worst_map"] = grouped["worst_map"].fillna("—")
    return grouped


def _aggregate_agent_rows(player_df: pd.DataFrame) -> pd.DataFrame:
    df = player_df.copy()
    df["hs_weighted"] = df["headshot_pct"].fillna(0) * df["kills"].fillna(0).clip(lower=0)
    total_picks = max(len(df), 1)
    grouped = (
        df.groupby("agent", dropna=False)
        .agg(
            picks=("map_id", "count"),
            maps=("map_id", "count"),
            wins=("map_win", "sum"),
            acs=("acs", "mean"),
            adr=("adr", "mean"),
            kast=("kast", "mean"),
            kills=("kills", "sum"),
            deaths=("deaths", "sum"),
            hs_weighted=("hs_weighted", "sum"),
            hs_weight=("kills", _positive_sum),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(
        grouped,
        ["picks", "maps", "wins", "acs", "adr", "kast", "kills", "deaths", "hs_weighted", "hs_weight"],
    )
    grouped["pick_rate"] = grouped["picks"] / total_picks
    grouped["win_rate"] = _safe_ratio(grouped["wins"], grouped["picks"])
    grouped["kd"] = _safe_ratio(grouped["kills"], grouped["deaths"])
    grouped["headshot_pct"] = _weighted_ratio(grouped["hs_weighted"], grouped["hs_weight"])

    best_players = build_best_players_by_agent(df)
    if not best_players.empty:
        grouped = grouped.merge(
            best_players[["agent", "player", "team"]].rename(columns={"player": "best_player", "team": "best_player_team"}),
            on="agent",
            how="left",
        )
    else:
        grouped["best_player"] = "—"
        grouped["best_player_team"] = "—"
    grouped["best_player"] = grouped.get("best_player", pd.Series(index=grouped.index, dtype="object")).fillna("—")
    grouped["best_player_team"] = grouped.get("best_player_team", pd.Series(index=grouped.index, dtype="object")).fillna("—")
    return grouped


def _best_worst_map_labels(team_map_df: pd.DataFrame) -> pd.DataFrame:
    map_rates = (
        team_map_df
        .groupby(["team_id", "map_name"], dropna=False)
        .agg(
            maps=("map_id", "count"),
            win_rate=("map_win", "mean"),
        )
        .reset_index()
    )
    eligible = map_rates[map_rates["maps"] >= 2].copy()
    if eligible.empty:
        return pd.DataFrame(columns=["team_id", "best_map", "worst_map"])

    best = (
        eligible.sort_values(["team_id", "win_rate", "maps"], ascending=[True, False, False])
        .groupby("team_id", as_index=False)
        .first()[["team_id", "map_name"]]
        .rename(columns={"map_name": "best_map"})
    )
    worst = (
        eligible.sort_values(["team_id", "win_rate", "maps"], ascending=[True, True, False])
        .groupby("team_id", as_index=False)
        .first()[["team_id", "map_name"]]
        .rename(columns={"map_name": "worst_map"})
    )
    return best.merge(worst, on="team_id", how="outer")


def _rank_frame(df: pd.DataFrame, metric_key: str, metric_groups: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if df.empty or metric_key not in metric_groups or metric_key not in df.columns:
        return pd.DataFrame()

    ascending = bool(metric_groups[metric_key].get("ascending", False))
    ranked = df.dropna(subset=[metric_key]).copy()
    ranked = ranked.sort_values([metric_key], ascending=ascending).reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def _filter_frame(
    df: pd.DataFrame,
    *,
    start_date=None,
    end_date=None,
    events: set[str],
    regions: set[str],
    tiers: set[str],
    maps: set[str],
    teams: set[str],
    stages: set[str],
) -> pd.DataFrame:
    if df.empty:
        return df

    from datetime import date as _date
    if isinstance(start_date, str):
        start_date = _date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = _date.fromisoformat(end_date)

    out = df.copy()
    if start_date is not None and "date" in out.columns:
        out = out[out["date"].dt.date >= start_date].copy()
    if end_date is not None and "date" in out.columns:
        out = out[out["date"].dt.date <= end_date].copy()
    if events and "event_name" in out.columns:
        out = out[out["event_name"].isin(events)].copy()
    if regions and "event_region" in out.columns:
        out = out[out["event_region"].isin(regions)].copy()
    if tiers and "event_tier" in out.columns:
        out = out[out["event_tier"].isin(tiers)].copy()
    if maps and "map_name" in out.columns:
        out = out[out["map_name"].isin(maps)].copy()
    if teams and "team_name" in out.columns:
        out = out[out["team_name"].isin(teams)].copy()
    if stages and "stage_name" in out.columns:
        out = out[out["stage_name"].isin(stages)].copy()
    return out


def _weighted_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return _safe_ratio(numerator, denominator)


def _safe_ratio(numerator, denominator) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    if isinstance(denominator, pd.Series):
        den = pd.to_numeric(denominator, errors="coerce")
    else:
        den = pd.Series(denominator, index=num.index)
        den = pd.to_numeric(den, errors="coerce")
    den = den.where(den != 0, np.nan)
    return num.div(den)


def _coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _empty_round_stats() -> dict[str, int]:
    return {
        "attack_rounds_won": 0,
        "attack_rounds_played": 0,
        "defense_rounds_won": 0,
        "defense_rounds_played": 0,
        "pistol_rounds_won": 0,
        "pistol_rounds_played": 0,
        "close_chances": 0,
        "closed_after_11": 0,
        "comeback_chances": 0,
        "comeback_wins": 0,
    }


def _sorted_nonempty(values) -> list[str]:
    if values is None:
        return []
    return sorted(
        {
            str(value).strip()
            for value in values.dropna()
            if str(value).strip() and str(value).strip().lower() != "nan"
        }
    )


def _mode_nonempty(series: pd.Series) -> str:
    cleaned = [
        str(value).strip()
        for value in series
        if str(value).strip() and str(value).strip().lower() != "nan"
    ]
    if not cleaned:
        return "Unknown"
    return pd.Series(cleaned).mode().iloc[0]


def _latest_nonempty(series: pd.Series) -> str:
    cleaned = [
        str(value).strip()
        for value in series
        if str(value).strip() and str(value).strip().lower() != "nan"
    ]
    return cleaned[-1] if cleaned else ""


def _positive_sum(series: pd.Series) -> float:
    return float(series.fillna(0).clip(lower=0).sum())
