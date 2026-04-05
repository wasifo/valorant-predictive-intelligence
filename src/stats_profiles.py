from __future__ import annotations

from datetime import date as _date
from datetime import datetime as _datetime
from typing import Any

import pandas as pd

from src.stats_center import (
    PLAYER_METRICS,
    TEAM_METRICS,
    _aggregate_player_rows,
    _aggregate_team_rows,
    _coerce_numeric_columns,
    _latest_nonempty,
    _mode_nonempty,
    _rank_frame,
    _safe_ratio,
    _weighted_ratio,
)


EVENT_PLAYER_METRICS: dict[str, dict[str, Any]] = {
    key: PLAYER_METRICS[key]
    for key in ("rating", "acs", "adr", "kast", "kd", "headshot_pct", "entry_success_pct", "kills")
}

TEAM_RELIANCE_METRICS: dict[str, dict[str, Any]] = {
    "top_player_kill_share": {"label": "Top Player Kill Share", "ascending": False, "format": "pct1"},
    "top_player_entry_share": {"label": "Top Player Entry Share", "ascending": False, "format": "pct1"},
    "top_two_kill_share": {"label": "Top Two Kill Share", "ascending": False, "format": "pct1"},
    "top_player_rating": {"label": "Top Player Rating", "ascending": False, "format": "float2"},
}


PROFILE_TREND_METRICS: dict[str, dict[str, Any]] = {
    "rating": PLAYER_METRICS["rating"],
    "acs": PLAYER_METRICS["acs"],
    "kast": PLAYER_METRICS["kast"],
    "entry_success_pct": PLAYER_METRICS["entry_success_pct"],
    "kills_per_map": PLAYER_METRICS["kills_per_map"],
}


def stage_bucket(stage_name: str | None) -> str:
    text = (stage_name or "").strip().lower()
    if not text:
        return "Unknown"

    playoff_tokens = ("playoff", "grand final", "grand finals", "final", "quarter", "semi", "lower", "upper", "decider")
    group_tokens = ("group", "regular season", "main stage", "main event", "open qualifier", "closed qualifier", "qualifier", "advance stage", "play-in")

    if any(token in text for token in playoff_tokens):
        return "Playoffs"
    if any(token in text for token in group_tokens):
        return "Group / Regular"
    return stage_name or "Unknown"


def with_stage_bucket(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["stage_bucket"] = out.get("stage_name", pd.Series(index=out.index, dtype="object")).map(stage_bucket)
    return out


def _freshness_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """Extract date-range and staleness metadata from a facts subset."""
    if df.empty or "date" not in df.columns:
        return {
            "latest_match_date": None,
            "oldest_match_date": None,
            "data_span_days": 0,
            "staleness_days": None,
            "total_maps": len(df),
            "total_matches": df["match_id"].nunique() if "match_id" in df.columns else 0,
        }
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dates.empty:
        return {
            "latest_match_date": None,
            "oldest_match_date": None,
            "data_span_days": 0,
            "staleness_days": None,
            "total_maps": len(df),
            "total_matches": df["match_id"].nunique() if "match_id" in df.columns else 0,
        }
    latest = dates.max()
    oldest = dates.min()
    now = pd.Timestamp.now(tz=latest.tz) if latest.tz else pd.Timestamp.now()
    staleness = (now - latest).days
    return {
        "latest_match_date": latest,
        "oldest_match_date": oldest,
        "data_span_days": (latest - oldest).days,
        "staleness_days": staleness,
        "total_maps": len(df),
        "total_matches": df["match_id"].nunique() if "match_id" in df.columns else 0,
    }


def build_player_scope_leaderboard(
    player_df: pd.DataFrame,
    scope_col: str,
    metric_key: str,
    *,
    min_maps: int = 3,
    min_rounds: int = 72,
) -> pd.DataFrame:
    if player_df.empty or scope_col not in player_df.columns:
        return pd.DataFrame()

    df = player_df.copy()
    df["hs_weighted"] = df["headshot_pct"].fillna(0) * df["kills"].fillna(0).clip(lower=0)
    grouped = (
        df.sort_values(["date", "player_name"])
        .groupby([scope_col, "player_id"], dropna=False)
        .agg(
            player=("player_name", "last"),
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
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
            hs_weighted=("hs_weighted", "sum"),
            hs_weight=("kills", "sum"),
        )
        .reset_index()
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
            "hs_weighted",
            "hs_weight",
        ],
    )
    grouped["kd"] = _safe_ratio(grouped["kills"], grouped["deaths"])
    grouped["headshot_pct"] = _weighted_ratio(grouped["hs_weighted"], grouped["hs_weight"])
    grouped["entry_success_pct"] = _safe_ratio(grouped["first_kills"], grouped["first_kills"] + grouped["first_deaths"])
    grouped["kills_per_map"] = _safe_ratio(grouped["kills"], grouped["maps"])
    grouped = grouped[(grouped["maps"] >= min_maps) & (grouped["rounds"] >= min_rounds)].copy()
    return _rank_frame(grouped, metric_key, EVENT_PLAYER_METRICS)


def build_event_day_leaderboard(
    player_df: pd.DataFrame,
    metric_key: str,
    *,
    min_maps: int = 1,
    min_rounds: int = 24,
) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    df = player_df.copy()
    df["event_day"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df["scope_label"] = df.get("event_name", "").fillna("Unknown").astype(str) + " · " + df["event_day"].astype(str)
    grouped = build_player_scope_leaderboard(df, "scope_label", metric_key, min_maps=min_maps, min_rounds=min_rounds)
    if grouped.empty:
        return grouped
    parsed = grouped["scope_label"].str.split(" · ", n=1, expand=True)
    if parsed.shape[1] == 2:
        grouped["event_name"] = parsed[0]
        grouped["scope_day"] = parsed[1]
    else:
        grouped["event_name"] = "Unknown"
        grouped["scope_day"] = grouped["scope_label"]
    return grouped


def build_event_stage_leaderboard(
    player_df: pd.DataFrame,
    metric_key: str,
    *,
    scope_col: str = "event_name",
    min_maps: int = 3,
    min_rounds: int = 72,
) -> pd.DataFrame:
    df = with_stage_bucket(player_df)
    return build_player_scope_leaderboard(df, scope_col, metric_key, min_maps=min_maps, min_rounds=min_rounds)


def build_team_reliance_rows(player_df: pd.DataFrame) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    grouped = (
        player_df.sort_values(["date", "player_name"])
        .groupby(["team_id", "player_id"], dropna=False)
        .agg(
            team=("team_name", "last"),
            player=("player_name", "last"),
            region=("event_region", _mode_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            kills=("kills", "sum"),
            first_kills=("first_kills", "sum"),
            rating=("rating", "mean"),
            acs=("acs", "mean"),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(grouped, ["maps", "matches", "kills", "first_kills", "rating", "acs"])

    grouped["team_total_kills"] = grouped.groupby("team_id")["kills"].transform("sum")
    grouped["team_total_first_kills"] = grouped.groupby("team_id")["first_kills"].transform("sum")
    grouped["kill_share"] = _safe_ratio(grouped["kills"], grouped["team_total_kills"])
    grouped["entry_share"] = _safe_ratio(grouped["first_kills"], grouped["team_total_first_kills"])
    grouped = grouped.sort_values(["team", "kill_share", "rating"], ascending=[True, False, False]).reset_index(drop=True)
    grouped["player_rank"] = grouped.groupby("team_id").cumcount() + 1
    return grouped


def build_team_reliance_summary(player_df: pd.DataFrame, *, min_maps: int = 5) -> pd.DataFrame:
    rows = build_team_reliance_rows(player_df)
    if rows.empty:
        return rows

    eligible = rows[rows["maps"] >= min_maps].copy()
    if eligible.empty:
        return pd.DataFrame()

    summaries: list[dict[str, Any]] = []
    for team_id, group in eligible.groupby("team_id", dropna=False):
        group = group.sort_values(["kill_share", "rating"], ascending=[False, False]).reset_index(drop=True)
        top = group.iloc[0]
        top_two_kills = group.head(2)["kills"].sum()
        team_total_kills = group["kills"].sum()
        summaries.append(
            {
                "team_id": team_id,
                "team": top["team"],
                "region": top["region"],
                "maps": int(group["maps"].max()),
                "players_used": int(group["player_id"].nunique()),
                "primary_player": top["player"],
                "top_player_kill_share": float(top["kill_share"]) if pd.notna(top["kill_share"]) else None,
                "top_player_entry_share": float(top["entry_share"]) if pd.notna(top["entry_share"]) else None,
                "top_two_kill_share": float(top_two_kills / team_total_kills) if team_total_kills else None,
                "top_player_rating": float(top["rating"]) if pd.notna(top["rating"]) else None,
            }
        )

    summary_df = pd.DataFrame(summaries)
    summary_df = _coerce_numeric_columns(summary_df, ["maps", "players_used", "top_player_kill_share", "top_player_entry_share", "top_two_kill_share", "top_player_rating"])
    return summary_df.sort_values(["top_player_kill_share", "top_player_rating"], ascending=[False, False]).reset_index(drop=True)


def build_team_event_comparison(
    team_map_df: pd.DataFrame,
    metric_key: str,
    *,
    scope_col: str = "event_name",
    min_maps: int = 3,
) -> pd.DataFrame:
    if team_map_df.empty or scope_col not in team_map_df.columns:
        return pd.DataFrame()

    df = with_stage_bucket(team_map_df)
    grouped = (
        df.sort_values(["date", "team_name"])
        .groupby([scope_col, "team_id"], dropna=False)
        .agg(
            team=("team_name", "last"),
            region=("event_region", _mode_nonempty),
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            rounds=("rounds_played", "sum"),
            map_wins=("map_win", "sum"),
            attack_rounds_won=("attack_rounds_won", "sum"),
            attack_rounds_played=("attack_rounds_played", "sum"),
            defense_rounds_won=("defense_rounds_won", "sum"),
            defense_rounds_played=("defense_rounds_played", "sum"),
            pistol_rounds_won=("pistol_rounds_won", "sum"),
            pistol_rounds_played=("pistol_rounds_played", "sum"),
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
            "attack_rounds_won",
            "attack_rounds_played",
            "defense_rounds_won",
            "defense_rounds_played",
            "pistol_rounds_won",
            "pistol_rounds_played",
        ],
    )
    grouped["map_win_pct"] = _safe_ratio(grouped["map_wins"], grouped["maps"])
    grouped["attack_round_win_pct"] = _safe_ratio(grouped["attack_rounds_won"], grouped["attack_rounds_played"])
    grouped["defense_round_win_pct"] = _safe_ratio(grouped["defense_rounds_won"], grouped["defense_rounds_played"])
    grouped["pistol_win_pct"] = _safe_ratio(grouped["pistol_rounds_won"], grouped["pistol_rounds_played"])
    grouped = grouped[grouped["maps"] >= min_maps].copy()
    return _rank_frame(grouped, metric_key, TEAM_METRICS)


def build_player_profile(facts: dict[str, pd.DataFrame], player_id: str) -> dict[str, Any]:
    player_df = facts.get("player_facts", pd.DataFrame())
    if player_df.empty:
        return {}

    subset = player_df[player_df["player_id"] == player_id].copy()
    if subset.empty:
        return {}

    # Sort once by date so all iloc[-1] / "last" aggregations use the most recent row
    subset = subset.sort_values(["date", "match_id", "map_number"], ascending=True)

    overview = _aggregate_player_rows(subset)
    overview_row = overview.iloc[0].to_dict() if not overview.empty else {}

    match_trend = (
        subset.sort_values(["date", "match_id", "map_number"])
        .groupby(["date", "match_id"], dropna=False)
        .agg(
            maps=("map_id", "count"),
            rating=("rating", "mean"),
            acs=("acs", "mean"),
            kast=("kast", "mean"),
            first_kills=("first_kills", "sum"),
            first_deaths=("first_deaths", "sum"),
            kills=("kills", "sum"),
        )
        .reset_index()
    )
    match_trend = _coerce_numeric_columns(match_trend, ["maps", "rating", "acs", "kast", "first_kills", "first_deaths", "kills"])
    match_trend["entry_success_pct"] = _safe_ratio(match_trend["first_kills"], match_trend["first_kills"] + match_trend["first_deaths"])
    match_trend["kills_per_map"] = _safe_ratio(match_trend["kills"], match_trend["maps"])

    map_splits = build_player_scope_leaderboard(subset, "map_name", "rating", min_maps=1, min_rounds=24)
    event_splits = build_player_scope_leaderboard(subset, "event_name", "rating", min_maps=1, min_rounds=24)
    stage_splits = build_player_scope_leaderboard(with_stage_bucket(subset), "stage_bucket", "rating", min_maps=1, min_rounds=24)

    recent_maps = (
        subset.sort_values(["date", "match_id", "map_number"], ascending=[False, False, False])[
            ["date", "event_name", "stage_name", "map_name", "team_name", "acs", "rating", "kast", "kills", "deaths", "assists", "first_kills", "first_deaths"]
        ]
        .head(20)
        .reset_index(drop=True)
    )

    # Derive current team from the most recent stat row (subset is date-sorted asc)
    latest_row = subset.iloc[-1]
    current_team = str(latest_row.get("team_name", "") or "")
    player_name = str(latest_row.get("player_name", "") or "")

    freshness = _freshness_metadata(subset)
    freshness["latest_match_team"] = current_team

    return {
        "player_name": player_name,
        "team_name": current_team,
        "player_id": player_id,
        "overview": overview_row,
        "trend": match_trend,
        "map_splits": map_splits,
        "event_splits": event_splits,
        "stage_splits": stage_splits,
        "recent_maps": recent_maps,
        "side_splits_supported": False,
        "freshness": freshness,
    }


def build_team_profile(facts: dict[str, pd.DataFrame], team_id: str) -> dict[str, Any]:
    player_df = facts.get("player_facts", pd.DataFrame())
    team_map_df = facts.get("team_map_facts", pd.DataFrame())
    if player_df.empty or team_map_df.empty:
        return {}

    player_subset = player_df[player_df["team_id"] == team_id].copy()
    map_subset = team_map_df[team_map_df["team_id"] == team_id].copy()
    if player_subset.empty or map_subset.empty:
        return {}

    # Sort by date so iloc[-1] gives the most recent row
    map_subset = map_subset.sort_values(["date", "match_id", "map_number"], ascending=True)

    overview = _aggregate_team_rows(map_subset)
    overview_row = overview.iloc[0].to_dict() if not overview.empty else {}

    contribution = build_team_reliance_rows(player_subset)
    map_pool = (
        map_subset.groupby("map_name", dropna=False)
        .agg(
            maps=("map_id", "count"),
            matches=("match_id", "nunique"),
            wins=("map_win", "sum"),
            avg_round_diff=("round_diff", "mean"),
        )
        .reset_index()
    )
    map_pool = _coerce_numeric_columns(map_pool, ["maps", "matches", "wins", "avg_round_diff"])
    map_pool["map_win_pct"] = _safe_ratio(map_pool["wins"], map_pool["maps"])
    map_pool = map_pool.sort_values(["map_win_pct", "maps"], ascending=[False, False]).reset_index(drop=True)

    event_history = build_team_event_comparison(map_subset, "map_win_pct", scope_col="event_name", min_maps=1)
    stage_history = build_team_event_comparison(with_stage_bucket(map_subset), "map_win_pct", scope_col="stage_bucket", min_maps=1)

    recent_matches = (
        map_subset.sort_values(["date", "match_id", "map_number"], ascending=[False, False, False])
        .groupby(["date", "match_id"], dropna=False)
        .agg(
            opponent=("opponent_name", "last"),
            event_name=("event_name", "last"),
            stage_name=("stage_name", "last"),
            maps=("map_id", "count"),
            map_wins=("map_win", "sum"),
            round_diff=("round_diff", "sum"),
        )
        .reset_index()
        .head(20)
    )
    recent_matches = _coerce_numeric_columns(recent_matches, ["maps", "map_wins", "round_diff"])

    return {
        "team_name": map_subset["team_name"].iloc[-1],
        "team_id": team_id,
        "overview": overview_row,
        "contribution": contribution,
        "map_pool": map_pool,
        "event_history": event_history,
        "stage_history": stage_history,
        "recent_matches": recent_matches,
        "side_splits_supported": True,
        "freshness": _freshness_metadata(map_subset),
    }


def build_team_side_split_table(team_map_df: pd.DataFrame) -> pd.DataFrame:
    if team_map_df.empty:
        return pd.DataFrame()

    grouped = (
        with_stage_bucket(team_map_df)
        .groupby("stage_bucket", dropna=False)
        .agg(
            maps=("map_id", "count"),
            attack_rounds_won=("attack_rounds_won", "sum"),
            attack_rounds_played=("attack_rounds_played", "sum"),
            defense_rounds_won=("defense_rounds_won", "sum"),
            defense_rounds_played=("defense_rounds_played", "sum"),
            pistol_rounds_won=("pistol_rounds_won", "sum"),
            pistol_rounds_played=("pistol_rounds_played", "sum"),
        )
        .reset_index()
    )
    grouped = _coerce_numeric_columns(
        grouped,
        [
            "maps",
            "attack_rounds_won",
            "attack_rounds_played",
            "defense_rounds_won",
            "defense_rounds_played",
            "pistol_rounds_won",
            "pistol_rounds_played",
        ],
    )
    grouped["attack_round_win_pct"] = _safe_ratio(grouped["attack_rounds_won"], grouped["attack_rounds_played"])
    grouped["defense_round_win_pct"] = _safe_ratio(grouped["defense_rounds_won"], grouped["defense_rounds_played"])
    grouped["pistol_win_pct"] = _safe_ratio(grouped["pistol_rounds_won"], grouped["pistol_rounds_played"])
    return grouped.sort_values("maps", ascending=False).reset_index(drop=True)


def list_player_options(player_df: pd.DataFrame) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame(columns=["player_id", "label", "player_name", "team_name"])

    options = (
        player_df.sort_values(["player_name", "date"])
        .groupby("player_id", dropna=False)
        .agg(
            player_name=("player_name", "last"),
            team_name=("team_name", "last"),
        )
        .reset_index()
    )
    options["label"] = options["player_name"] + " · " + options["team_name"]
    return options.sort_values(["player_name", "team_name"]).reset_index(drop=True)


def list_team_options(team_map_df: pd.DataFrame) -> pd.DataFrame:
    if team_map_df.empty:
        return pd.DataFrame(columns=["team_id", "label", "team_name"])

    options = (
        team_map_df.sort_values(["team_name", "date"])
        .groupby("team_id", dropna=False)
        .agg(team_name=("team_name", "last"))
        .reset_index()
    )
    options["label"] = options["team_name"]
    return options.sort_values("team_name").reset_index(drop=True)
