"""
Daily Intel — automatic stat card generation engine.

Generates willminder-style stat posts from the live database and persists
them to the daily_intel_posts SQLite table so they can be browsed, filtered,
and reloaded without re-running the generator.

Public API
----------
generate_daily_posts(scope, region, tier, force)   – main entry point
load_daily_posts(limit, card_type, scope)           – read persisted posts
delete_old_posts(keep_days)                         – prune stale records
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.database import db_conn, initialize_db
from src.stats_center import (
    AGENT_METRICS,
    PLAYER_METRICS,
    TEAM_METRICS,
    apply_stats_filters,
    build_agent_leaderboard,
    build_map_bias_table,
    build_player_leaderboard,
    build_player_map_leaderboard,
    build_team_leaderboard,
    build_team_map_leaderboard,
    format_metric_value,
    load_stats_facts,
)

logger = logging.getLogger("val_intel.daily_intel")

# ── Scope definitions ─────────────────────────────────────────────────────────

SCOPES: dict[str, dict[str, Any]] = {
    "last_7_days":  {"label": "Last 7 Days",  "days": 7},
    "last_30_days": {"label": "Last 30 Days", "days": 30},
    "last_90_days": {"label": "Last 90 Days", "days": 90},
    "all_time":     {"label": "All Time",     "days": None},
}

# ── Card type catalogue ───────────────────────────────────────────────────────

CARD_CATALOGUE: list[dict[str, Any]] = [
    # Player cards
    {"card_type": "top_rating",        "title": "Top Rated Players",        "entity_type": "player", "metric": "rating",            "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_kast",          "title": "Highest KAST%",            "entity_type": "player", "metric": "kast",              "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_acs",           "title": "Highest ACS",              "entity_type": "player", "metric": "acs",               "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_adr",           "title": "Highest ADR",              "entity_type": "player", "metric": "adr",               "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_kd",            "title": "Best K/D Ratio",           "entity_type": "player", "metric": "kd",                "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_hs",            "title": "Best Headshot%",           "entity_type": "player", "metric": "headshot_pct",      "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_entry",         "title": "Entry Success Leaders",    "entity_type": "player", "metric": "entry_success_pct", "top_n": 10, "min_maps": 5,  "min_rounds": 120},
    {"card_type": "top_first_bloods",  "title": "Most First Bloods / Map",  "entity_type": "player", "metric": "first_kills_per_map","top_n": 10,"min_maps": 5,  "min_rounds": 120},
    # Team cards
    {"card_type": "top_team_winrate",  "title": "Best Team Win Rate",       "entity_type": "team",   "metric": "match_win_pct",     "top_n": 10, "min_maps": 4,  "min_matches": 2},
    {"card_type": "top_map_winrate",   "title": "Best Map Win Rate",        "entity_type": "team",   "metric": "map_win_pct",       "top_n": 10, "min_maps": 4,  "min_matches": 2},
    {"card_type": "top_attack",        "title": "Best Attack-Side Teams",   "entity_type": "team",   "metric": "attack_round_win_pct","top_n": 10,"min_maps": 4, "min_matches": 2},
    {"card_type": "top_defense",       "title": "Best Defense-Side Teams",  "entity_type": "team",   "metric": "defense_round_win_pct","top_n":10,"min_maps": 4, "min_matches": 2},
    {"card_type": "top_pistol",        "title": "Best Pistol Teams",        "entity_type": "team",   "metric": "pistol_win_pct",    "top_n": 10, "min_maps": 4,  "min_matches": 2},
    # Agent cards
    {"card_type": "top_agent_winrate", "title": "Best Agent Win Rates",     "entity_type": "agent",  "metric": "win_rate",          "top_n": 10, "min_maps": 20, "min_rounds": 1},
    {"card_type": "top_agent_acs",     "title": "Highest ACS by Agent",     "entity_type": "agent",  "metric": "acs",               "top_n": 10, "min_maps": 20, "min_rounds": 1},
]


# ── Generation helpers ────────────────────────────────────────────────────────

def _date_bounds(scope: str) -> tuple[Any, Any]:
    """Return (start_date, end_date) for the given scope key."""
    cfg = SCOPES.get(scope, SCOPES["last_30_days"])
    end_dt = datetime.now(tz=timezone.utc).date()
    if cfg["days"] is None:
        return None, None
    return end_dt - timedelta(days=cfg["days"]), end_dt


def _safe_rows(df: pd.DataFrame, label_col: str, metric_col: str, top_n: int) -> list[dict]:
    """Convert top-N leaderboard rows to a JSON-serialisable list."""
    if df.empty or label_col not in df.columns or metric_col not in df.columns:
        return []
    out = []
    for rank, (_, row) in enumerate(df.head(top_n).iterrows(), 1):
        val = row.get(metric_col)
        try:
            val = float(val)
            if np.isnan(val) or np.isinf(val):
                val = None
        except (TypeError, ValueError):
            val = None
        out.append({
            "rank":   rank,
            "label":  str(row.get(label_col, "")),
            "value":  val,
            "team":   str(row.get("team", "") or ""),
            "region": str(row.get("region", "") or ""),
            "maps":   int(row.get("maps", 0) or 0),
        })
    return out


def _data_quality(rows: list[dict], min_entities: int = 3) -> tuple[str, str]:
    """Return (quality_flag, note) for a generated card."""
    n = len(rows)
    if n == 0:
        return "error", "No rows — data may be missing or filters too strict."
    if n < min_entities:
        return "warn", f"Only {n} row(s) — increase date scope for better coverage."
    return "ok", ""


def _persist_post(
    *,
    card_type: str,
    title: str,
    subtitle: str,
    scope: str,
    metric_key: str,
    entity_type: str,
    rows: list[dict],
    footer: str = "",
    filter_region: str = "",
    filter_tier: str = "",
    filter_event: str = "",
) -> int:
    """Insert one generated post into the database. Returns the new post_id."""
    quality, quality_note = _data_quality(rows)
    scope_cfg = SCOPES.get(scope, SCOPES["last_30_days"])
    now_str = datetime.now(tz=timezone.utc).isoformat()

    with db_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO daily_intel_posts
                (generated_at, card_type, title, subtitle, scope, scope_label,
                 metric_key, entity_type, filter_region, filter_tier, filter_event,
                 rows_json, footer, data_quality, data_quality_note, n_entities)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                now_str, card_type, title, subtitle, scope,
                scope_cfg["label"], metric_key, entity_type,
                filter_region, filter_tier, filter_event,
                json.dumps(rows), footer,
                quality, quality_note, len(rows),
            ),
        )
    return cur.lastrowid  # type: ignore[return-value]


# ── Main generator ────────────────────────────────────────────────────────────

def generate_daily_posts(
    scope: str = "last_30_days",
    region: str = "",
    tier: str = "",
    event: str = "",
    force: bool = False,
    card_types: list[str] | None = None,
) -> list[int]:
    """
    Generate all stat cards for the given scope and persist them.

    Parameters
    ----------
    scope       : one of SCOPES keys
    region      : optional region filter (empty = all)
    tier        : optional tier filter (empty = all)
    event       : optional event filter (empty = all)
    force       : if False, skip cards that were already generated today
    card_types  : list of specific card_type keys to generate (None = all)

    Returns list of newly inserted post_ids.
    """
    initialize_db()
    logger.info(f"[daily_intel] Generating posts scope={scope} region={region!r} force={force}")

    # Skip if already generated today (unless force)
    if not force:
        today_str = datetime.now(tz=timezone.utc).date().isoformat()
        with db_conn() as conn:
            existing = conn.execute(
                """
                SELECT COUNT(*) FROM daily_intel_posts
                WHERE generated_at >= ?
                  AND scope = ?
                  AND COALESCE(filter_region,'') = ?
                  AND COALESCE(filter_tier,'') = ?
                """,
                (today_str, scope, region, tier),
            ).fetchone()[0]
        if existing > 0:
            logger.info(f"[daily_intel] Already generated today ({existing} posts) — skipping")
            return []

    # Load all facts
    try:
        facts = load_stats_facts()
    except Exception as exc:
        logger.error(f"[daily_intel] Could not load stats facts: {exc}")
        return []

    start_date, end_date = _date_bounds(scope)

    # Apply scope filters
    filtered = apply_stats_filters(
        facts,
        start_date=start_date,
        end_date=end_date,
        regions=[region] if region else [],
        tiers=[tier]     if tier   else [],
        events=[event]   if event  else [],
    )
    pf  = filtered.get("player_facts",   pd.DataFrame())
    tmf = filtered.get("team_map_facts",  pd.DataFrame())

    scope_label = SCOPES.get(scope, SCOPES["last_30_days"])["label"]
    region_label = region or "All Regions"

    catalogue = CARD_CATALOGUE
    if card_types:
        catalogue = [c for c in catalogue if c["card_type"] in card_types]

    inserted_ids: list[int] = []

    for card in catalogue:
        ctype       = card["card_type"]
        etype       = card["entity_type"]
        metric      = card["metric"]
        top_n       = card.get("top_n", 10)
        min_maps    = card.get("min_maps", 3)
        min_matches = card.get("min_matches", 1)
        min_rounds  = card.get("min_rounds", 24)
        min_picks   = card.get("min_maps", 10)  # for agents

        try:
            if etype == "player":
                if pf.empty:
                    continue
                lb = build_player_leaderboard(
                    pf, metric,
                    min_maps=min_maps,
                    min_matches=min_matches,
                    min_rounds=min_rounds,
                )
                rows = _safe_rows(lb, "player", metric, top_n)
                metrics_dict = PLAYER_METRICS
                fmt_val = format_metric_value(metric, metrics_dict, rows[0]["value"]) if rows else "—"
                subtitle = f"{scope_label} · {region_label} · {fmt_val} best"

            elif etype == "team":
                if tmf.empty:
                    continue
                lb = build_team_leaderboard(
                    tmf, metric,
                    min_maps=min_maps,
                    min_matches=min_matches,
                )
                rows = _safe_rows(lb, "team", metric, top_n)
                metrics_dict = TEAM_METRICS
                fmt_val = format_metric_value(metric, metrics_dict, rows[0]["value"]) if rows else "—"
                subtitle = f"{scope_label} · {region_label} · {fmt_val} best"

            elif etype == "agent":
                if pf.empty:
                    continue
                lb = build_agent_leaderboard(pf, metric, min_picks=min_picks)
                rows = _safe_rows(lb, "agent", metric, top_n)
                for r in rows:
                    r["team"] = ""  # agent rows don't have team
                metrics_dict = AGENT_METRICS
                fmt_val = format_metric_value(metric, metrics_dict, rows[0]["value"]) if rows else "—"
                subtitle = f"{scope_label} · {region_label}"

            else:
                continue

            post_id = _persist_post(
                card_type=ctype,
                title=card["title"],
                subtitle=subtitle,
                scope=scope,
                metric_key=metric,
                entity_type=etype,
                rows=rows,
                footer=f"Generated {datetime.now(tz=timezone.utc):%Y-%m-%d %H:%M UTC} · VAL INTEL",
                filter_region=region,
                filter_tier=tier,
                filter_event=event,
            )
            inserted_ids.append(post_id)
            logger.debug(f"[daily_intel] Saved {ctype} post_id={post_id} rows={len(rows)}")

        except Exception as exc:
            logger.warning(f"[daily_intel] Card {ctype} failed: {exc}")
            continue

    logger.info(f"[daily_intel] Generated {len(inserted_ids)} posts")
    return inserted_ids


# ── Read API ──────────────────────────────────────────────────────────────────

def load_daily_posts(
    limit: int = 100,
    card_type: str = "",
    scope: str = "",
    region: str = "",
    entity_type: str = "",
    quality_filter: str = "",   # "ok" / "warn" / "error" / "" (all)
    days_back: int = 14,
) -> pd.DataFrame:
    """
    Load persisted daily intel posts from the database.

    Returns a DataFrame with columns matching daily_intel_posts schema,
    plus `rows` parsed from rows_json.
    """
    initialize_db()
    cutoff = (datetime.now(tz=timezone.utc) - timedelta(days=days_back)).isoformat()

    clauses: list[str] = ["generated_at >= ?"]
    params:  list[Any] = [cutoff]

    if card_type:
        clauses.append("card_type = ?");   params.append(card_type)
    if scope:
        clauses.append("scope = ?");       params.append(scope)
    if region:
        clauses.append("filter_region = ?"); params.append(region)
    if entity_type:
        clauses.append("entity_type = ?"); params.append(entity_type)
    if quality_filter:
        clauses.append("data_quality = ?"); params.append(quality_filter)

    where = " AND ".join(clauses)
    sql = f"""
        SELECT * FROM daily_intel_posts
        WHERE {where}
        ORDER BY generated_at DESC, post_id DESC
        LIMIT ?
    """
    params.append(limit)

    try:
        with db_conn() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        if df.empty:
            return df
        df["rows"] = df["rows_json"].apply(
            lambda s: json.loads(s) if isinstance(s, str) and s else []
        )
        return df
    except Exception as exc:
        logger.error(f"[daily_intel] load_daily_posts failed: {exc}")
        return pd.DataFrame()


def delete_old_posts(keep_days: int = 30) -> int:
    """Delete posts older than keep_days. Returns number of rows deleted."""
    initialize_db()
    cutoff = (datetime.now(tz=timezone.utc) - timedelta(days=keep_days)).isoformat()
    try:
        with db_conn() as conn:
            cur = conn.execute(
                "DELETE FROM daily_intel_posts WHERE generated_at < ?",
                (cutoff,),
            )
        deleted = cur.rowcount
        logger.info(f"[daily_intel] Pruned {deleted} old posts")
        return deleted
    except Exception as exc:
        logger.error(f"[daily_intel] delete_old_posts failed: {exc}")
        return 0


def get_post_summary() -> dict[str, Any]:
    """Return a quick summary dict for display on the home page."""
    initialize_db()
    try:
        with db_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM daily_intel_posts").fetchone()[0]
            latest = conn.execute(
                "SELECT generated_at FROM daily_intel_posts ORDER BY generated_at DESC LIMIT 1"
            ).fetchone()
            today_str = datetime.now(tz=timezone.utc).date().isoformat()
            today_count = conn.execute(
                "SELECT COUNT(*) FROM daily_intel_posts WHERE generated_at >= ?",
                (today_str,),
            ).fetchone()[0]
        return {
            "total":       int(total),
            "today":       int(today_count),
            "latest_at":   latest[0] if latest else None,
        }
    except Exception:
        return {"total": 0, "today": 0, "latest_at": None}
