"""
Alternative CSV-based data loader.

Use this if you have match data in CSV files instead of scraping VLR.gg.

Expected columns for matches CSV:
  match_id, date, event, stage, bo_type,
  team_a, team_b, score_a, score_b

Expected columns for maps CSV:
  match_id, map_number, map_name, team_a_rounds, team_b_rounds

Expected columns for player_stats CSV:
  match_id, map_name, player, team, agent,
  acs, kills, deaths, assists, kast, adr, fk, fd

Usage:
  from src.data_loader import load_from_csv
  load_from_csv(
      matches_csv="data_raw/matches.csv",
      maps_csv="data_raw/maps.csv",           # optional
      stats_csv="data_raw/player_stats.csv",  # optional
  )
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.database import db_conn, initialize_db
from src.ingest import team_id_from_name, player_id_from_handle, _parse_date


def load_from_csv(
    matches_csv: str | Path,
    maps_csv: Optional[str | Path] = None,
    stats_csv: Optional[str | Path] = None,
) -> int:
    """
    Loads structured CSVs into the database.
    Returns number of matches inserted.
    """
    initialize_db()

    matches_df = pd.read_csv(matches_csv)
    maps_df    = pd.read_csv(maps_csv)    if maps_csv    else pd.DataFrame()
    stats_df   = pd.read_csv(stats_csv)   if stats_csv   else pd.DataFrame()

    inserted = 0
    with db_conn() as conn:
        for _, row in matches_df.iterrows():
            mid   = str(row["match_id"])
            a_name = str(row["team_a"])
            b_name = str(row["team_b"])
            a_id   = team_id_from_name(a_name)
            b_id   = team_id_from_name(b_name)
            sa     = int(row.get("score_a", 0) or 0)
            sb     = int(row.get("score_b", 0) or 0)
            winner = a_id if sa > sb else (b_id if sb > sa else None)

            # teams
            for tid, tname in [(a_id, a_name), (b_id, b_name)]:
                conn.execute(
                    "INSERT OR IGNORE INTO teams(team_id, team_name) VALUES(?,?)",
                    (tid, tname),
                )

            exists = conn.execute(
                "SELECT 1 FROM matches WHERE match_id=?", (mid,)
            ).fetchone()
            if exists:
                continue

            conn.execute("""
                INSERT INTO matches
                  (match_id, date, event, stage, bo_type,
                   team_a_id, team_b_id, team_a_score, team_b_score, winner_id)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (
                mid,
                _parse_date(str(row.get("date", ""))),
                str(row.get("event", "")),
                str(row.get("stage", "")),
                int(row.get("bo_type", 3) or 3),
                a_id, b_id, sa, sb, winner,
            ))
            inserted += 1

            # maps for this match
            if not maps_df.empty:
                match_maps = maps_df[maps_df["match_id"].astype(str) == mid]
                for _, mp in match_maps.iterrows():
                    ms_a = int(mp.get("team_a_rounds", 0) or 0)
                    ms_b = int(mp.get("team_b_rounds", 0) or 0)
                    mw   = a_id if ms_a > ms_b else (b_id if ms_b > ms_a else None)
                    conn.execute("""
                        INSERT INTO maps
                          (match_id, map_number, map_name, team_a_rounds, team_b_rounds, winner_id)
                        VALUES (?,?,?,?,?,?)
                    """, (
                        mid,
                        int(mp.get("map_number", 0) or 0),
                        str(mp.get("map_name", "")),
                        ms_a, ms_b, mw,
                    ))

            # player stats
            if not stats_df.empty:
                match_stats = stats_df[stats_df["match_id"].astype(str) == mid]
                for _, st in match_stats.iterrows():
                    handle = str(st.get("player", ""))
                    if not handle:
                        continue
                    pid      = player_id_from_handle(handle)
                    team_raw = str(st.get("team", ""))
                    tid      = team_id_from_name(team_raw) if team_raw else a_id

                    conn.execute(
                        "INSERT OR IGNORE INTO players(player_id, player_handle) VALUES(?,?)",
                        (pid, handle),
                    )

                    map_name = str(st.get("map_name", "all"))
                    map_row = conn.execute(
                        "SELECT map_id FROM maps WHERE match_id=? AND map_name=? LIMIT 1",
                        (mid, map_name),
                    ).fetchone()
                    if not map_row:
                        continue

                    kills   = _safe_int(st.get("kills"))
                    deaths  = _safe_int(st.get("deaths"))
                    kd      = round(kills / deaths, 3) if kills and deaths else None

                    conn.execute("""
                        INSERT INTO player_map_stats
                          (map_id, player_id, team_id, agent, rating, acs, kills, deaths, assists,
                           plus_minus, kd_ratio, adr, kast, headshot_pct, first_kills, first_deaths)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """, (
                        map_row["map_id"], pid, tid,
                        str(st.get("agent", "")),
                        _safe_float(st.get("rating")),
                        _safe_float(st.get("acs")),
                        kills,
                        deaths,
                        _safe_int(st.get("assists")),
                        _safe_int(st.get("plus_minus")),
                        kd,
                        _safe_float(st.get("adr")),
                        _safe_float(st.get("kast")),
                        _safe_float(st.get("headshot_pct")),
                        _safe_int(st.get("fk")),
                        _safe_int(st.get("fd")),
                    ))

    print(f"[data_loader] Inserted {inserted} new matches from CSV.")
    return inserted


def _safe_int(val) -> Optional[int]:
    try:
        return int(float(str(val).strip()))
    except (ValueError, TypeError):
        return None


def _safe_float(val) -> Optional[float]:
    try:
        return float(str(val).strip().replace("%", ""))
    except (ValueError, TypeError):
        return None
