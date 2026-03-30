"""
Elo rating computation.

Processes matches in chronological order and writes per-team Elo snapshots
into the elo_ratings table.

IDEMPOTENT: each call to compute_overall_elo() or compute_map_elo() first
deletes only the rows it is about to rewrite (scoped by map_name), then
inserts fresh values.  Calling both functions in sequence is safe — they
do not clobber each other's data.

Two contexts:
  - overall Elo  (map_name = 'overall')
  - per-map Elo  (map_name = e.g. 'Ascent')
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

import config
from src.database import db_conn


# ── core Elo math ─────────────────────────────────────────────────────────────

def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def update_elo(ra: float, rb: float, result_a: float, k: float) -> tuple[float, float]:
    """
    result_a: 1.0 = A wins, 0.0 = B wins
    Returns (new_ra, new_rb).
    """
    ea = expected_score(ra, rb)
    new_ra = ra + k * (result_a - ea)
    new_rb = rb + k * ((1 - result_a) - (1 - ea))
    return new_ra, new_rb


# ── overall Elo ───────────────────────────────────────────────────────────────

def compute_overall_elo(k: float = config.ELO_K_FACTOR) -> pd.DataFrame:
    """
    Iterates all matches in chronological order and updates the 'overall'
    Elo ratings.  Only rows with map_name='overall' are deleted before writing.
    """
    with db_conn() as conn:
        matches = pd.read_sql_query(
            """
            SELECT match_id, date, team_a_id, team_b_id, winner_id
            FROM   matches
            WHERE  winner_id IS NOT NULL
            ORDER  BY date ASC
            """,
            conn,
        )
        if matches.empty:
            print("[elo] No matches found.")
            return pd.DataFrame()

        ratings: dict[str, float] = defaultdict(lambda: config.ELO_INITIAL)
        records = []

        for _, row in matches.iterrows():
            a, b   = row["team_a_id"], row["team_b_id"]
            winner = row["winner_id"]
            result_a = 1.0 if winner == a else 0.0

            ra, rb = update_elo(ratings[a], ratings[b], result_a, k)
            ratings[a] = ra
            ratings[b] = rb

            dt = row["date"]
            records.append(dict(team_id=a, date=dt, elo=round(ra, 2), map_name="overall"))
            records.append(dict(team_id=b, date=dt, elo=round(rb, 2), map_name="overall"))

        df = pd.DataFrame(records)
        # When a team plays multiple matches on the same calendar date, keep only
        # the last Elo snapshot (chronological order was preserved above).
        df = df.drop_duplicates(subset=["team_id", "date", "map_name"], keep="last")
        # Delete only 'overall' rows — preserves per-map Elo written separately
        conn.execute("DELETE FROM elo_ratings WHERE map_name = 'overall'")
        df.to_sql("elo_ratings", conn, if_exists="append", index=False,
                  method="multi", chunksize=500)

    print(f"[elo] Overall Elo computed for {len(df)} team-match records.")
    return df


# ── per-map Elo ───────────────────────────────────────────────────────────────

def compute_map_elo(k: float = config.ELO_MAP_K_FACTOR) -> pd.DataFrame:
    """
    Computes separate Elo ratings per map.
    Only deletes rows where map_name != 'overall' before writing, so
    overall Elo is never touched.
    """
    with db_conn() as conn:
        maps_df = pd.read_sql_query(
            """
            SELECT m.map_id, m.match_id, m.map_name, m.winner_id,
                   ma.date, ma.team_a_id, ma.team_b_id
            FROM   maps  m
            JOIN   matches ma USING (match_id)
            WHERE  m.winner_id IS NOT NULL
              AND  m.map_name NOT IN ('', 'TBD')
            ORDER  BY ma.date ASC
            """,
            conn,
        )
        if maps_df.empty:
            print("[elo] No map data found.")
            return pd.DataFrame()

        ratings: dict[tuple, float] = defaultdict(lambda: config.ELO_INITIAL)
        records = []

        for _, row in maps_df.iterrows():
            mn   = row["map_name"]
            a, b = row["team_a_id"], row["team_b_id"]
            result_a = 1.0 if row["winner_id"] == a else 0.0

            ra, rb = update_elo(ratings[(a, mn)], ratings[(b, mn)], result_a, k)
            ratings[(a, mn)] = ra
            ratings[(b, mn)] = rb

            dt = row["date"]
            records.append(dict(team_id=a, date=dt, elo=round(ra, 2), map_name=mn))
            records.append(dict(team_id=b, date=dt, elo=round(rb, 2), map_name=mn))

        df = pd.DataFrame(records)
        # Keep last snapshot per (team, date, map) to avoid UNIQUE constraint
        # violations when a team plays twice on the same calendar date.
        df = df.drop_duplicates(subset=["team_id", "date", "map_name"], keep="last")
        # Delete only per-map rows — preserves overall Elo
        conn.execute("DELETE FROM elo_ratings WHERE map_name != 'overall'")
        df.to_sql("elo_ratings", conn, if_exists="append", index=False,
                  method="multi", chunksize=500)

    print(f"[elo] Map Elo computed for {len(df)} team-map-match records.")
    return df


# ── queries ───────────────────────────────────────────────────────────────────

def get_current_elo(map_name: str = "overall") -> pd.DataFrame:
    """Returns the latest Elo rating for every team in the given context."""
    with db_conn() as conn:
        df = pd.read_sql_query(
            """
            SELECT  e.team_id, t.team_name, e.elo, e.date
            FROM    elo_ratings e
            JOIN    teams t USING (team_id)
            WHERE   e.map_name = ?
              AND   e.date = (
                        SELECT MAX(e2.date)
                        FROM   elo_ratings e2
                        WHERE  e2.team_id  = e.team_id
                          AND  e2.map_name = e.map_name
                    )
            ORDER   BY e.elo DESC
            """,
            conn,
            params=(map_name,),
        )
    return df


def win_probability_from_elo(elo_a: float, elo_b: float) -> float:
    """P(A wins) given current Elo ratings."""
    return expected_score(elo_a, elo_b)
