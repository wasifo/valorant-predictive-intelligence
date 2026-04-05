"""
Feature engineering pipeline.

build_feature_matrix() returns a pandas DataFrame where each row is one
completed match with features for both teams + the binary label (1 = team_a won).

Features per team (prefixed _a / _b):
  - elo_overall
  - elo_map_{map_name}  (most-played map for that matchup, or average)
  - win_rate_last_{n}   for n in config.RECENT_N
  - round_diff_last_{n}
  - avg_acs, avg_kd, avg_adr, avg_kast  (current roster stats)
  - roster_stability    (fraction of current roster who played last match)
  - days_since_last_match

Plus match-level features:
  - elo_diff            (elo_a - elo_b)
  - stage_encoded
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.database import db_conn
from src.match_metadata import ensure_match_metadata


# ── feature column selection ──────────────────────────────────────────────────
# Columns that are metadata / labels — excluded from the model input matrix.
EXCLUDE_COLS = {
    "match_id",
    "date",
    "event",
    "event_name",
    "event_tier",
    "event_region",
    "stage",
    "stage_name",
    "team_a_id",
    "team_b_id",
    "label",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return only the feature columns (everything except metadata + label)."""
    return [c for c in df.columns if c not in EXCLUDE_COLS]


# ── public API ────────────────────────────────────────────────────────────────

def build_feature_matrix(save: bool = True) -> pd.DataFrame:
    """
    Builds the full feature matrix from the DB.
    If save=True, persists as features/features.parquet.
    """
    ensure_match_metadata(backfill_missing_only=True)

    with db_conn() as conn:
        matches   = _load_matches(conn)
        elo_snap  = _load_elo_snapshots(conn)
        map_stats = _load_map_stats(conn)
        pms       = _load_player_stats(conn)
        rosters   = _load_rosters(conn)

    if matches.empty:
        print("[features] No match data in DB yet.")
        return pd.DataFrame()

    rows = []
    for _, match in matches.iterrows():
        row = _build_row(match, matches, elo_snap, map_stats, pms, rosters)
        rows.append(row)

    df = pd.DataFrame(rows).dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    if save:
        out = Path(config.FEATURES_DIR) / "features.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        print(f"[features] Saved {len(df)} rows → {out}")

    return df


def load_feature_matrix() -> pd.DataFrame:
    path = Path(config.FEATURES_DIR) / "features.parquet"
    if not path.exists():
        raise FileNotFoundError("Feature matrix not found. Run build_feature_matrix() first.")
    return pd.read_parquet(path)


# ── loaders ───────────────────────────────────────────────────────────────────

def _load_matches(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT match_id, date, event, stage, bo_type,
               COALESCE(NULLIF(event_name, ''), event) AS event_name,
               COALESCE(NULLIF(stage_name, ''), stage) AS stage_name,
               COALESCE(event_tier, '') AS event_tier,
               COALESCE(event_region, '') AS event_region,
               team_a_id, team_b_id, team_a_score, team_b_score, winner_id
        FROM   matches
        WHERE  winner_id IS NOT NULL
        ORDER  BY date ASC
        """,
        conn,
    )


def _load_elo_snapshots(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT team_id, date, elo, map_name FROM elo_ratings ORDER BY date ASC",
        conn,
    )


def _load_map_stats(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT m.match_id, m.map_name, m.winner_id,
               ma.team_a_id, ma.team_b_id, ma.date
        FROM   maps m
        JOIN   matches ma USING (match_id)
        WHERE  m.winner_id IS NOT NULL
        ORDER  BY ma.date ASC
        """,
        conn,
    )


def _load_player_stats(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT pms.map_id, pms.player_id, pms.team_id,
               pms.acs, pms.kd_ratio, pms.adr, pms.kast,
               m.match_id, ma.date
        FROM   player_map_stats pms
        JOIN   maps m         USING (map_id)
        JOIN   matches ma     USING (match_id)
        ORDER  BY ma.date ASC
        """,
        conn,
    )


def _load_rosters(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT team_id, player_id, start_date, end_date FROM rosters",
        conn,
    )


# ── row builder ───────────────────────────────────────────────────────────────

def _build_row(
    match: pd.Series,
    all_matches: pd.DataFrame,
    elo_snap: pd.DataFrame,
    map_stats: pd.DataFrame,
    pms: pd.DataFrame,
    rosters: pd.DataFrame,
) -> dict:
    mid  = match["match_id"]
    date = match["date"]
    a_id = match["team_a_id"]
    b_id = match["team_b_id"]

    label = 1 if match["winner_id"] == a_id else 0

    # matches before this one (no data leakage)
    past = all_matches[all_matches["date"] < date]

    row: dict = {
        "match_id": mid,
        "date": date,
        "event": match.get("event", ""),
        "event_name": match.get("event_name", ""),
        "event_tier": match.get("event_tier", ""),
        "event_region": match.get("event_region", ""),
        "stage": match.get("stage", ""),
        "stage_name": match.get("stage_name", ""),
        "bo_type": match.get("bo_type", 3),
        "team_a_id": a_id,
        "team_b_id": b_id,
        "label": label,
    }

    # per-team features
    for side, tid in [("a", a_id), ("b", b_id)]:
        row.update(_team_features(tid, date, past, elo_snap, pms, rosters, prefix=f"_{side}"))

    # derived / combined features
    row["elo_diff"]      = row.get("elo_overall_a", 1500) - row.get("elo_overall_b", 1500)
    row["stage_encoded"] = _encode_stage(match.get("stage_name") or match.get("stage", ""))

    return row


# ── team feature extractor ────────────────────────────────────────────────────

def _team_features(
    team_id: str,
    match_date: str,
    past_matches: pd.DataFrame,
    elo_snap: pd.DataFrame,
    pms: pd.DataFrame,
    rosters: pd.DataFrame,
    prefix: str,
) -> dict:
    feats: dict = {}

    # ── Elo (latest snapshot before this match) ──────────────────────────────
    team_elo = elo_snap[
        (elo_snap["team_id"] == team_id)
        & (elo_snap["date"] < match_date)
        & (elo_snap["map_name"] == "overall")
    ]
    feats[f"elo_overall{prefix}"] = (
        float(team_elo.sort_values("date")["elo"].iloc[-1])
        if not team_elo.empty else config.ELO_INITIAL
    )

    # ── rolling win rates & round differentials ──────────────────────────────
    team_past = _team_matches(team_id, past_matches)

    for n in config.RECENT_N:
        recent = team_past.tail(n)
        if recent.empty:
            feats[f"win_rate_last_{n}{prefix}"] = 0.5
            feats[f"round_diff_last_{n}{prefix}"] = 0.0
        else:
            wins = sum(
                1 for _, r in recent.iterrows()
                if r["winner_id"] == team_id
            )
            feats[f"win_rate_last_{n}{prefix}"] = wins / len(recent)

            diffs = []
            for _, r in recent.iterrows():
                if r["team_a_id"] == team_id:
                    diffs.append((r["team_a_score"] or 0) - (r["team_b_score"] or 0))
                else:
                    diffs.append((r["team_b_score"] or 0) - (r["team_a_score"] or 0))
            feats[f"round_diff_last_{n}{prefix}"] = float(np.mean(diffs)) if diffs else 0.0

    # ── days since last match ────────────────────────────────────────────────
    if not team_past.empty:
        last_date = team_past.sort_values("date")["date"].iloc[-1]
        try:
            d1 = datetime.fromisoformat(last_date.split(" ")[0])
            d2 = datetime.fromisoformat(match_date.split(" ")[0])
            feats[f"days_since_last{prefix}"] = max(0, (d2 - d1).days)
        except ValueError:
            feats[f"days_since_last{prefix}"] = 14
    else:
        feats[f"days_since_last{prefix}"] = 30

    # ── average player stats (last 3 matches) ───────────────────────────────
    recent_match_ids = team_past.tail(3)["match_id"].tolist()
    stat_rows = pms[
        (pms["team_id"] == team_id)
        & (pms["match_id"].isin(recent_match_ids))
    ]
    for col in ["acs", "kd_ratio", "adr", "kast"]:
        feats[f"avg_{col}{prefix}"] = (
            float(stat_rows[col].mean()) if not stat_rows.empty and col in stat_rows else np.nan
        )

    # ── matches played (proxy for experience) ───────────────────────────────
    feats[f"matches_played{prefix}"] = len(team_past)

    return feats


def _team_matches(team_id: str, past: pd.DataFrame) -> pd.DataFrame:
    mask = (past["team_a_id"] == team_id) | (past["team_b_id"] == team_id)
    return past[mask].sort_values("date")


def _encode_stage(stage: str) -> int:
    stage_l = stage.lower()
    if any(x in stage_l for x in ("final", "grand")):
        return 4
    if "semi" in stage_l:
        return 3
    if "quarter" in stage_l:
        return 2
    if any(x in stage_l for x in ("playoff", "bracket")):
        return 1
    return 0   # group / swiss / regular
