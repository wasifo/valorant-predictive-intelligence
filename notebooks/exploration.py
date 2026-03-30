"""
Exploratory analysis script.

Run with:  python notebooks/exploration.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

import config
from src.database import db_conn
from src.elo import get_current_elo
from src.features import load_feature_matrix


# ── DB summary ────────────────────────────────────────────────────────────────

def db_summary():
    print("\n=== DATABASE SUMMARY ===")
    with db_conn() as conn:
        for table in ["teams", "players", "matches", "maps", "player_map_stats", "elo_ratings"]:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:<22} {n:>6} rows")


# ── Elo distribution ──────────────────────────────────────────────────────────

def elo_distribution():
    df = get_current_elo("overall")
    if df.empty:
        print("\nNo Elo data yet.")
        return

    print(f"\n=== ELO LEADERBOARD (top 20) ===")
    for i, row in df.head(20).iterrows():
        bar = "█" * max(0, int((row["elo"] - 1300) / 20))
        print(f"  {i+1:>3}. {row['team_name']:<28} {row['elo']:>7.1f}  {bar}")

    print(f"\n  Mean  : {df['elo'].mean():.1f}")
    print(f"  Std   : {df['elo'].std():.1f}")
    print(f"  Max   : {df['elo'].max():.1f}  ({df.loc[df['elo'].idxmax(), 'team_name']})")
    print(f"  Min   : {df['elo'].min():.1f}  ({df.loc[df['elo'].idxmin(), 'team_name']})")


# ── Match statistics ──────────────────────────────────────────────────────────

def match_stats():
    with db_conn() as conn:
        df = pd.read_sql_query(
            """
            SELECT date, event, team_a_score, team_b_score, bo_type
            FROM   matches
            WHERE  winner_id IS NOT NULL
            ORDER  BY date DESC
            """,
            conn,
        )
    if df.empty:
        print("\nNo match data yet.")
        return

    print(f"\n=== MATCH STATISTICS ===")
    print(f"  Total matches : {len(df)}")
    print(f"  Date range    : {df['date'].min()[:10]} → {df['date'].max()[:10]}")
    print(f"\n  BO distribution:")
    for bo, count in df["bo_type"].value_counts().sort_index().items():
        print(f"    BO{bo}: {count}")

    print(f"\n  Top 10 events:")
    for event, count in df["event"].value_counts().head(10).items():
        print(f"    {count:>4}  {event}")


# ── Feature matrix overview ───────────────────────────────────────────────────

def feature_overview():
    try:
        df = load_feature_matrix()
    except FileNotFoundError:
        print("\nFeature matrix not found. Run `python run_pipeline.py features` first.")
        return

    print(f"\n=== FEATURE MATRIX ===")
    print(f"  Rows     : {len(df)}")
    print(f"  Columns  : {df.shape[1]}")
    print(f"  Label=1  : {df['label'].mean()*100:.1f}%  (team_a wins)")
    print(f"\n  Missing values per column:")
    missing = df.isnull().sum()
    for col, n in missing[missing > 0].items():
        print(f"    {col:<35} {n}")

    print(f"\n  Sample rows:")
    show_cols = ["date", "team_a_id", "team_b_id", "elo_diff",
                 "win_rate_last_5_a", "win_rate_last_5_b", "label"]
    show_cols = [c for c in show_cols if c in df.columns]
    print(df[show_cols].tail(5).to_string(index=False))


# ── Map performance ───────────────────────────────────────────────────────────

def map_performance(team_name: str):
    from src.ingest import team_id_from_name
    team_id = team_id_from_name(team_name)

    with db_conn() as conn:
        df = pd.read_sql_query(
            """
            SELECT m.map_name,
                   COUNT(*)                                           AS games,
                   SUM(CASE WHEN m.winner_id = ?  THEN 1 ELSE 0 END) AS wins
            FROM   maps m
            JOIN   matches ma USING (match_id)
            WHERE  ma.team_a_id = ? OR ma.team_b_id = ?
              AND  m.map_name != ''
            GROUP  BY m.map_name
            ORDER  BY games DESC
            """,
            conn, params=(team_id, team_id, team_id),
        )

    if df.empty:
        print(f"\nNo map data for '{team_name}'.")
        return

    df["win_rate"] = df["wins"] / df["games"]
    print(f"\n=== MAP PERFORMANCE: {team_name} ===")
    print(df.to_string(index=False))


# ── Head-to-head ──────────────────────────────────────────────────────────────

def head_to_head(team_a: str, team_b: str):
    from src.ingest import team_id_from_name
    a_id = team_id_from_name(team_a)
    b_id = team_id_from_name(team_b)

    with db_conn() as conn:
        df = pd.read_sql_query(
            """
            SELECT date, event, team_a_score, team_b_score, winner_id
            FROM   matches
            WHERE  (team_a_id=? AND team_b_id=?)
                OR (team_a_id=? AND team_b_id=?)
            ORDER  BY date DESC
            """,
            conn, params=(a_id, b_id, b_id, a_id),
        )

    if df.empty:
        print(f"\nNo head-to-head data for {team_a} vs {team_b}.")
        return

    a_wins = sum(1 for _, r in df.iterrows() if r["winner_id"] == a_id)
    b_wins = sum(1 for _, r in df.iterrows() if r["winner_id"] == b_id)

    print(f"\n=== HEAD-TO-HEAD: {team_a} vs {team_b} ===")
    print(f"  {team_a}: {a_wins} wins   |   {team_b}: {b_wins} wins")
    print(f"\n  Recent matches:")
    print(df.head(10).to_string(index=False))


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    db_summary()
    elo_distribution()
    match_stats()
    feature_overview()

    # Uncomment to explore specific teams:
    # map_performance("Sentinels")
    # head_to_head("NRG", "Cloud9")
