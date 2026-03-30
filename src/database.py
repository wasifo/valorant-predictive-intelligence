"""
SQLite schema and connection helpers.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import config


def get_connection() -> sqlite3.Connection:
    db_path = Path(config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def db_conn():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_db() -> None:
    """Create all tables and indices if they don't already exist."""
    with db_conn() as conn:
        conn.executescript("""
        -- ── Core dimension tables ─────────────────────────────────────────

        CREATE TABLE IF NOT EXISTS teams (
            team_id     TEXT PRIMARY KEY,
            team_name   TEXT NOT NULL,
            abbreviation TEXT,
            region      TEXT,
            vlr_url     TEXT
        );

        CREATE TABLE IF NOT EXISTS players (
            player_id     TEXT PRIMARY KEY,
            player_handle TEXT NOT NULL,
            real_name     TEXT,
            country       TEXT,
            vlr_url       TEXT
        );

        -- ── Roster history ────────────────────────────────────────────────

        CREATE TABLE IF NOT EXISTS rosters (
            roster_id  INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id    TEXT NOT NULL REFERENCES teams(team_id),
            player_id  TEXT NOT NULL REFERENCES players(player_id),
            role       TEXT,
            start_date TEXT,
            end_date   TEXT,
            UNIQUE(team_id, player_id, start_date)
        );

        -- ── Match-level results ───────────────────────────────────────────

        CREATE TABLE IF NOT EXISTS matches (
            match_id     TEXT PRIMARY KEY,
            date         TEXT,                    -- ISO-8601 UTC
            event        TEXT,
            event_id     TEXT,
            stage        TEXT,
            bo_type      INTEGER,
            team_a_id    TEXT REFERENCES teams(team_id),
            team_b_id    TEXT REFERENCES teams(team_id),
            team_a_score INTEGER,
            team_b_score INTEGER,
            winner_id    TEXT REFERENCES teams(team_id),
            vlr_url      TEXT
        );

        -- ── Map-level results ─────────────────────────────────────────────

        CREATE TABLE IF NOT EXISTS maps (
            map_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id     TEXT NOT NULL REFERENCES matches(match_id),
            map_number   INTEGER,
            map_name     TEXT,
            team_a_rounds INTEGER,
            team_b_rounds INTEGER,
            winner_id    TEXT REFERENCES teams(team_id)
        );

        -- ── Per-player per-map stats ──────────────────────────────────────

        CREATE TABLE IF NOT EXISTS player_map_stats (
            stat_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            map_id       INTEGER NOT NULL REFERENCES maps(map_id),
            player_id    TEXT NOT NULL REFERENCES players(player_id),
            team_id      TEXT NOT NULL REFERENCES teams(team_id),
            agent        TEXT,
            acs          REAL,
            kills        INTEGER,
            deaths       INTEGER,
            assists      INTEGER,
            kd_ratio     REAL,
            adr          REAL,
            kast         REAL,
            first_kills  INTEGER,
            first_deaths INTEGER
        );

        -- ── Elo snapshots ─────────────────────────────────────────────────
        -- One row per team per date per context (overall or per-map).

        CREATE TABLE IF NOT EXISTS elo_ratings (
            elo_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id   TEXT NOT NULL REFERENCES teams(team_id),
            date      TEXT NOT NULL,
            elo       REAL NOT NULL,
            map_name  TEXT DEFAULT 'overall',
            UNIQUE(team_id, date, map_name)
        );

        -- ── Indices ───────────────────────────────────────────────────────

        CREATE INDEX IF NOT EXISTS idx_matches_date      ON matches(date);
        CREATE INDEX IF NOT EXISTS idx_matches_team_a    ON matches(team_a_id);
        CREATE INDEX IF NOT EXISTS idx_matches_team_b    ON matches(team_b_id);
        CREATE INDEX IF NOT EXISTS idx_elo_team_map_date ON elo_ratings(team_id, map_name, date);
        CREATE INDEX IF NOT EXISTS idx_maps_match        ON maps(match_id);
        CREATE INDEX IF NOT EXISTS idx_pms_map           ON player_map_stats(map_id);
        CREATE INDEX IF NOT EXISTS idx_pms_player        ON player_map_stats(player_id);
        """)
    print("[db] Schema initialized.")
