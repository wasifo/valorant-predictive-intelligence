"""
SQLite schema and connection helpers.
"""
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import config

_schema_lock = threading.Lock()
_schema_initialized = False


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
    global _schema_initialized
    if _schema_initialized:
        return

    with _schema_lock:
        if _schema_initialized:
            return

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
                rating       REAL,
                acs          REAL,
                kills        INTEGER,
                deaths       INTEGER,
                assists      INTEGER,
                plus_minus   INTEGER,
                kd_ratio     REAL,
                adr          REAL,
                kast         REAL,
                headshot_pct REAL,
                first_kills  INTEGER,
                first_deaths INTEGER
            );

            CREATE TABLE IF NOT EXISTS map_rounds (
                round_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                map_id            INTEGER NOT NULL REFERENCES maps(map_id),
                round_number      INTEGER NOT NULL,
                winning_team_id   TEXT REFERENCES teams(team_id),
                winning_side      TEXT,
                win_type          TEXT,
                score_a_after     INTEGER,
                score_b_after     INTEGER,
                UNIQUE(map_id, round_number)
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

            CREATE TABLE IF NOT EXISTS training_runs (
                run_id               INTEGER PRIMARY KEY AUTOINCREMENT,
                run_type             TEXT NOT NULL DEFAULT 'train',
                created_at           TEXT NOT NULL,
                selected_model       TEXT,
                training_rows        INTEGER,
                holdout_rows         INTEGER,
                feature_count        INTEGER,
                cv_log_loss          REAL,
                cv_accuracy          REAL,
                cv_brier             REAL,
                holdout_log_loss     REAL,
                holdout_accuracy     REAL,
                holdout_brier        REAL,
                holdout_roc_auc      REAL,
                calibration_error    REAL,
                calibration_mean_pred REAL,
                calibration_mean_actual REAL,
                metrics_json         TEXT
            );

            -- ── Daily Intel Posts ─────────────────────────────────────────────
            -- Persists auto-generated stat cards so they can be browsed,
            -- reloaded, and audited without re-running the generator.

            CREATE TABLE IF NOT EXISTS daily_intel_posts (
                post_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                generated_at     TEXT NOT NULL,         -- ISO-8601 UTC
                card_type        TEXT NOT NULL,         -- e.g. top_rating, top_kast
                title            TEXT NOT NULL,
                subtitle         TEXT,
                scope            TEXT,                  -- e.g. last_7_days, last_30_days
                scope_label      TEXT,                  -- human-readable scope label
                metric_key       TEXT,
                entity_type      TEXT,                  -- player / team / agent / map
                filter_region    TEXT,
                filter_tier      TEXT,
                filter_event     TEXT,
                rows_json        TEXT,                  -- JSON array of top rows
                footer           TEXT,
                data_quality     TEXT,                  -- ok / warn / error
                data_quality_note TEXT,
                n_entities       INTEGER DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_daily_intel_generated_at ON daily_intel_posts(generated_at);
            CREATE INDEX IF NOT EXISTS idx_daily_intel_card_type     ON daily_intel_posts(card_type);

            -- ── Indices ───────────────────────────────────────────────────────

            CREATE INDEX IF NOT EXISTS idx_matches_date      ON matches(date);
            CREATE INDEX IF NOT EXISTS idx_matches_team_a    ON matches(team_a_id);
            CREATE INDEX IF NOT EXISTS idx_matches_team_b    ON matches(team_b_id);
            CREATE INDEX IF NOT EXISTS idx_elo_team_map_date ON elo_ratings(team_id, map_name, date);
            CREATE INDEX IF NOT EXISTS idx_maps_match        ON maps(match_id);
            CREATE INDEX IF NOT EXISTS idx_maps_match_number ON maps(match_id, map_number);
            CREATE INDEX IF NOT EXISTS idx_pms_map           ON player_map_stats(map_id);
            CREATE INDEX IF NOT EXISTS idx_pms_player        ON player_map_stats(player_id);
            CREATE INDEX IF NOT EXISTS idx_map_rounds_map    ON map_rounds(map_id);
            CREATE INDEX IF NOT EXISTS idx_map_rounds_team   ON map_rounds(winning_team_id);
            CREATE INDEX IF NOT EXISTS idx_training_runs_created_at ON training_runs(created_at);
            """)
            _ensure_column(conn, "matches", "event_name", "TEXT")
            _ensure_column(conn, "matches", "stage_name", "TEXT")
            _ensure_column(conn, "matches", "event_tier", "TEXT")
            _ensure_column(conn, "matches", "event_region", "TEXT")
            _ensure_column(conn, "player_map_stats", "rating", "REAL")
            _ensure_column(conn, "player_map_stats", "plus_minus", "INTEGER")
            _ensure_column(conn, "player_map_stats", "headshot_pct", "REAL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_matches_event_region ON matches(event_region)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_matches_event_tier ON matches(event_tier)")
        _schema_initialized = True


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
    existing = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column in existing:
        return
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
