"""
Data ingestion: scrapes VLR.gg and writes structured data into the SQLite DB.

Usage
-----
from src.ingest import Ingestor
ing = Ingestor()
ing.ingest_event("2095")           # full VCT event by event_id
ing.ingest_recent_pages(n=10)      # last N pages of completed matches
ing.ingest_match("123456")         # single match by id
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Optional

from tqdm import tqdm

import config
from src.database import db_conn, initialize_db
from src.match_metadata import normalize_match_metadata
from src.scraper import VLRScraper


# ── name normalization ────────────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """Lowercase + strip accents + collapse whitespace."""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_name = nfkd.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_name).strip().lower()


def team_id_from_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", normalize_name(name)).strip("_")


def player_id_from_handle(handle: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", normalize_name(handle)).strip("_")


# ── ingestor ──────────────────────────────────────────────────────────────────

class Ingestor:
    def __init__(self):
        initialize_db()
        self.scraper = VLRScraper()

    # ── public entry points ───────────────────────────────────────────────────

    def ingest_event(self, event_id: str) -> int:
        """Scrape every match in a VCT event. Returns number of new matches inserted."""
        print(f"[ingest] Fetching match stubs for event {event_id}…")
        stubs = self.scraper.get_event_match_stubs(event_id)
        return self._process_stubs(stubs, event_id=event_id)

    def ingest_recent_pages(self, n: int = 10) -> int:
        """Scrape the N most recent pages of completed matches."""
        stubs = []
        for page in range(1, n + 1):
            page_stubs = self.scraper.get_completed_match_stubs(page)
            if not page_stubs:
                break
            stubs.extend(page_stubs)
        return self._process_stubs(stubs)

    def ingest_match(self, match_id: str, url: Optional[str] = None) -> bool:
        """Ingest a single match. Returns True if it was newly inserted."""
        if self._match_exists(match_id):
            return False
        detail = self.scraper.get_match_detail(match_id, url=url)
        if detail:
            self._store_match_detail(detail, replace_existing=False)
            return True
        return False

    def refresh_match(self, match_id: str, url: Optional[str] = None) -> bool:
        """Re-parse and replace stored stats for a single match."""
        detail = self.scraper.get_match_detail(match_id, url=url)
        if not detail:
            return False
        self._store_match_detail(detail, replace_existing=True)
        return True

    def cleanup_orphaned_stats(self) -> dict:
        with db_conn() as conn:
            orphan_player_rows = conn.execute(
                """
                SELECT COUNT(*)
                FROM player_map_stats
                WHERE map_id NOT IN (SELECT map_id FROM maps)
                """
            ).fetchone()[0]
            orphan_round_rows = conn.execute(
                """
                SELECT COUNT(*)
                FROM map_rounds
                WHERE map_id NOT IN (SELECT map_id FROM maps)
                """
            ).fetchone()[0]

            conn.execute(
                "DELETE FROM player_map_stats WHERE map_id NOT IN (SELECT map_id FROM maps)"
            )
            conn.execute(
                "DELETE FROM map_rounds WHERE map_id NOT IN (SELECT map_id FROM maps)"
            )

        return {
            "player_map_stats": int(orphan_player_rows or 0),
            "map_rounds": int(orphan_round_rows or 0),
        }

    def refresh_completed_stats(self, limit: Optional[int] = None) -> dict:
        """Rebuild map/player/round stats for completed matches using cached match pages."""
        with db_conn() as conn:
            rows = conn.execute(
                """
                SELECT match_id, vlr_url
                FROM matches
                WHERE winner_id IS NOT NULL
                ORDER BY date DESC
                """
            ).fetchall()

        if limit is not None:
            rows = rows[: max(int(limit), 0)]

        refreshed = 0
        failed = 0
        for row in tqdm(rows, desc="Refreshing match stats"):
            if self.refresh_match(str(row["match_id"]), url=row["vlr_url"]):
                refreshed += 1
            else:
                failed += 1

        cleanup = self.cleanup_orphaned_stats()
        print(
            f"[ingest] Refreshed stats for {refreshed} match(es); {failed} failed; "
            f"removed {cleanup.get('player_map_stats', 0)} orphan player rows and "
            f"{cleanup.get('map_rounds', 0)} orphan round rows."
        )
        return {"refreshed": refreshed, "failed": failed, **cleanup}

    # ── internal helpers ──────────────────────────────────────────────────────

    def _process_stubs(self, stubs: list[dict], event_id: str = "") -> int:
        new_count = 0
        for stub in tqdm(stubs, desc="Ingesting matches"):
            mid = stub["match_id"]
            if self._match_exists(mid):
                continue
            detail = self.scraper.get_match_detail(mid, url=stub.get("url"))
            if not detail:
                continue
            # Fill in event_id from stub if not parsed from detail page
            if event_id and not detail.get("event_id"):
                detail["event_id"] = event_id
            self._store_match_detail(detail, replace_existing=False)
            new_count += 1
        print(f"[ingest] {new_count} new matches stored.")
        return new_count

    def _match_exists(self, match_id: str) -> bool:
        with db_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM matches WHERE match_id=?", (match_id,)
            ).fetchone()
        return row is not None

    def _store_match_detail(self, d: dict, *, replace_existing: bool) -> None:
        team_a_name = d.get("team_a", "")
        team_b_name = d.get("team_b", "")
        if not team_a_name or not team_b_name:
            return

        team_a_id = team_id_from_name(team_a_name)
        team_b_id = team_id_from_name(team_b_name)

        score_a = d.get("score_a") or 0
        score_b = d.get("score_b") or 0
        winner_id = team_a_id if score_a > score_b else (team_b_id if score_b > score_a else None)
        metadata = normalize_match_metadata(
            event=d.get("event", ""),
            stage=d.get("stage", ""),
            vlr_url=d.get("url", ""),
        )

        with db_conn() as conn:
            # upsert teams
            for tid, tname in [(team_a_id, team_a_name), (team_b_id, team_b_name)]:
                conn.execute(
                    """
                    INSERT INTO teams(team_id, team_name)
                    VALUES(?, ?)
                    ON CONFLICT(team_id) DO UPDATE SET
                        team_name = excluded.team_name
                    """,
                    (tid, tname),
                )

            # upsert match
            conn.execute("""
                INSERT INTO matches
                  (match_id, date, event, event_id, stage, bo_type,
                   team_a_id, team_b_id, team_a_score, team_b_score, winner_id, vlr_url,
                   event_name, stage_name, event_tier, event_region)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(match_id) DO UPDATE SET
                    date = excluded.date,
                    event = excluded.event,
                    event_id = excluded.event_id,
                    stage = excluded.stage,
                    bo_type = excluded.bo_type,
                    team_a_id = excluded.team_a_id,
                    team_b_id = excluded.team_b_id,
                    team_a_score = excluded.team_a_score,
                    team_b_score = excluded.team_b_score,
                    winner_id = excluded.winner_id,
                    vlr_url = excluded.vlr_url,
                    event_name = COALESCE(NULLIF(excluded.event_name, ''), matches.event_name),
                    stage_name = COALESCE(NULLIF(excluded.stage_name, ''), matches.stage_name),
                    event_tier = COALESCE(NULLIF(excluded.event_tier, ''), matches.event_tier),
                    event_region = COALESCE(NULLIF(excluded.event_region, ''), matches.event_region)
            """, (
                d["match_id"],
                _parse_date(d.get("date", "")),
                d.get("event", ""),
                d.get("event_id", ""),
                d.get("stage", ""),
                d.get("bo_type"),
                team_a_id, team_b_id,
                score_a, score_b,
                winner_id,
                d.get("url", ""),
                metadata["event_name"],
                metadata["stage_name"],
                metadata["event_tier"],
                metadata["event_region"],
            ))

            if replace_existing:
                map_rows = conn.execute(
                    "SELECT map_id FROM maps WHERE match_id=?",
                    (d["match_id"],),
                ).fetchall()
                map_ids = [row["map_id"] for row in map_rows]
                if map_ids:
                    placeholders = ",".join("?" for _ in map_ids)
                    conn.execute(
                        f"DELETE FROM map_rounds WHERE map_id IN ({placeholders})",
                        map_ids,
                    )
                    conn.execute(
                        f"DELETE FROM player_map_stats WHERE map_id IN ({placeholders})",
                        map_ids,
                    )
                conn.execute("DELETE FROM maps WHERE match_id=?", (d["match_id"],))

            # insert maps
            map_ids_by_number: dict[int, int] = {}
            map_ids_by_name: dict[str, int] = {}
            for mp in d.get("maps", []):
                map_name = mp.get("map_name", "")
                ms_a = mp.get("score_a") or 0
                ms_b = mp.get("score_b") or 0
                map_winner = team_a_id if ms_a > ms_b else (team_b_id if ms_b > ms_a else None)

                cur = conn.execute("""
                    INSERT INTO maps
                      (match_id, map_number, map_name, team_a_rounds, team_b_rounds, winner_id)
                    VALUES (?,?,?,?,?,?)
                """, (
                    d["match_id"],
                    mp.get("map_number"),
                    map_name,
                    ms_a, ms_b,
                    map_winner,
                ))
                map_id = int(cur.lastrowid)
                map_number = mp.get("map_number")
                if map_number is not None:
                    map_ids_by_number[int(map_number)] = map_id
                if map_name:
                    map_ids_by_name[str(map_name).strip().lower()] = map_id

            # insert player stats
            for stat in d.get("player_stats", []):
                handle = stat.get("player", "")
                if not handle:
                    continue
                pid = player_id_from_handle(handle)

                conn.execute(
                    """
                    INSERT INTO players(player_id, player_handle, country)
                    VALUES (?, ?, NULLIF(?, ''))
                    ON CONFLICT(player_id) DO UPDATE SET
                        player_handle = excluded.player_handle,
                        country = COALESCE(NULLIF(excluded.country, ''), players.country)
                    """,
                    (pid, handle, stat.get("country", "")),
                )

                # Resolve team from label (best-effort)
                label = stat.get("team_label", "")
                team_id = _resolve_team(label, team_a_id, team_a_name, team_b_id, team_b_name)

                map_id = None
                if stat.get("map_number") is not None:
                    map_id = map_ids_by_number.get(int(stat["map_number"]))
                if map_id is None:
                    map_id = map_ids_by_name.get(str(stat.get("map_name", "")).strip().lower())
                if map_id is None:
                    continue

                conn.execute("""
                    INSERT INTO player_map_stats
                      (map_id, player_id, team_id, agent, rating, acs, kills, deaths, assists,
                       plus_minus, kd_ratio, adr, kast, headshot_pct, first_kills, first_deaths)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    map_id, pid, team_id,
                    stat.get("agent"),
                    stat.get("rating"),
                    stat.get("acs"),
                    stat.get("kills"),
                    stat.get("deaths"),
                    stat.get("assists"),
                    stat.get("plus_minus"),
                    stat.get("kd_ratio"),
                    stat.get("adr"),
                    stat.get("kast"),
                    stat.get("headshot_pct"),
                    stat.get("fk"),
                    stat.get("fd"),
                ))

            for round_info in d.get("map_rounds", []):
                map_id = None
                if round_info.get("map_number") is not None:
                    map_id = map_ids_by_number.get(int(round_info["map_number"]))
                if map_id is None:
                    map_id = map_ids_by_name.get(str(round_info.get("map_name", "")).strip().lower())
                if map_id is None:
                    continue

                winning_team_side = str(round_info.get("winning_team_side", "")).strip().lower()
                winning_team_id = (
                    team_a_id if winning_team_side == "a"
                    else team_b_id if winning_team_side == "b"
                    else None
                )

                conn.execute(
                    """
                    INSERT OR REPLACE INTO map_rounds
                      (map_id, round_number, winning_team_id, winning_side, win_type,
                       score_a_after, score_b_after)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        map_id,
                        round_info.get("round_number"),
                        winning_team_id,
                        round_info.get("winning_side"),
                        round_info.get("win_type"),
                        round_info.get("score_a_after"),
                        round_info.get("score_b_after"),
                    ),
                )


# ── utility ───────────────────────────────────────────────────────────────────

def _parse_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    # VLR timestamps look like "2024-03-15 18:00:00" or Unix ms
    try:
        if raw.isdigit():
            return datetime.utcfromtimestamp(int(raw) / 1000).strftime("%Y-%m-%d %H:%M:%S")
        return datetime.fromisoformat(raw.replace("T", " ").split(".")[0]).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    except ValueError:
        return raw


def _resolve_team(label: str, a_id: str, a_name: str, b_id: str, b_name: str) -> str:
    """Map a raw team label string to one of the two known team IDs."""
    if not label:
        return a_id
    label_low = label.lower()
    if a_name.lower() in label_low or a_id in label_low:
        return a_id
    if b_name.lower() in label_low or b_id in label_low:
        return b_id
    return a_id  # fallback: first team
