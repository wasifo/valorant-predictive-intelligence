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
            self._store_match_detail(detail)
            return True
        return False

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
            self._store_match_detail(detail)
            new_count += 1
        print(f"[ingest] {new_count} new matches stored.")
        return new_count

    def _match_exists(self, match_id: str) -> bool:
        with db_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM matches WHERE match_id=?", (match_id,)
            ).fetchone()
        return row is not None

    def _store_match_detail(self, d: dict) -> None:
        team_a_name = d.get("team_a", "")
        team_b_name = d.get("team_b", "")
        if not team_a_name or not team_b_name:
            return

        team_a_id = team_id_from_name(team_a_name)
        team_b_id = team_id_from_name(team_b_name)

        score_a = d.get("score_a") or 0
        score_b = d.get("score_b") or 0
        winner_id = team_a_id if score_a > score_b else (team_b_id if score_b > score_a else None)

        with db_conn() as conn:
            # upsert teams
            for tid, tname in [(team_a_id, team_a_name), (team_b_id, team_b_name)]:
                conn.execute(
                    "INSERT OR IGNORE INTO teams(team_id, team_name) VALUES(?,?)",
                    (tid, tname),
                )

            # insert match
            conn.execute("""
                INSERT OR IGNORE INTO matches
                  (match_id, date, event, event_id, stage, bo_type,
                   team_a_id, team_b_id, team_a_score, team_b_score, winner_id, vlr_url)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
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
            ))

            # insert maps
            for mp in d.get("maps", []):
                map_name = mp.get("map_name", "")
                ms_a = mp.get("score_a") or 0
                ms_b = mp.get("score_b") or 0
                map_winner = team_a_id if ms_a > ms_b else (team_b_id if ms_b > ms_a else None)

                conn.execute("""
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

            # insert player stats
            for stat in d.get("player_stats", []):
                handle = stat.get("player", "")
                if not handle:
                    continue
                pid = player_id_from_handle(handle)

                conn.execute(
                    "INSERT OR IGNORE INTO players(player_id, player_handle) VALUES(?,?)",
                    (pid, handle),
                )

                # Resolve team from label (best-effort)
                label = stat.get("team_label", "")
                team_id = _resolve_team(label, team_a_id, team_a_name, team_b_id, team_b_name)

                # Find map_id for this match + map_name
                map_name = stat.get("map_name", "all")
                map_row = conn.execute(
                    "SELECT map_id FROM maps WHERE match_id=? AND map_name=? LIMIT 1",
                    (d["match_id"], map_name),
                ).fetchone()
                if not map_row:
                    continue
                map_id = map_row["map_id"]

                conn.execute("""
                    INSERT INTO player_map_stats
                      (map_id, player_id, team_id, agent, acs, kills, deaths, assists,
                       kd_ratio, adr, kast, first_kills, first_deaths)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    map_id, pid, team_id,
                    stat.get("agent"),
                    stat.get("acs"),
                    stat.get("kills"),
                    stat.get("deaths"),
                    stat.get("assists"),
                    stat.get("kd_ratio"),
                    stat.get("adr"),
                    stat.get("kast"),
                    stat.get("fk"),
                    stat.get("fd"),
                ))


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
