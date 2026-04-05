from __future__ import annotations

import hashlib
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

import config
from src.database import db_conn, initialize_db
from src.scrape_audit import infer_event_metadata


STAGE_PATTERNS = (
    r"group stage",
    r"playoffs?",
    r"regular season",
    r"open qualifier",
    r"closed qualifier",
    r"qualifiers?",
    r"swiss phase",
    r"elimination phase",
    r"main event",
    r"knockout stage",
    r"bracket stage",
    r"upper (?:round|final|semi)",
    r"lower (?:round|final|semi)",
    r"grand final",
    r"semi(?:final)?s?",
    r"quarterfinals?",
    r"round of \d+",
    r"promotion(?:-| )relegation",
    r"play(?:-| )in",
    r"week \d+",
)
STAGE_REGEX = re.compile("|".join(STAGE_PATTERNS), flags=re.IGNORECASE)
EVENT_FLAG_REGION_MAP = {
    "br": "Brazil",
    "ca": "Canada",
    "cn": "China",
    "dk": "Denmark",
    "es": "Spain",
    "eu": "Europe",
    "it": "Italy",
    "jp": "Japan",
    "kr": "Korea",
    "ph": "Philippines",
    "pl": "Poland",
    "sa": "Saudi Arabia",
    "tr": "Türkiye",
    "uk": "United Kingdom",
    "un": "International",
    "us": "United States",
    "vn": "Vietnam",
}

_cache_backfill_lock = threading.Lock()
_cache_backfill_done = False


def clean_metadata_text(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n-|\u2013\u2014")


def normalize_match_metadata(
    *,
    event: str = "",
    stage: str = "",
    vlr_url: str = "",
) -> dict[str, str]:
    raw_event = clean_metadata_text(event)
    raw_stage = clean_metadata_text(stage)

    event_name = ""
    stage_name = ""

    if raw_stage and raw_event and raw_stage.endswith(raw_event) and raw_stage != raw_event:
        prefix = clean_metadata_text(raw_stage[: -len(raw_event)])
        if prefix:
            event_name = prefix
            stage_name = raw_event

    if not event_name and raw_event and raw_stage and raw_event.endswith(raw_stage) and raw_event != raw_stage:
        prefix = clean_metadata_text(raw_event[: -len(raw_stage)])
        if prefix:
            event_name = prefix
            stage_name = raw_stage

    if not event_name:
        combined = raw_stage or raw_event
        split = _split_combined_event_and_stage(combined)
        if split:
            event_name, stage_name = split

    if not event_name:
        if raw_event and not _is_stage_like(raw_event):
            event_name = raw_event
            stage_name = raw_stage if raw_stage and raw_stage != raw_event else ""
        elif raw_stage and not _is_stage_like(raw_stage):
            event_name = raw_stage
            stage_name = raw_event if raw_event and raw_event != raw_stage else ""

    if not stage_name:
        if raw_event and _is_stage_like(raw_event):
            stage_name = raw_event
        elif raw_stage and _is_stage_like(raw_stage) and raw_stage != event_name:
            stage_name = raw_stage

    if not event_name:
        event_name = raw_stage or raw_event or _event_hint_from_url(vlr_url)

    metadata_source = " ".join(
        part for part in [event_name, raw_stage, raw_event, _event_hint_from_url(vlr_url)] if part
    ).strip()
    inferred = infer_event_metadata(metadata_source)

    return {
        "event_name": clean_metadata_text(event_name),
        "stage_name": clean_metadata_text(stage_name),
        "event_tier": clean_metadata_text(inferred.get("event_tier", "")),
        "event_region": clean_metadata_text(inferred.get("event_region", "")),
    }


def ensure_match_metadata(backfill_missing_only: bool = True) -> dict[str, int]:
    global _cache_backfill_done

    initialize_db()
    with db_conn() as conn:
        rows = conn.execute(
            """
            SELECT match_id, event, stage, vlr_url, event_name, stage_name, event_tier, event_region
            FROM matches
            """
        ).fetchall()

        updates: list[tuple[str, str, str, str, str]] = []
        for row in rows:
            meta = normalize_match_metadata(
                event=row["event"],
                stage=row["stage"],
                vlr_url=row["vlr_url"],
            )
            current_values = {
                "event_name": clean_metadata_text(row["event_name"]),
                "stage_name": clean_metadata_text(row["stage_name"]),
                "event_tier": clean_metadata_text(row["event_tier"]),
                "event_region": clean_metadata_text(row["event_region"]),
            }
            if backfill_missing_only and current_values == meta:
                continue
            updates.append(
                (
                    meta["event_name"],
                    meta["stage_name"],
                    meta["event_tier"],
                    meta["event_region"],
                    row["match_id"],
                )
            )

        if updates:
            conn.executemany(
                """
                UPDATE matches
                SET event_name = ?,
                    stage_name = ?,
                    event_tier = ?,
                    event_region = ?
                WHERE match_id = ?
                """,
                updates,
            )

    result = {
        "updated_rows": len(updates),
        "total_rows": len(rows),
    }

    if backfill_missing_only and not _cache_backfill_done:
        with _cache_backfill_lock:
            if not _cache_backfill_done:
                cache_result = backfill_match_metadata_from_cached_pages()
                result["cache_backfill_updated_rows"] = cache_result.get("updated_rows", 0)
                result["cache_backfill_unresolved_rows"] = cache_result.get("unresolved_rows", 0)
                _cache_backfill_done = True

    return result


def backfill_match_metadata_from_cached_pages(limit: int | None = None) -> dict[str, int]:
    initialize_db()
    with db_conn() as conn:
        rows = conn.execute(
            """
            SELECT match_id, event, stage, vlr_url, event_id, event_name, stage_name, event_tier, event_region
            FROM matches
            WHERE winner_id IS NOT NULL
              AND (
                    COALESCE(NULLIF(event_region, ''), '') = ''
                 OR COALESCE(NULLIF(event_tier, ''), '') = ''
                 OR COALESCE(NULLIF(event_name, ''), '') = ''
                 OR COALESCE(NULLIF(stage_name, ''), '') = ''
              )
            ORDER BY date ASC
            """
        ).fetchall()

    if limit:
        rows = rows[: int(limit)]

    updates: list[tuple[str, str, str, str, str, str]] = []
    inspected = 0
    unresolved_rows = 0
    event_cache_hits = 0

    for row in rows:
        inspected += 1
        meta = normalize_match_metadata(
            event=row["event"],
            stage=row["stage"],
            vlr_url=row["vlr_url"],
        )
        event_meta = _load_cached_event_metadata(clean_metadata_text(row["event_id"]))
        if event_meta.get("event_name") and not meta["event_name"]:
            meta["event_name"] = event_meta["event_name"]
        if event_meta.get("event_region") and not meta["event_region"]:
            meta["event_region"] = event_meta["event_region"]
            event_cache_hits += 1

        current_values = {
            "event_name": clean_metadata_text(row["event_name"]),
            "stage_name": clean_metadata_text(row["stage_name"]),
            "event_tier": clean_metadata_text(row["event_tier"]),
            "event_region": clean_metadata_text(row["event_region"]),
        }
        if current_values == meta:
            continue

        if not meta["event_region"]:
            unresolved_rows += 1

        updates.append(
            (
                meta["event_name"],
                meta["stage_name"],
                meta["event_tier"],
                meta["event_region"],
                clean_metadata_text(row["event_id"]),
                str(row["match_id"]),
            )
        )

    if updates:
        with db_conn() as conn:
            conn.executemany(
                """
                UPDATE matches
                SET event_name = ?,
                    stage_name = ?,
                    event_tier = ?,
                    event_region = ?,
                    event_id = ?
                WHERE match_id = ?
                """,
                updates,
            )

    return {
        "inspected_rows": inspected,
        "updated_rows": len(updates),
        "candidate_rows": len(rows),
        "event_cache_hits": event_cache_hits,
        "unresolved_rows": unresolved_rows,
    }


def load_match_metadata_frame():
    import pandas as pd

    ensure_match_metadata(backfill_missing_only=True)
    with db_conn() as conn:
        return pd.read_sql_query(
            """
            SELECT
                match_id,
                COALESCE(NULLIF(event_name, ''), event) AS event_name,
                COALESCE(NULLIF(stage_name, ''), stage) AS stage_name,
                COALESCE(event_tier, '') AS event_tier,
                COALESCE(event_region, '') AS event_region,
                event,
                stage,
                vlr_url,
                date
            FROM matches
            """,
            conn,
        )


def _is_stage_like(text: str) -> bool:
    cleaned = clean_metadata_text(text)
    if not cleaned:
        return False
    return bool(STAGE_REGEX.search(cleaned))


def _split_combined_event_and_stage(text: str) -> tuple[str, str] | None:
    cleaned = clean_metadata_text(text)
    if not cleaned:
        return None

    match = re.match(
        (
            r"^(?P<event>.+?)"
            r"(?P<stage>"
            r"(?:Group Stage|Playoffs?|Regular Season|Open Qualifier|Closed Qualifier|"
            r"Swiss Phase|Elimination Phase|Main Event|Knockout Stage|Bracket Stage|"
            r"Upper [A-Za-z0-9 :\-]+|Lower [A-Za-z0-9 :\-]+|Grand Final|"
            r"Semifinals?|Quarterfinals?|Round of \d+|Promotion(?:-| )Relegation|"
            r"Play(?:-| )In|Week \d+).*)$"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    event_name = clean_metadata_text(match.group("event"))
    stage_name = clean_metadata_text(match.group("stage"))
    if not event_name or not stage_name:
        return None
    return event_name, stage_name


def _event_hint_from_url(vlr_url: str) -> str:
    text = clean_metadata_text(vlr_url)
    if not text:
        return ""

    path_text = text.split("://", 1)[-1]
    path_text = path_text.split("/", 1)[-1] if "/" in path_text else path_text
    path_text = path_text.replace("/", " ")
    return clean_metadata_text(path_text.replace("-", " "))


def region_from_flag_code(flag_code: str) -> str:
    return EVENT_FLAG_REGION_MAP.get(clean_metadata_text(flag_code).lower(), "")


@lru_cache(maxsize=512)
def _cached_html(url: str) -> str:
    normalized_url = clean_metadata_text(url)
    if not normalized_url:
        return ""

    cache_path = Path(config.DATA_RAW) / "html_cache" / f"{hashlib.md5(normalized_url.encode()).hexdigest()}.html"
    if not cache_path.exists():
        return ""
    return cache_path.read_text(encoding="utf-8", errors="ignore")


@lru_cache(maxsize=256)
def _load_cached_event_metadata(event_id: str) -> dict[str, str]:
    normalized_event_id = clean_metadata_text(event_id)
    if not normalized_event_id:
        return {}

    for url in (
        f"https://www.vlr.gg/event/matches/{normalized_event_id}/?series_id=all",
        f"https://www.vlr.gg/event/{normalized_event_id}/",
    ):
        html = _cached_html(url)
        if not html:
            continue

        soup = BeautifulSoup(html, "lxml")
        title_el = soup.select_one(".event-header .wf-title, .event-desc .wf-title")
        event_name = clean_metadata_text(title_el.get_text(" ", strip=True) if title_el else "")
        event_region = _event_region_from_event_soup(soup)
        if event_name or event_region:
            return {
                "event_name": event_name,
                "event_region": event_region,
            }

    return {}


def _event_region_from_event_soup(soup: BeautifulSoup) -> str:
    for item in soup.select(".event-desc-item"):
        label_el = item.select_one(".event-desc-item-label")
        label = clean_metadata_text(label_el.get_text(" ", strip=True) if label_el else "")
        if label.lower() not in {"region", "location"}:
            continue

        value_el = item.select_one(".event-desc-item-value")
        if value_el:
            flag = value_el.select_one(".flag")
            if flag:
                for klass in flag.get("class") or []:
                    if not klass.startswith("mod-"):
                        continue
                    region = region_from_flag_code(klass.removeprefix("mod-"))
                    if region:
                        return region

        value = clean_metadata_text(value_el.get_text(" ", strip=True) if value_el else "")
        if value:
            inferred = infer_event_metadata(value).get("event_region", "")
            return clean_metadata_text(inferred or value)

    return ""
