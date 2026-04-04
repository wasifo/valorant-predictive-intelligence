from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any


MAJOR_VCT_REGIONS = ("Americas", "EMEA", "Pacific", "China")


def infer_event_metadata(name: str) -> dict[str, str]:
    text = (name or "").strip()
    lower = text.lower()

    if lower.startswith("vct ") or lower.startswith("valorant masters") or lower.startswith("valorant champions"):
        tier = "VCT"
    elif lower.startswith("challengers"):
        tier = "Challengers"
    elif lower.startswith("game changers"):
        tier = "Game Changers"
    elif "collegiate" in lower:
        tier = "Collegiate"
    else:
        tier = "Other"

    region_patterns = (
        ("Americas", r"\bamericas\b"),
        ("EMEA", r"\bemea\b"),
        ("Pacific", r"\bpacific\b"),
        ("China", r"\bchina\b|\bcn\b"),
        ("Brazil", r"\bbrazil\b"),
        ("North America", r"\bnorth america\b"),
        ("LATAM North", r"\blatam north\b"),
        ("LATAM South", r"\blatam south\b"),
        ("Japan", r"\bjapan\b"),
        ("Korea", r"\bkorea\b"),
        ("Southeast Asia", r"\bsoutheast asia\b|\bsea\b"),
        ("Oceania", r"\boceania\b|\boce\b"),
        ("Türkiye", r"\btürkiye\b|\bturkiye\b|\bturkey\b"),
        ("DACH", r"\bdach\b"),
        ("France", r"\bfrance\b"),
        ("Spain", r"\bspain\b"),
        ("MENA", r"\bmena\b"),
        ("South Asia", r"\bsouth asia\b"),
    )

    region = ""
    for candidate, pattern in region_patterns:
        if re.search(pattern, lower):
            region = candidate
            break

    return {
        "event_tier": tier,
        "event_region": region,
    }


def parse_event_date_range(date_range_text: str, event_name: str = "", today: date | None = None) -> tuple[str, str]:
    text = (date_range_text or "").strip()
    if not text:
        return "", ""

    year_match = re.search(r"\b(20\d{2})\b", event_name or "")
    year = int(year_match.group(1)) if year_match else (today or datetime.now(timezone.utc).date()).year
    normalized = re.sub(r"\s*[–—]\s*", "|", text)
    parts = [part.strip() for part in normalized.split("|", 1)]
    if len(parts) != 2:
        return "", ""

    start_piece, end_piece = parts
    start_dt = _parse_event_date_piece(start_piece, year=year)
    end_dt = _parse_event_date_piece(
        end_piece,
        year=year,
        default_month=start_dt.month if start_dt else None,
    )

    start_iso = start_dt.isoformat() if start_dt else ""
    end_iso = end_dt.isoformat() if end_dt else ""
    return start_iso, end_iso


def should_expect_schedule_presence(event: dict[str, Any], today: date | None = None) -> bool:
    reference_day = today or datetime.now(timezone.utc).date()
    status = str(event.get("event_status", "")).strip().lower()

    if status == "ongoing":
        return True

    start_text = str(event.get("event_start_date", "")).strip()
    if not start_text:
        return False

    try:
        start_day = date.fromisoformat(start_text)
    except ValueError:
        return False

    return start_day <= (reference_day + timedelta(days=14))


def load_previous_report(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def build_upcoming_scrape_report(
    stubs: list[dict[str, Any]],
    schedule_pages: list[dict[str, Any]],
    fetch_log: list[dict[str, Any]],
    *,
    event_catalog: list[dict[str, Any]] | None = None,
    previous_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    unique_event_names = sorted(
        {
            str(stub.get("event", "")).strip()
            for stub in stubs
            if str(stub.get("event", "")).strip()
        }
    )
    unique_match_ids = [str(stub.get("match_id", "")).strip() for stub in stubs if str(stub.get("match_id", "")).strip()]
    duplicate_match_ids = sorted(
        [match_id for match_id, count in Counter(unique_match_ids).items() if count > 1]
    )

    blank_event_count = sum(1 for stub in stubs if not str(stub.get("event", "")).strip())
    missing_datetime_count = sum(
        1
        for stub in stubs
        if str(stub.get("match_time", "")).strip()
        and str(stub.get("match_time", "")).strip().lower() not in {"", "tbd", "-", "live"}
        and not str(stub.get("match_datetime", "")).strip()
    )
    missing_match_date_count = sum(1 for stub in stubs if not str(stub.get("match_date", "")).strip())

    tier_counter = Counter()
    region_counter = Counter()
    for event_name in unique_event_names:
        metadata = infer_event_metadata(event_name)
        tier_counter[metadata["event_tier"] or "Unknown"] += 1
        region_counter[metadata["event_region"] or "Unknown"] += 1

    found_major_vct_events = sorted(
        [
            event_name
            for event_name in unique_event_names
            if infer_event_metadata(event_name)["event_tier"] == "VCT"
            and infer_event_metadata(event_name)["event_region"] in MAJOR_VCT_REGIONS
        ]
    )
    found_major_regions = sorted(
        {
            infer_event_metadata(event_name)["event_region"]
            for event_name in found_major_vct_events
            if infer_event_metadata(event_name)["event_region"]
        }
    )

    relevant_catalog = []
    if event_catalog:
        relevant_catalog = [
            event
            for event in event_catalog
            if event.get("event_tier") == "VCT"
            and event.get("event_region") in MAJOR_VCT_REGIONS
            and should_expect_schedule_presence(event)
        ]

    expected_major_events = sorted({str(event.get("name", "")).strip() for event in relevant_catalog if str(event.get("name", "")).strip()})
    expected_major_regions = sorted({str(event.get("event_region", "")).strip() for event in relevant_catalog if str(event.get("event_region", "")).strip()})
    missing_major_events = [name for name in expected_major_events if name not in found_major_vct_events]
    missing_major_regions = [region for region in expected_major_regions if region not in found_major_regions]

    warnings: list[str] = []
    if relevant_catalog and not found_major_vct_events:
        warnings.append("No major VCT schedule events were scraped even though VLR lists active or soon-starting VCT events.")
    if missing_major_regions:
        warnings.append(f"Missing expected major VCT regions: {', '.join(missing_major_regions)}")
    if missing_major_events:
        warnings.append(f"Missing expected major VCT events: {', '.join(missing_major_events)}")
    if blank_event_count:
        warnings.append(f"{blank_event_count} scraped matches have a blank event name.")
    if missing_datetime_count:
        warnings.append(f"{missing_datetime_count} scraped matches failed datetime parsing.")
    if missing_match_date_count:
        warnings.append(f"{missing_match_date_count} scraped matches are missing match_date.")
    if duplicate_match_ids:
        warnings.append(f"{len(duplicate_match_ids)} duplicate match ids were encountered across scraped schedule pages.")

    previous_report = previous_report or {}
    previous_matches = int(previous_report.get("matches_scraped") or 0)
    previous_events = int(previous_report.get("unique_event_count") or 0)
    current_matches = len(stubs)
    current_events = len(unique_event_names)
    fetch_source_counts = Counter(
        str(entry.get("source", "unknown")).strip() or "unknown"
        for entry in fetch_log
    )
    if previous_matches >= 10 and current_matches < previous_matches * 0.6:
        warnings.append(
            f"Scraped match count dropped sharply: {current_matches} vs previous {previous_matches}."
        )
    if previous_events >= 5 and current_events < previous_events * 0.6:
        warnings.append(
            f"Unique event count dropped sharply: {current_events} vs previous {previous_events}."
        )

    return {
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
        "matches_scraped": current_matches,
        "unique_event_count": current_events,
        "unique_events": unique_event_names,
        "counts_by_tier": dict(sorted(tier_counter.items())),
        "counts_by_region": dict(sorted(region_counter.items())),
        "blank_event_count": blank_event_count,
        "missing_datetime_count": missing_datetime_count,
        "missing_match_date_count": missing_match_date_count,
        "duplicate_match_ids": duplicate_match_ids,
        "schedule_pages": schedule_pages,
        "fetch_log": fetch_log,
        "fetch_source_counts": dict(sorted(fetch_source_counts.items())),
        "found_major_vct_events": found_major_vct_events,
        "found_major_regions": found_major_regions,
        "expected_major_vct_events": expected_major_events,
        "expected_major_regions": expected_major_regions,
        "missing_major_vct_events": missing_major_events,
        "missing_major_regions": missing_major_regions,
        "catalog_event_count": len(event_catalog or []),
        "warnings": warnings,
    }


def summarize_report_lines(report: dict[str, Any]) -> list[str]:
    schedule_pages = report.get("schedule_pages") or []
    page_sources = ", ".join(
        f"p{page.get('page')}={page.get('fetch_source', 'unknown')}"
        for page in schedule_pages
    )
    lines = [
        (
            "[scraper] Upcoming schedule audit: "
            f"{report.get('matches_scraped', 0)} matches, "
            f"{report.get('unique_event_count', 0)} unique events, "
            f"{len(report.get('schedule_pages', []))} schedule pages."
        )
    ]
    if page_sources:
        lines.append(f"[scraper] Schedule fetch sources: {page_sources}")

    found_major = report.get("found_major_vct_events") or []
    if found_major:
        lines.append("[scraper] Major VCT events found: " + ", ".join(found_major))

    missing_major = report.get("missing_major_vct_events") or []
    if missing_major:
        lines.append("[scraper][warn] Missing major VCT events: " + ", ".join(missing_major))

    for warning in report.get("warnings") or []:
        if warning.startswith("Missing major VCT events:"):
            continue
        lines.append(f"[scraper][warn] {warning}")

    return lines


def _parse_event_date_piece(piece: str, *, year: int, default_month: int | None = None) -> date | None:
    text = (piece or "").strip()
    if not text or text.lower() == "tbd":
        return None

    for fmt in ("%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(f"{text} {year}", fmt).date()
        except ValueError:
            continue

    if default_month is not None and re.fullmatch(r"\d{1,2}", text):
        try:
            return date(year, default_month, int(text))
        except ValueError:
            return None

    return None
