from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import config


MAJOR_VCT_REGIONS = ("Americas", "EMEA", "Pacific", "China")
PIPELINE_AUDIT_PATH = Path(config.DATA_CLEAN) / "pipeline_audit_report.json"


def infer_event_metadata(name: str) -> dict[str, str]:
    text = (name or "").strip()
    lower = text.lower()

    if "game changers" in lower:
        tier = "Game Changers"
    elif lower.startswith("challengers"):
        tier = "Challengers"
    elif "collegiate" in lower:
        tier = "Collegiate"
    elif (
        lower.startswith("vct ")
        or lower.startswith("champions tour")
        or lower.startswith("valorant masters")
        or lower.startswith("valorant champions")
    ):
        tier = "VCT"
    else:
        tier = "Other"

    region = ""
    if (
        lower.startswith("valorant masters")
        or lower.startswith("valorant champions")
        or "game changers championship" in lower
    ):
        region = "International"

    region_patterns = (
        ("Americas", r"\bamericas\b"),
        ("EMEA", r"\bemea\b"),
        ("Pacific", r"\bpacific\b"),
        ("China", r"\bchina\b|\bcn\b"),
        ("Brazil", r"\bbrazil\b"),
        ("Saudi Arabia", r"\bsaudi\b|\bsaudi arabia\b"),
        ("North America", r"\bnorth america\b"),
        ("LATAM North", r"\blatam north\b"),
        ("LATAM South", r"\blatam south\b"),
        ("Denmark", r"\bdenmark\b"),
        ("Italy", r"\bitaly\b"),
        ("Japan", r"\bjapan\b"),
        ("Korea", r"\bkorea\b"),
        ("Philippines", r"\bphilippines\b"),
        ("Poland", r"\bpoland\b|\bpuchar sławy\b"),
        ("Southeast Asia", r"\bsoutheast asia\b|\bsea\b"),
        ("Oceania", r"\boceania\b|\boce\b"),
        ("Türkiye", r"\btürkiye\b|\bturkiye\b|\bturkey\b"),
        ("Vietnam", r"\bvietnam\b"),
        ("DACH", r"\bdach\b"),
        ("France", r"\bfrance\b"),
        ("Spain", r"\bspain\b"),
        ("MENA", r"\bmena\b"),
        ("South Asia", r"\bsouth asia\b"),
    )

    if not region:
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


def build_pipeline_audit_report() -> dict[str, Any]:
    from src.database import initialize_db
    from src.match_metadata import ensure_match_metadata

    initialize_db()
    ensure_match_metadata(backfill_missing_only=True)

    schedule_report_path = Path(config.DATA_CLEAN) / "upcoming_scrape_report.json"
    schedule_report = load_previous_report(schedule_report_path)

    dataset_summary = _collect_dataset_summary(Path(config.DB_PATH))
    predictions_summary = _collect_predictions_summary(Path(config.DATA_CLEAN) / "predictions_latest.csv")

    major_region_presence = {}
    for region in MAJOR_VCT_REGIONS:
        major_region_presence[region] = {
            "schedule": region in (schedule_report.get("found_major_regions") or []),
            "dataset": dataset_summary["counts_by_region"].get(region, 0) > 0,
            "predictions": predictions_summary["counts_by_region"].get(region, 0) > 0,
        }

    warnings = list(schedule_report.get("warnings") or [])
    if dataset_summary["missing_region_count"]:
        warnings.append(
            f"Completed match dataset has {dataset_summary['missing_region_count']} rows with missing region metadata."
        )
    if dataset_summary["missing_tier_count"]:
        warnings.append(
            f"Completed match dataset has {dataset_summary['missing_tier_count']} rows with missing tier metadata."
        )
    if predictions_summary["missing_region_count"]:
        warnings.append(
            f"Saved predictions have {predictions_summary['missing_region_count']} rows with missing region metadata."
        )
    if predictions_summary["missing_tier_count"]:
        warnings.append(
            f"Saved predictions have {predictions_summary['missing_tier_count']} rows with missing tier metadata."
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schedule_scrape": {
            "matches_scraped": int(schedule_report.get("matches_scraped", 0) or 0),
            "events_scraped": int(schedule_report.get("unique_event_count", 0) or 0),
            "event_names_detected": list(schedule_report.get("unique_events") or []),
            "counts_by_region": dict(schedule_report.get("counts_by_region") or {}),
            "counts_by_tier": dict(schedule_report.get("counts_by_tier") or {}),
            "missing_datetime_count": int(schedule_report.get("missing_datetime_count", 0) or 0),
            "missing_match_date_count": int(schedule_report.get("missing_match_date_count", 0) or 0),
            "warnings": list(schedule_report.get("warnings") or []),
        },
        "dataset": dataset_summary,
        "predictions": predictions_summary,
        "major_region_presence": major_region_presence,
        "warnings": warnings,
    }
    return report


def save_pipeline_audit_report(report: dict[str, Any] | None = None) -> dict[str, Any]:
    final_report = report or build_pipeline_audit_report()
    save_report(final_report, PIPELINE_AUDIT_PATH)
    return final_report


def summarize_pipeline_audit_lines(report: dict[str, Any]) -> list[str]:
    dataset = report.get("dataset", {})
    predictions = report.get("predictions", {})
    lines = [
        (
            "[audit] Completed matches: "
            f"{dataset.get('matches_scraped', 0)} across {dataset.get('events_scraped', 0)} events."
        ),
        (
            "[audit] Saved predictions: "
            f"{predictions.get('matches_scraped', 0)} across {predictions.get('events_scraped', 0)} events."
        ),
    ]

    missing_regions = dataset.get("missing_region_count", 0)
    missing_tiers = dataset.get("missing_tier_count", 0)
    if missing_regions or missing_tiers:
        lines.append(
            "[audit][warn] Dataset metadata gaps: "
            f"region={missing_regions}, tier={missing_tiers}"
        )

    for region, presence in (report.get("major_region_presence") or {}).items():
        if not all(presence.values()):
            lines.append(
                f"[audit][warn] {region}: schedule={presence.get('schedule')} "
                f"dataset={presence.get('dataset')} predictions={presence.get('predictions')}"
            )

    return lines


def _collect_dataset_summary(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {
            "matches_scraped": 0,
            "events_scraped": 0,
            "event_names_detected": [],
            "counts_by_region": {},
            "counts_by_tier": {},
            "missing_event_name_count": 0,
            "missing_region_count": 0,
            "missing_tier_count": 0,
        }

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        matches_scraped = conn.execute(
            "SELECT COUNT(*) AS n FROM matches WHERE winner_id IS NOT NULL"
        ).fetchone()["n"]
        event_names_detected = [
            row["event_name"]
            for row in conn.execute(
                """
                SELECT COALESCE(NULLIF(event_name, ''), event) AS event_name
                FROM matches
                WHERE winner_id IS NOT NULL
                GROUP BY COALESCE(NULLIF(event_name, ''), event)
                ORDER BY COUNT(*) DESC, event_name ASC
                """
            ).fetchall()
            if str(row["event_name"] or "").strip()
        ]
        counts_by_region = _counter_from_rows(
            conn.execute(
                """
                SELECT COALESCE(NULLIF(event_region, ''), 'Unknown') AS label, COUNT(*) AS n
                FROM matches
                WHERE winner_id IS NOT NULL
                GROUP BY COALESCE(NULLIF(event_region, ''), 'Unknown')
                """
            ).fetchall()
        )
        counts_by_tier = _counter_from_rows(
            conn.execute(
                """
                SELECT COALESCE(NULLIF(event_tier, ''), 'Unknown') AS label, COUNT(*) AS n
                FROM matches
                WHERE winner_id IS NOT NULL
                GROUP BY COALESCE(NULLIF(event_tier, ''), 'Unknown')
                """
            ).fetchall()
        )
        missing_event_name_count = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM matches
            WHERE winner_id IS NOT NULL
              AND COALESCE(NULLIF(event_name, ''), NULLIF(event, '')) IS NULL
            """
        ).fetchone()["n"]
        missing_region_count = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM matches
            WHERE winner_id IS NOT NULL
              AND COALESCE(NULLIF(event_region, ''), '') = ''
            """
        ).fetchone()["n"]
        missing_tier_count = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM matches
            WHERE winner_id IS NOT NULL
              AND COALESCE(NULLIF(event_tier, ''), '') = ''
            """
        ).fetchone()["n"]
    finally:
        conn.close()

    return {
        "matches_scraped": int(matches_scraped or 0),
        "events_scraped": len(event_names_detected),
        "event_names_detected": event_names_detected,
        "counts_by_region": counts_by_region,
        "counts_by_tier": counts_by_tier,
        "missing_event_name_count": int(missing_event_name_count or 0),
        "missing_region_count": int(missing_region_count or 0),
        "missing_tier_count": int(missing_tier_count or 0),
    }


def _collect_predictions_summary(predictions_path: Path) -> dict[str, Any]:
    if not predictions_path.exists():
        return {
            "matches_scraped": 0,
            "events_scraped": 0,
            "event_names_detected": [],
            "counts_by_region": {},
            "counts_by_tier": {},
            "missing_event_name_count": 0,
            "missing_region_count": 0,
            "missing_tier_count": 0,
        }

    counts_by_region = Counter()
    counts_by_tier = Counter()
    event_names = set()
    missing_event_name_count = 0
    missing_region_count = 0
    missing_tier_count = 0
    row_count = 0

    with predictions_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_count += 1
            event_name = (row.get("event_name") or row.get("event") or "").strip()
            region = (row.get("region") or row.get("event_region") or "").strip()
            tier = (row.get("event_tier") or "").strip()
            if event_name:
                event_names.add(event_name)
            else:
                missing_event_name_count += 1
            if region:
                counts_by_region[region] += 1
            else:
                missing_region_count += 1
            if tier:
                counts_by_tier[tier] += 1
            else:
                missing_tier_count += 1

    return {
        "matches_scraped": row_count,
        "events_scraped": len(event_names),
        "event_names_detected": sorted(event_names),
        "counts_by_region": dict(sorted(counts_by_region.items())),
        "counts_by_tier": dict(sorted(counts_by_tier.items())),
        "missing_event_name_count": missing_event_name_count,
        "missing_region_count": missing_region_count,
        "missing_tier_count": missing_tier_count,
    }


def _counter_from_rows(rows: list[Any]) -> dict[str, int]:
    return {
        str(row["label"]): int(row["n"])
        for row in rows
    }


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
