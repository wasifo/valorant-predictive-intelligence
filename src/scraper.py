"""
VLR.gg HTML scraper.

Fetches completed match listings and full match detail pages.
All raw HTML is cached to data_raw/html_cache/ to avoid re-fetching.
"""
from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

import config
from src.scrape_audit import (
    build_upcoming_scrape_report,
    infer_event_metadata,
    load_previous_report,
    parse_event_date_range,
    save_report,
    summarize_report_lines,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _safe_int(val) -> Optional[int]:
    try:
        return int(str(val).strip().replace(",", ""))
    except (ValueError, TypeError):
        return None


def _safe_float(val) -> Optional[float]:
    try:
        return float(str(val).strip().replace(",", "").replace("%", ""))
    except (ValueError, TypeError):
        return None


def _slug_id(url: str) -> Optional[str]:
    """Extract numeric VLR match id from a href like /12345/team-a-vs-team-b/..."""
    m = re.match(r"^/?(\d+)/", url.strip("/"))
    return m.group(1) if m else None


def _clean_text(el: Optional[Tag]) -> str:
    return el.get_text(" ", strip=True) if el else ""


KNOWN_MAP_NAMES = (
    "Abyss",
    "Ascent",
    "Bind",
    "Breeze",
    "Corrode",
    "Fracture",
    "Haven",
    "Icebox",
    "Lotus",
    "Pearl",
    "Split",
    "Sunset",
)


def _normalize_map_name(raw_text: str) -> str:
    text = re.sub(r"\s+", " ", str(raw_text or "")).strip(" -")
    if not text or text.lower().startswith("tbd"):
        return ""

    for map_name in KNOWN_MAP_NAMES:
        if re.search(rf"\b{re.escape(map_name)}\b", text, flags=re.IGNORECASE):
            return map_name

    cleaned = re.split(r"\b(PICK|DECIDER|BAN)\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" -")


def _primary_side_text(cell: Optional[Tag]) -> str:
    if cell is None:
        return ""

    preferred = (
        cell.select_one(".side.mod-side.mod-both")
        or cell.select_one(".side.mod-both")
        or cell.select_one(".side")
    )
    if preferred:
        return _clean_text(preferred)
    return _clean_text(cell)


def _clean_schedule_date_label(date_label: str) -> str:
    text = (date_label or "").strip()
    if not text:
        return ""
    text = re.sub(r"\b(today|tomorrow|yesterday)\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip(" ,")


def _parse_schedule_datetime(date_label: str, time_label: str) -> tuple[str, str]:
    cleaned_date = _clean_schedule_date_label(date_label)
    if not cleaned_date:
        return "", ""

    parsed_day = None
    for fmt in ("%a, %B %d, %Y", "%A, %B %d, %Y", "%Y-%m-%d"):
        try:
            parsed_day = datetime.strptime(cleaned_date, fmt)
            break
        except ValueError:
            continue

    if parsed_day is None:
        return cleaned_date, ""

    match_date = parsed_day.strftime("%Y-%m-%d")
    cleaned_time = (time_label or "").strip()
    if not cleaned_time or cleaned_time.lower() in {"tbd", "-", "live"}:
        return match_date, ""

    try:
        time_part = datetime.strptime(cleaned_time, "%I:%M %p").time()
    except ValueError:
        return match_date, ""

    dt = datetime.combine(parsed_day.date(), time_part)
    return match_date, dt.strftime("%Y-%m-%d %H:%M:%S")


# ── scraper class ─────────────────────────────────────────────────────────────

class VLRScraper:
    BASE = config.VLR_BASE_URL
    UPCOMING_REPORT_PATH = Path(config.DATA_CLEAN) / "upcoming_scrape_report.json"

    def __init__(self, delay: float = config.SCRAPE_DELAY, use_cache: bool = True):
        self._delay = delay
        self._use_cache = use_cache
        self._cache = Path(config.DATA_RAW) / "html_cache"
        self._cache.mkdir(parents=True, exist_ok=True)
        self._last_fetch_log: list[dict[str, Any]] = []
        self._last_upcoming_report: dict[str, Any] = {}

        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        })

    # ── internal fetch ───────────────────────────────────────────────────────

    def _record_fetch(self, url: str, cache_file: Path, source: str, bust_cache: bool) -> None:
        self._last_fetch_log.append({
            "url": url,
            "source": source,
            "cache_file": str(cache_file),
            "bust_cache": bool(bust_cache),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        })

    def _reset_fetch_log(self) -> None:
        self._last_fetch_log = []

    def _fetch_log_entry(self, url: str) -> dict[str, Any]:
        for entry in reversed(self._last_fetch_log):
            if entry.get("url") == url:
                return entry
        return {}

    def _fetch(self, url: str, bust_cache: bool = False) -> str:
        key = hashlib.md5(url.encode()).hexdigest()
        cache_file = self._cache / f"{key}.html"

        if self._use_cache and not bust_cache and cache_file.exists():
            self._record_fetch(url, cache_file, source="cache", bust_cache=bust_cache)
            return cache_file.read_text(encoding="utf-8")

        time.sleep(self._delay)
        resp = self._session.get(url, timeout=20)
        resp.raise_for_status()
        html = resp.text
        cache_file.write_text(html, encoding="utf-8")
        self._record_fetch(url, cache_file, source="network", bust_cache=bust_cache)
        return html

    def _soup(self, url: str, bust_cache: bool = False) -> BeautifulSoup:
        return BeautifulSoup(self._fetch(url, bust_cache=bust_cache), "lxml")

    # ── match listing ─────────────────────────────────────────────────────────

    def get_completed_match_stubs(self, page: int = 1) -> list[dict]:
        """
        Returns lightweight match stubs from the /matches?completed=true listing.
        Each stub contains: match_id, url, team_a, team_b, score_a, score_b, event, date.
        """
        url = f"{self.BASE}/matches?completed=true&page={page}"
        soup = self._soup(url)
        stubs = []
        for el in soup.select("a.match-item"):
            stub = self._parse_match_item(el)
            if stub:
                stubs.append(stub)
        return stubs

    def get_event_match_stubs(self, event_id: str) -> list[dict]:
        """Returns match stubs for all matches in a specific VCT event."""
        url = f"{self.BASE}/event/matches/{event_id}/?series_id=all"
        soup = self._soup(url)
        stubs = []
        for el in soup.select("a.match-item"):
            stub = self._parse_match_item(el)
            if stub:
                stubs.append(stub)
        return stubs

    def get_events_catalog(
        self,
        *,
        statuses: tuple[str, ...] | None = ("ongoing", "upcoming"),
        bust_cache: bool = True,
    ) -> list[dict]:
        url = f"{self.BASE}/events"
        soup = self._soup(url, bust_cache=bust_cache)
        root = soup.select_one(".events-container .events-container-col") or soup

        events: list[dict] = []
        current_section = ""
        for child in root.find_all(recursive=False):
            classes = child.get("class") or []
            if child.name == "div" and "wf-label" in classes and "mod-large" in classes:
                current_section = _clean_text(child).lower()
                continue

            if child.name != "a" or "event-item" not in classes:
                continue

            item = self._parse_event_item(child, current_section)
            if not item:
                continue

            if statuses and item.get("event_status") not in statuses:
                continue

            events.append(item)

        print(f"[scraper] Parsed {len(events)} event catalog entries from {url}.")
        return events

    def get_upcoming_match_stubs(
        self,
        pages: int | None = None,
        bust_cache: bool = True,
        max_pages: int = 10,
    ) -> list[dict]:
        """
        Returns structured stubs for upcoming matches from the public /matches schedule.

        Fields include:
          match_id, match_url, team_a, team_b,
          match_date, match_time, match_datetime,
          event, event_series, stage, status
        """
        self._reset_fetch_log()
        stubs: list[dict] = []
        page_reports: list[dict[str, Any]] = []
        seen_match_ids: set[str] = set()

        first_url = self._schedule_page_url(1)
        first_soup = self._soup(first_url, bust_cache=bust_cache)
        discovered_pages = self._discover_schedule_page_count(first_soup)
        target_pages = discovered_pages if pages in (None, 0) else max(int(pages), 1)
        target_pages = min(target_pages, max_pages)
        if discovered_pages:
            target_pages = min(target_pages, discovered_pages)

        print(
            f"[scraper] Schedule pagination: discovered {discovered_pages} page(s); "
            f"fetching {target_pages} page(s)."
        )

        for page in range(1, target_pages + 1):
            url = self._schedule_page_url(page)
            soup = first_soup if page == 1 else self._soup(url, bust_cache=bust_cache)
            page_stubs, candidate_count = self._parse_schedule_page(soup, page=page, page_url=url)

            deduped_count = 0
            for stub in page_stubs:
                match_id = str(stub.get("match_id", "")).strip()
                if not match_id or match_id in seen_match_ids:
                    continue
                seen_match_ids.add(match_id)
                stubs.append(stub)
                deduped_count += 1

            fetch_meta = self._fetch_log_entry(url)
            page_reports.append({
                "page": page,
                "url": url,
                "candidate_cards": candidate_count,
                "parsed_cards": len(page_stubs),
                "deduped_cards": deduped_count,
                "fetch_source": fetch_meta.get("source", "unknown"),
                "cache_file": fetch_meta.get("cache_file", ""),
            })

            print(
                f"[scraper] Schedule page {page}: {candidate_count} candidates, "
                f"{len(page_stubs)} parsed, {deduped_count} new."
            )

        event_catalog: list[dict[str, Any]] = []
        try:
            event_catalog = self.get_events_catalog(bust_cache=bust_cache)
        except Exception as exc:
            print(f"[scraper][warn] Failed to scrape VLR event catalog: {type(exc).__name__}: {exc}")

        if event_catalog:
            catalog_by_name = {
                str(event.get("name", "")).strip(): event
                for event in event_catalog
                if str(event.get("name", "")).strip()
            }
            for stub in stubs:
                event_meta = catalog_by_name.get(str(stub.get("event", "")).strip())
                if event_meta:
                    self._enrich_stub_with_event_catalog(stub, event_meta)

        previous_report = load_previous_report(self.UPCOMING_REPORT_PATH)
        report = build_upcoming_scrape_report(
            stubs,
            page_reports,
            self._last_fetch_log,
            event_catalog=event_catalog,
            previous_report=previous_report,
        )
        save_report(report, self.UPCOMING_REPORT_PATH)
        self._last_upcoming_report = report

        print(
            f"[scraper] Parsed {len(stubs)} upcoming match cards from "
            f"{target_pages} schedule page(s)."
        )
        for line in summarize_report_lines(report):
            print(line)
        print(f"[scraper] Upcoming scrape report saved to {self.UPCOMING_REPORT_PATH}")
        return stubs

    def get_last_upcoming_report(self) -> dict[str, Any]:
        return dict(self._last_upcoming_report)

    def _schedule_page_url(self, page: int) -> str:
        if page <= 1:
            return f"{self.BASE}/matches"
        return f"{self.BASE}/matches/?page={page}"

    def _discover_schedule_page_count(self, soup: BeautifulSoup) -> int:
        page_numbers = self._extract_page_numbers(soup)
        return max(page_numbers) if page_numbers else 1

    def _extract_page_numbers(self, soup: BeautifulSoup) -> list[int]:
        numbers = {1}

        for node in soup.select(".action-container-pages .btn.mod-page, link[rel='next'], link[rel='last']"):
            href = node.get("href", "")
            if href:
                parsed = parse_qs(urlparse(href).query).get("page", [])
                if parsed and str(parsed[0]).isdigit():
                    numbers.add(int(parsed[0]))
                    continue

            text = _clean_text(node)
            if text.isdigit():
                numbers.add(int(text))

        return sorted(numbers)

    def _parse_schedule_page(
        self,
        soup: BeautifulSoup,
        *,
        page: int,
        page_url: str,
    ) -> tuple[list[dict[str, Any]], int]:
        root = soup.select_one("div.col.mod-1") or soup
        candidate_cards = root.select("a.match-item")
        parsed: list[dict[str, Any]] = []

        current_date = ""
        for child in root.find_all(recursive=False):
            classes = child.get("class") or []
            if child.name == "div" and "wf-label" in classes and "mod-large" in classes:
                current_date = _clean_text(child)
                continue

            if child.name != "div" or "wf-card" not in classes:
                continue

            for el in child.select("a.match-item"):
                stub = self._parse_upcoming_match_item(el, current_date)
                if not stub:
                    continue
                stub["schedule_page"] = page
                stub["schedule_page_url"] = page_url
                parsed.append(stub)

        if not parsed and candidate_cards:
            for el in candidate_cards:
                label = el.find_previous(
                    lambda tag: (
                        tag.name == "div"
                        and "wf-label" in (tag.get("class") or [])
                        and "mod-large" in (tag.get("class") or [])
                    )
                )
                stub = self._parse_upcoming_match_item(el, _clean_text(label))
                if not stub:
                    continue
                stub["schedule_page"] = page
                stub["schedule_page_url"] = page_url
                parsed.append(stub)

        return parsed, len(candidate_cards)

    def _parse_event_item(self, el: Tag, section_label: str) -> Optional[dict]:
        try:
            href = el.get("href", "")
            title = _clean_text(el.select_one(".event-item-title"))
            if not href or not title:
                return None

            event_id_match = re.search(r"/event/(\d+)/", href)
            event_id = event_id_match.group(1) if event_id_match else ""
            status = _clean_text(el.select_one(".event-item-desc-item-status")).lower()
            date_range = _clean_text(el.select_one(".event-item-desc-item.mod-dates"))
            start_date, end_date = parse_event_date_range(date_range, event_name=title)

            flag_el = el.select_one(".event-item-desc-item.mod-location .flag")
            flag_code = ""
            if flag_el:
                for klass in flag_el.get("class") or []:
                    if klass.startswith("mod-"):
                        flag_code = klass.removeprefix("mod-")
                        break

            metadata = infer_event_metadata(title)
            return {
                "event_id": event_id,
                "name": title,
                "event_raw": title,
                "event_url": urljoin(self.BASE, href),
                "event_status": status,
                "event_section": section_label,
                "event_date_range": date_range,
                "event_start_date": start_date,
                "event_end_date": end_date,
                "event_region_flag": flag_code,
                **metadata,
            }
        except Exception:
            return None

    def _enrich_stub_with_event_catalog(self, stub: dict[str, Any], event_meta: dict[str, Any]) -> None:
        stub.setdefault("event_url", event_meta.get("event_url", ""))
        stub["event_status"] = event_meta.get("event_status", "")
        stub["event_date_range"] = event_meta.get("event_date_range", "")
        stub["event_start_date"] = event_meta.get("event_start_date", "")
        stub["event_end_date"] = event_meta.get("event_end_date", "")
        if event_meta.get("event_region"):
            stub["event_region"] = event_meta.get("event_region", "")
        if event_meta.get("event_tier"):
            stub["event_tier"] = event_meta.get("event_tier", "")

    def _parse_match_item(self, el: Tag) -> Optional[dict]:
        try:
            href = el.get("href", "")
            match_id = _slug_id(href)
            if not match_id:
                return None

            teams  = el.select(".match-item-vs-team-name")
            scores = el.select(".match-item-vs-team-score")
            team_a = teams[0].get_text(strip=True) if len(teams) > 0 else ""
            team_b = teams[1].get_text(strip=True) if len(teams) > 1 else ""
            score_a = _safe_int(scores[0].get_text(strip=True)) if len(scores) > 0 else None
            score_b = _safe_int(scores[1].get_text(strip=True)) if len(scores) > 1 else None

            event_el = el.select_one(".match-item-event")
            event = event_el.get_text(" ", strip=True) if event_el else ""

            ts_el = el.select_one(".moment-tz-convert")
            date = ts_el["data-utc-ts"] if ts_el and ts_el.get("data-utc-ts") else ""

            return dict(
                match_id=match_id,
                url=f"{self.BASE}{href}",
                team_a=team_a,
                team_b=team_b,
                score_a=score_a,
                score_b=score_b,
                event=event,
                date=date,
            )
        except Exception:
            return None

    def _parse_upcoming_match_item(self, el: Tag, date_label: str) -> Optional[dict]:
        try:
            href = el.get("href", "")
            match_id = _slug_id(href)
            if not match_id:
                return None

            status_text = _clean_text(el.select_one(".ml-status")).lower()
            score_els = el.select(".match-item-vs-team-score")
            score_classes = [set(x.get("class") or []) for x in score_els]
            score_texts = [_clean_text(x) for x in score_els]

            explicit_upcoming = "upcoming" in status_text
            class_marked_upcoming = any("mod-upcoming" in classes for classes in score_classes)
            has_numeric_score = any(_safe_int(text) is not None for text in score_texts)
            has_placeholder_score = any(not text.strip("-\u2013\u2014 ") for text in score_texts)

            # Prefer the explicit "Upcoming" badge, but keep the placeholder-score
            # fallback because VLR has changed the score-card classes before.
            if not explicit_upcoming and not class_marked_upcoming:
                if has_numeric_score or not has_placeholder_score:
                    return None

            team_names = []
            for node in el.select(".match-item-vs-team-name")[:2]:
                team_text = _clean_text(node.select_one(".text-of")) or _clean_text(node)
                team_names.append(team_text)
            if len(team_names) < 2:
                return None

            time_label = _clean_text(el.select_one(".match-item-time"))
            eta_label = _clean_text(el.select_one(".ml-eta"))
            event_text = _clean_text(el.select_one(".match-item-event"))
            event_series = _clean_text(el.select_one(".match-item-event-series"))
            event_name = event_text
            if event_series and event_text.startswith(event_series):
                event_name = event_text[len(event_series):].strip(" -\u2013\u2014")

            match_date, match_datetime = _parse_schedule_datetime(date_label, time_label)
            event_metadata = infer_event_metadata(event_name or event_text)

            return {
                "match_id": match_id,
                "match_url": urljoin(self.BASE, href),
                "team_a": team_names[0],
                "team_b": team_names[1],
                "match_date": match_date,
                "match_time": time_label,
                "match_datetime": match_datetime,
                "match_eta": eta_label,
                "date_label": _clean_schedule_date_label(date_label) or date_label,
                "event": event_name or event_text,
                "event_raw": event_text,
                "event_series": event_series,
                "stage": event_series or "group",
                "status": status_text or "upcoming",
                **event_metadata,
            }
        except Exception:
            return None

    # ── match detail ──────────────────────────────────────────────────────────

    def get_match_detail(self, match_id: str, url: Optional[str] = None) -> Optional[dict]:
        """
        Returns full match detail:
          match_id, team_a, team_b, score_a, score_b, date, event, stage, bo_type,
          maps: [{map_number, map_name, score_a, score_b, winner_side}]
          player_stats: [{player, team_side, agent, acs, kills, deaths, assists,
                          kast, adr, hs_pct, fk, fd, map_name}]
          map_rounds: [{map_number, round_number, winning_team_side, winning_side,
                        score_a_after, score_b_after, win_type}]
        """
        if not url:
            url = f"{self.BASE}/{match_id}/"
        try:
            soup = self._soup(url)
        except requests.HTTPError:
            return None

        detail: dict = {
            "match_id": match_id,
            "url": url,
            "maps": [],
            "player_stats": [],
            "map_rounds": [],
        }

        # header ─────────────────────────────────────────────────────────────
        header = soup.select_one(".match-header")
        if header:
            team_names = header.select(".match-header-link-name .wf-title-med")
            detail["team_a"] = team_names[0].get_text(strip=True) if len(team_names) > 0 else ""
            detail["team_b"] = team_names[1].get_text(strip=True) if len(team_names) > 1 else ""

            score_el = header.select_one(".match-header-vs-score .js-spoiler")
            if score_el:
                raw = score_el.get_text(strip=True)
                parts = re.split(r"\s*[:\-]\s*", raw)
                detail["score_a"] = _safe_int(parts[0]) if len(parts) > 0 else None
                detail["score_b"] = _safe_int(parts[1]) if len(parts) > 1 else None

            ts_el = header.select_one(".moment-tz-convert")
            detail["date"] = ts_el["data-utc-ts"] if ts_el and ts_el.get("data-utc-ts") else ""

            event_link = header.select_one(".match-header-event")
            if event_link:
                href = event_link.get("href", "")
                detail["event_url"] = urljoin(self.BASE, href) if href else ""
                event_id_match = re.search(r"/event/(\d+)/", href)
                detail["event_id"] = event_id_match.group(1) if event_id_match else ""

                series_el = event_link.select_one(".match-header-event-series")
                detail["stage"] = _clean_text(series_el)

                event_name = ""
                text_wrapper = None
                for child in event_link.find_all("div", recursive=False):
                    if child.find("div"):
                        text_wrapper = child
                        break

                if text_wrapper:
                    for child in text_wrapper.find_all("div", recursive=False):
                        if child == series_el:
                            continue
                        text = _clean_text(child)
                        if text:
                            event_name = text
                            break

                if not event_name:
                    event_name = _clean_text(event_link)
                    if detail["stage"]:
                        event_name = clean_event_name = event_name.replace(detail["stage"], "", 1).strip()
                        event_name = clean_event_name

                detail["event"] = event_name

        # infer bo_type from score
        sa = detail.get("score_a") or 0
        sb = detail.get("score_b") or 0
        total = sa + sb
        if total <= 1:
            detail["bo_type"] = 1
        elif total <= 3:
            detail["bo_type"] = 3
        else:
            detail["bo_type"] = 5

        # map scores ──────────────────────────────────────────────────────────
        map_number = 0
        for game_div in soup.select(".vm-stats-game[data-game-id]"):
            if str(game_div.get("data-game-id", "")).strip().lower() == "all":
                continue
            map_number += 1
            m = self._parse_map_score(game_div, map_number)
            if m:
                detail["maps"].append(m)

        detail["map_rounds"] = self._parse_all_round_history(
            soup,
            detail.get("team_a", ""),
            detail.get("team_b", ""),
        )

        # player stats ────────────────────────────────────────────────────────
        detail["player_stats"] = self._parse_all_player_stats(
            soup,
            detail.get("team_a", ""),
            detail.get("team_b", ""),
        )

        return detail

    def _parse_map_score(self, game_div: Tag, map_number: int) -> Optional[dict]:
        try:
            map_name = self._extract_map_name(game_div)
            if not map_name:
                return None

            scores = game_div.select(".score")
            score_a = _safe_int(scores[0].get_text(strip=True)) if len(scores) > 0 else None
            score_b = _safe_int(scores[1].get_text(strip=True)) if len(scores) > 1 else None

            return dict(
                map_number=map_number,
                map_name=map_name,
                score_a=score_a,
                score_b=score_b,
            )
        except Exception:
            return None

    def _extract_map_name(self, game_div: Tag) -> str:
        map_el = game_div.select_one(".map")
        if not map_el:
            return ""
        return _normalize_map_name(" ".join(map_el.stripped_strings))

    def _parse_all_player_stats(
        self,
        soup: BeautifulSoup,
        team_a_name: str,
        team_b_name: str,
    ) -> list[dict]:
        """
        Parses every stats table on the match page.
        Tables appear once per game tab; we tag each row with the game's map name.
        """
        stats: list[dict] = []

        map_number = 0
        for game_div in soup.select(".vm-stats-game[data-game-id]"):
            if str(game_div.get("data-game-id", "")).strip().lower() == "all":
                continue

            map_number += 1
            map_name = self._extract_map_name(game_div)
            if not map_name:
                continue

            # Each game section has two team tables
            team_tables = game_div.select(".wf-table-inset.mod-overview")
            for table_index, team_table in enumerate(team_tables[:2]):
                team_label = team_a_name if table_index == 0 else team_b_name

                for row in team_table.select("tbody tr"):
                    stat = self._parse_player_row(
                        row,
                        map_name=map_name,
                        map_number=map_number,
                        team_label=team_label,
                    )
                    if stat:
                        stats.append(stat)

        return stats

    def _parse_player_row(
        self,
        row: Tag,
        *,
        map_name: str,
        map_number: int,
        team_label: str,
    ) -> Optional[dict]:
        try:
            cells = row.find_all("td", recursive=False)
            if len(cells) < 13:
                return None

            name_el = cells[0].select_one(".text-of")
            player = name_el.get_text(strip=True) if name_el else _clean_text(cells[0])
            if not player:
                return None

            flag_el = cells[0].select_one(".flag")
            country = flag_el.get("title", "").strip() if flag_el else ""

            agent_img = cells[1].select_one("img") if len(cells) > 1 else None
            agent = (
                str(agent_img.get("title", "") or agent_img.get("alt", "")).strip().title()
                if agent_img else ""
            )

            rating = _safe_float(_primary_side_text(cells[2]))
            acs = _safe_float(_primary_side_text(cells[3]))
            kills = _safe_int(_primary_side_text(cells[4]))
            deaths = _safe_int(_primary_side_text(cells[5]))
            assists = _safe_int(_primary_side_text(cells[6]))
            plus_minus = _safe_int(_primary_side_text(cells[7]))
            kast = _safe_float(_primary_side_text(cells[8]))
            adr = _safe_float(_primary_side_text(cells[9]))
            headshot_pct = _safe_float(_primary_side_text(cells[10]))
            fk = _safe_int(_primary_side_text(cells[11]))
            fd = _safe_int(_primary_side_text(cells[12]))

            kd_ratio = round(kills / deaths, 3) if kills is not None and deaths else None

            return dict(
                player=player,
                country=country,
                team_label=team_label,
                agent=agent,
                map_name=map_name,
                map_number=map_number,
                rating=rating,
                acs=acs,
                kills=kills,
                deaths=deaths,
                assists=assists,
                plus_minus=plus_minus,
                kd_ratio=kd_ratio,
                kast=kast,
                adr=adr,
                headshot_pct=headshot_pct,
                fk=fk,
                fd=fd,
            )
        except Exception:
            return None

    def _parse_all_round_history(
        self,
        soup: BeautifulSoup,
        team_a_name: str,
        team_b_name: str,
    ) -> list[dict[str, Any]]:
        rounds: list[dict[str, Any]] = []
        map_number = 0
        for game_div in soup.select(".vm-stats-game[data-game-id]"):
            if str(game_div.get("data-game-id", "")).strip().lower() == "all":
                continue
            map_number += 1
            map_name = self._extract_map_name(game_div)
            rounds.extend(
                self._parse_round_history(
                    game_div,
                    map_number=map_number,
                    map_name=map_name,
                    team_a_name=team_a_name,
                    team_b_name=team_b_name,
                )
            )
        return rounds

    def _parse_round_history(
        self,
        game_div: Tag,
        *,
        map_number: int,
        map_name: str,
        team_a_name: str,
        team_b_name: str,
    ) -> list[dict[str, Any]]:
        row = game_div.select_one(".vlr-rounds-row")
        if not row:
            return []

        rounds: list[dict[str, Any]] = []
        cells = row.select(".vlr-rounds-row-col")
        for cell in cells[1:]:
            round_number = _safe_int(_clean_text(cell.select_one(".rnd-num")))
            if round_number is None:
                continue

            winning_team_side = ""
            winning_side = ""
            win_type = ""
            for idx, square in enumerate(cell.select(".rnd-sq")[:2]):
                classes = set(square.get("class") or [])
                if "mod-win" not in classes:
                    continue
                winning_team_side = "a" if idx == 0 else "b"
                if "mod-t" in classes:
                    winning_side = "T"
                elif "mod-ct" in classes:
                    winning_side = "CT"

                icon = square.select_one("img")
                if icon:
                    src = str(icon.get("src", "")).strip()
                    win_type = Path(urlparse(src).path).stem
                break

            if not winning_team_side:
                continue

            score_a_after = None
            score_b_after = None
            title = str(cell.get("title", "")).strip()
            score_match = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", title)
            if score_match:
                score_a_after = _safe_int(score_match.group(1))
                score_b_after = _safe_int(score_match.group(2))

            rounds.append({
                "map_number": map_number,
                "map_name": map_name,
                "round_number": round_number,
                "winning_team_side": winning_team_side,
                "winning_team_label": team_a_name if winning_team_side == "a" else team_b_name,
                "winning_side": winning_side,
                "win_type": win_type,
                "score_a_after": score_a_after,
                "score_b_after": score_b_after,
            })

        return rounds
