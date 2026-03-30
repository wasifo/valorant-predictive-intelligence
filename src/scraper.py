"""
VLR.gg HTML scraper.

Fetches completed match listings and full match detail pages.
All raw HTML is cached to data_raw/html_cache/ to avoid re-fetching.
"""
from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, Tag

import config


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


def _parse_schedule_datetime(date_label: str, time_label: str) -> tuple[str, str]:
    if not date_label:
        return "", ""
    if not time_label:
        return date_label, ""
    try:
        dt = datetime.strptime(
            f"{date_label} {time_label}",
            "%a, %B %d, %Y %I:%M %p",
        )
        return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return date_label, ""


# ── scraper class ─────────────────────────────────────────────────────────────

class VLRScraper:
    BASE = config.VLR_BASE_URL

    def __init__(self, delay: float = config.SCRAPE_DELAY, use_cache: bool = True):
        self._delay = delay
        self._use_cache = use_cache
        self._cache = Path(config.DATA_RAW) / "html_cache"
        self._cache.mkdir(parents=True, exist_ok=True)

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

    def _fetch(self, url: str, bust_cache: bool = False) -> str:
        key = hashlib.md5(url.encode()).hexdigest()
        cache_file = self._cache / f"{key}.html"

        if self._use_cache and not bust_cache and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

        time.sleep(self._delay)
        resp = self._session.get(url, timeout=20)
        resp.raise_for_status()
        html = resp.text
        cache_file.write_text(html, encoding="utf-8")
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

    def get_upcoming_match_stubs(self, pages: int = 1, bust_cache: bool = True) -> list[dict]:
        """
        Returns structured stubs for upcoming matches from the public /matches schedule.

        Fields include:
          match_id, match_url, team_a, team_b,
          match_date, match_time, match_datetime,
          event, event_series, stage, status
        """
        stubs: list[dict] = []

        for page in range(1, pages + 1):
            suffix = "" if page == 1 else f"?page={page}"
            url = f"{self.BASE}/matches{suffix}"
            soup = self._soup(url, bust_cache=bust_cache)
            root = soup.select_one("div.col.mod-1") or soup
            page_cards = root.select("a.match-item")

            print(f"[scraper] Fetched {url} successfully.")
            print(f"[scraper] Found {len(page_cards)} candidate match cards on schedule page {page}.")

            current_date = ""
            for child in root.find_all(recursive=False):
                classes = child.get("class") or []
                if child.name == "div" and "wf-label" in classes and "mod-large" in classes:
                    current_date = child.get_text(" ", strip=True)
                    continue

                if child.name != "div" or "wf-card" not in classes:
                    continue

                for el in child.select("a.match-item"):
                    stub = self._parse_upcoming_match_item(el, current_date)
                    if stub:
                        stubs.append(stub)

        print(f"[scraper] Parsed {len(stubs)} upcoming match cards from {pages} schedule page(s).")
        return stubs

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
            event_text = _clean_text(el.select_one(".match-item-event"))
            event_series = _clean_text(el.select_one(".match-item-event-series"))
            event_name = event_text
            if event_series and event_text.startswith(event_series):
                event_name = event_text[len(event_series):].strip(" -\u2013\u2014")

            match_date, match_datetime = _parse_schedule_datetime(date_label, time_label)

            return {
                "match_id": match_id,
                "match_url": urljoin(self.BASE, href),
                "team_a": team_names[0],
                "team_b": team_names[1],
                "match_date": match_date,
                "match_time": time_label,
                "match_datetime": match_datetime,
                "date_label": date_label,
                "event": event_name or event_text,
                "event_series": event_series,
                "stage": event_series or "group",
                "status": status_text or "upcoming",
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
                          kast, adr, fk, fd, map_name}]
        """
        if not url:
            url = f"{self.BASE}/{match_id}/"
        try:
            soup = self._soup(url)
        except requests.HTTPError:
            return None

        detail: dict = {"match_id": match_id, "url": url, "maps": [], "player_stats": []}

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

            series_el = header.select_one(".match-header-event-series")
            detail["event"] = series_el.get_text(strip=True) if series_el else ""

            stage_el = header.select_one(".match-header-event > div:last-child")
            detail["stage"] = stage_el.get_text(strip=True) if stage_el else ""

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
        for i, game_div in enumerate(soup.select(".vm-stats-game[data-game-id]")):
            m = self._parse_map_score(game_div, i + 1)
            if m:
                detail["maps"].append(m)

        # player stats ────────────────────────────────────────────────────────
        detail["player_stats"] = self._parse_all_player_stats(soup)

        return detail

    def _parse_map_score(self, game_div: Tag, map_number: int) -> Optional[dict]:
        try:
            map_name_el = game_div.select_one(".map span:not(.mod-muted)")
            if not map_name_el:
                return None
            map_name = map_name_el.get_text(strip=True)
            if not map_name or map_name.lower() in ("tbd", ""):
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

    def _parse_all_player_stats(self, soup: BeautifulSoup) -> list[dict]:
        """
        Parses every stats table on the match page.
        Tables appear once per game tab; we tag each row with the game's map name.
        """
        stats: list[dict] = []

        for game_div in soup.select(".vm-stats-game[data-game-id]"):
            map_name_el = game_div.select_one(".map span:not(.mod-muted)")
            map_name = map_name_el.get_text(strip=True) if map_name_el else "all"

            # Each game section has two team tables
            for team_table in game_div.select(".wf-table-inset.mod-overview"):
                # Determine which team (A or B) by position
                team_side_els = game_div.select(".team")
                # try to get team name from table header
                thead_team = team_table.find_previous("div", class_=re.compile(r"vm-stats-game-team"))
                team_label = ""
                if thead_team:
                    name_el = thead_team.select_one(".team-name")
                    team_label = name_el.get_text(strip=True) if name_el else ""

                for row in team_table.select("tbody tr"):
                    stat = self._parse_player_row(row, map_name, team_label)
                    if stat:
                        stats.append(stat)

        return stats

    def _parse_player_row(self, row: Tag, map_name: str, team_label: str) -> Optional[dict]:
        try:
            cells = row.select("td")
            if len(cells) < 7:
                return None

            name_el = cells[0].select_one(".text-of")
            player = name_el.get_text(strip=True) if name_el else cells[0].get_text(strip=True)
            if not player:
                return None

            agent_img = cells[1].select_one("img") if len(cells) > 1 else None
            agent = agent_img.get("alt", "") if agent_img else ""

            acs     = _safe_float(cells[2].get_text(strip=True)) if len(cells) > 2 else None
            kills   = _safe_int(cells[3].get_text(strip=True))   if len(cells) > 3 else None

            # deaths cell may have nested spans
            if len(cells) > 4:
                d_text = cells[4].get_text(strip=True)
                # strip away +/- suffix like "15+3"
                d_text = re.split(r"[+\-]", d_text)[0]
                deaths = _safe_int(d_text)
            else:
                deaths = None

            assists = _safe_int(cells[5].get_text(strip=True)) if len(cells) > 5 else None
            kast    = _safe_float(cells[6].get_text(strip=True)) if len(cells) > 6 else None
            adr     = _safe_float(cells[7].get_text(strip=True)) if len(cells) > 7 else None
            fk      = _safe_int(cells[8].get_text(strip=True))   if len(cells) > 8 else None
            fd      = _safe_int(cells[9].get_text(strip=True))   if len(cells) > 9 else None

            kd_ratio = round(kills / deaths, 3) if kills is not None and deaths else None

            return dict(
                player=player,
                team_label=team_label,
                agent=agent,
                map_name=map_name,
                acs=acs,
                kills=kills,
                deaths=deaths,
                assists=assists,
                kd_ratio=kd_ratio,
                kast=kast,
                adr=adr,
                fk=fk,
                fd=fd,
            )
        except Exception:
            return None
