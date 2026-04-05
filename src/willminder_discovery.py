from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).parent.parent / "data"
CATALOG_JSON_PATH = DATA_DIR / "willminder_post_catalog.json"
CATALOG_CSV_PATH = DATA_DIR / "willminder_post_catalog.csv"


DISCOVERED_POSTS: list[dict[str, Any]] = [
    {
        "post_id": "indexed-2024-05-04-emea-top-rated",
        "source_url": "https://arena.rtp.pt/tomaszy-destaque-vct-emea/",
        "post_date": "2024-05-04",
        "post_text": "Top Rated players from VCT EMEA Stage 1 Regular Season | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "leaderboard",
        "stat_family": "player_performance",
        "metric_name": "rating",
        "entity_type": "player",
        "breakdown_type": "top_10_leaderboard",
        "qualifier_rule": "",
        "scope_label": "VCT EMEA Stage 1 Regular Season",
        "parse_confidence": 0.92,
        "notes": "Recovered from indexed article quoting the tweet. Also highlights ACS and KAST for headline players."
    },
    {
        "post_id": "indexed-2024-03-08-kickoff-pistol-win-rate",
        "source_url": "https://valorantzone.gg/noticia/loud-chega-ao-masters-madrid-sendo-a-equipe-com-melhor-desempenho-em-rounds-pistols/",
        "post_date": "2024-03-08",
        "post_text": "Top teams in pistol round win rate at Kickoff | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "leaderboard",
        "stat_family": "side_specific_team",
        "metric_name": "pistol_win_pct",
        "entity_type": "team",
        "breakdown_type": "top_10_leaderboard",
        "qualifier_rule": "",
        "scope_label": "VCT Kickoff 2024",
        "parse_confidence": 0.95,
        "notes": "Indexed article includes quoted tweet text and article-level interpretation for LOUD and FPX."
    },
    {
        "post_id": "indexed-2024-08-26-champions-clutch",
        "source_url": "https://gamearena.gg/esports/valorant/champions-2024-nobody-clutch/",
        "post_date": "2024-08-26",
        "post_text": "Top players in Clutch% (filtered to 1v1, 1v2, and 1v3 situations) at Valorant Champions 2024 | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "leaderboard",
        "stat_family": "clutch_performance",
        "metric_name": "clutch_pct",
        "entity_type": "player",
        "breakdown_type": "filtered_top_leaderboard",
        "qualifier_rule": "Minimum 15 clutch attempts; 1v1, 1v2, and 1v3 only",
        "scope_label": "Valorant Champions 2024",
        "parse_confidence": 0.96,
        "notes": "Strong indexed evidence of clutch percentage stat card and qualifier rule."
    },
    {
        "post_id": "indexed-2024-06-08-shanghai-grand-final-wo0t",
        "source_url": "https://bo3.gg/valorant/news/wo0t-becomes-the-first-vct-player-to-achieve-100-first-kills-on-the-international-stage",
        "post_date": "2024-06-08",
        "post_text": "Heading into the Grand Final of Masters Shanghai, @WootVL is #1 in ACS, ADR, KPR, First Kills, First Blood Success Rate, and K/D.",
        "image_url": "",
        "media_present": True,
        "stat_type": "player_spotlight",
        "stat_family": "entry_first_blood",
        "metric_name": "first_blood_success_rate",
        "entity_type": "player",
        "breakdown_type": "single_player_spotlight",
        "qualifier_rule": "First Blood Success Rate filtered to minimum 50 attempts",
        "scope_label": "Masters Shanghai 2024",
        "parse_confidence": 0.98,
        "notes": "Multi-metric spotlight card combining ACS, ADR, KPR, First Kills, FB success, and K/D."
    },
    {
        "post_id": "indexed-2024-09-08-classic-kills",
        "source_url": "https://bo3.gg/tr/valorant/news/statistics-of-classic-skins-in-vct-teams-caught-the-attention-of-the-valorant-community",
        "post_date": "2024-09-08",
        "post_text": "These were the teams with the most Classic kills during the 2024 season | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "leaderboard",
        "stat_family": "fragging_volume",
        "metric_name": "classic_kills",
        "entity_type": "team",
        "breakdown_type": "seasonal_top_leaderboard",
        "qualifier_rule": "",
        "scope_label": "2024 season",
        "parse_confidence": 0.91,
        "notes": "Weapon-specific team kill leaderboard. Useful for stat-card styling, not supported by current DB."
    },
    {
        "post_id": "indexed-2024-03-09-kickoff-retake-success",
        "source_url": "https://valorantnews.jp/archives/82620",
        "post_date": "2024-03-09",
        "post_text": "Top teams in retake success rate at Kickoff | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "leaderboard",
        "stat_family": "side_specific_team",
        "metric_name": "retake_success_rate",
        "entity_type": "team",
        "breakdown_type": "top_10_leaderboard",
        "qualifier_rule": "",
        "scope_label": "VCT Kickoff 2024",
        "parse_confidence": 0.83,
        "notes": "Recovered from indexed search result snippet rather than full open page. Indicates recurring team tactical-success format."
    },
    {
        "post_id": "indexed-2023-07-17-americas-lcq-day-performers",
        "source_url": "https://www.betus.com.pa/esports/news/keznit-continues-to-carry-latam-in-what-could-be-a-miracle-lcq-run-07-18-2023/",
        "post_date": "2023-07-17",
        "post_text": "Top players from todays Americas LCQ games | @INSTALOCKnet",
        "image_url": "",
        "media_present": True,
        "stat_type": "daily_recap",
        "stat_family": "event_day_performance",
        "metric_name": "event_day_rating",
        "entity_type": "player",
        "breakdown_type": "event_day_top_performers",
        "qualifier_rule": "",
        "scope_label": "Americas LCQ daily slate",
        "parse_confidence": 0.87,
        "notes": "Confirms daily-event recap cards are part of the public stat-post format family."
    }
]


def save_willminder_catalog() -> list[dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CATALOG_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(DISCOVERED_POSTS, f, indent=2)
    with CATALOG_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(DISCOVERED_POSTS[0].keys()))
        writer.writeheader()
        writer.writerows(DISCOVERED_POSTS)
    return DISCOVERED_POSTS


def summarize_catalog_lines(catalog: list[dict[str, Any]] | None = None) -> list[str]:
    rows = catalog or DISCOVERED_POSTS
    families = sorted({row["stat_family"] for row in rows})
    metric_names = sorted({row["metric_name"] for row in rows})
    return [
        f"[willminder] Cataloged {len(rows)} indexed/public stat posts.",
        f"[willminder] Families discovered: {', '.join(families)}",
        f"[willminder] Metrics discovered: {', '.join(metric_names)}",
        f"[willminder] Saved JSON → {CATALOG_JSON_PATH}",
        f"[willminder] Saved CSV  → {CATALOG_CSV_PATH}",
    ]
