from pathlib import Path

BASE_DIR = Path(__file__).parent

DB_PATH        = BASE_DIR / "data_clean" / "valorant.db"
DATA_RAW       = BASE_DIR / "data_raw"
DATA_CLEAN     = BASE_DIR / "data_clean"
FEATURES_DIR   = BASE_DIR / "features"
MODELS_DIR     = BASE_DIR / "models"

# ── Elo ──────────────────────────────────────────────────────────────────────
ELO_K_FACTOR     = 32       # match-level K
ELO_MAP_K_FACTOR = 24       # map-level K
ELO_INITIAL      = 1500.0

# ── Feature engineering ──────────────────────────────────────────────────────
RECENT_N = [5, 10, 20]      # rolling windows for win-rate / round-diff

# ── Model training ───────────────────────────────────────────────────────────
RANDOM_STATE = 42
CV_FOLDS     = 5

# ── Scraping ─────────────────────────────────────────────────────────────────
VLR_BASE_URL  = "https://www.vlr.gg"
SCRAPE_DELAY  = 1.5   # seconds between requests (be respectful)
MAX_PAGES     = 100   # max completed-match listing pages to crawl

# ── Pipeline status constants ─────────────────────────────────────────────────
class PipelineStatus:
    EMPTY                = "EMPTY"
    BOOTSTRAPPING        = "BOOTSTRAPPING"
    BUILDING_FEATURES    = "BUILDING_FEATURES"
    TRAINING             = "TRAINING"
    GENERATING_PREDICTIONS = "GENERATING_PREDICTIONS"
    READY                = "READY"
    UPDATING             = "UPDATING"
    ERROR                = "ERROR"

# ── VCT Event IDs on VLR.gg ──────────────────────────────────────────────────
# Ordered chronologically. The backfill iterates this dict in order.
# IDs marked "(verify)" were cross-referenced but VLR may renumber — if an
# event returns no matches the ingestor skips it gracefully.
VCT_EVENT_IDS: dict[str, str] = {

    # ── 2021 International ────────────────────────────────────────────────────
    # VCT 2021 had Stage 1/2/3 with regional qualifiers + international LAN events
    "vct_2021_stage1_masters":          "489",   # Masters Iceland (online)
    "vct_2021_stage2_masters_reykjavik":"623",   # First LAN — Reykjavik
    "vct_2021_stage3_masters_berlin":   "679",   # Masters Berlin
    "vct_2021_champions_berlin":        "778",   # Champions 2021 — Berlin

    # ── 2022 International ────────────────────────────────────────────────────
    "vct_2022_stage1_masters_reykjavik":"1001",  # Masters Reykjavik 2022
    "vct_2022_stage2_masters_copenhagen":"1093", # Masters Copenhagen
    "vct_2022_champions_istanbul":      "1121",  # Champions Istanbul

    # ── 2023 International ────────────────────────────────────────────────────
    "vct_2023_masters_tokyo":           "1198",
    "vct_2023_champions_la":            "1199",

    # ── 2024 Kickoff ──────────────────────────────────────────────────────────
    "vct_2024_kickoff_americas":        "2002",
    "vct_2024_kickoff_emea":            "2003",
    "vct_2024_kickoff_pacific":         "2004",
    "vct_2024_kickoff_cn":              "2005",

    # ── 2024 International ────────────────────────────────────────────────────
    "vct_2024_masters_madrid":          "2093",
    "vct_2024_masters_shanghai":        "2094",
    "vct_2024_champions_london":        "2095",

    # ── 2024 Regional Leagues ─────────────────────────────────────────────────
    "vct_2024_americas_league":         "2097",
    "vct_2024_emea_league":             "2096",
    "vct_2024_pacific_league":          "2098",
    "vct_2024_cn_league":               "2099",

    # ── 2025 Stage 1 (regional leagues, ~Mar–May 2025) ────────────────────────
    # Previous IDs (2300–2353) were wrong — pointed to non-VCT events.
    # Correct IDs verified against VLR.gg event pages April 2026.
    "vct_2025_americas_stage1":         "2347",   # VCT 2025: Americas Stage 1
    "vct_2025_emea_stage1":             "2380",   # VCT 2025: EMEA Stage 1
    "vct_2025_pacific_stage1":          "2379",   # VCT 2025: Pacific Stage 1
    "vct_2025_cn_stage1":               "2359",   # VCT 2025: China Stage 1

    # ── 2025 Mid-Season ───────────────────────────────────────────────────────
    "vct_2025_esports_world_cup":       "2449",   # Esports World Cup 2025 (MIBR/VCT teams)

    # ── 2025 Stage 2 (regional leagues, ~Jul–Sep 2025) ────────────────────────
    "vct_2025_americas_stage2":         "2501",   # VCT 2025: Americas Stage 2
    "vct_2025_emea_stage2":             "2498",   # VCT 2025: EMEA Stage 2
    "vct_2025_pacific_stage2":          "2500",   # VCT 2025: Pacific Stage 2
    "vct_2025_cn_stage2":               "2499",   # VCT 2025: China Stage 2

    # ── 2026 Kickoffs (~Jan–Feb 2026) ─────────────────────────────────────────
    "vct_2026_kickoff_americas":        "2682",   # VCT 2026: Americas Kickoff
    # EMEA/Pacific/CN kickoffs: IDs TBD — add once confirmed

    # ── 2026 Stage 1 (ongoing ~Apr–May 2026) ─────────────────────────────────
    "vct_2026_americas_stage1":         "2860",   # VCT 2026: Americas Stage 1
    "vct_2026_emea_stage1":             "2863",   # VCT 2026: EMEA Stage 1
    "vct_2026_pacific_stage1":          "2775",   # VCT 2026: Pacific Stage 1
    "vct_2026_cn_stage1":               "2864",   # VCT 2026: China Stage 1
}

# Subset used for the initial historical backfill (priority order).
# Focuses on international events which have the most data and signal.
# Regional leagues are included from 2024 onward when format stabilised.
VCT_BACKFILL_PRIORITY: list[str] = [
    # 2021
    "vct_2021_stage2_masters_reykjavik",
    "vct_2021_stage3_masters_berlin",
    "vct_2021_champions_berlin",
    # 2022
    "vct_2022_stage1_masters_reykjavik",
    "vct_2022_stage2_masters_copenhagen",
    "vct_2022_champions_istanbul",
    # 2023
    "vct_2023_masters_tokyo",
    "vct_2023_champions_la",
    # 2024 (full season)
    "vct_2024_kickoff_americas",
    "vct_2024_kickoff_emea",
    "vct_2024_kickoff_pacific",
    "vct_2024_kickoff_cn",
    "vct_2024_masters_madrid",
    "vct_2024_americas_league",
    "vct_2024_emea_league",
    "vct_2024_pacific_league",
    "vct_2024_cn_league",
    "vct_2024_masters_shanghai",
    "vct_2024_champions_london",
    # 2025 Stage 1
    "vct_2025_americas_stage1",
    "vct_2025_emea_stage1",
    "vct_2025_pacific_stage1",
    "vct_2025_cn_stage1",
    # 2025 Mid-Season
    "vct_2025_esports_world_cup",
    # 2025 Stage 2
    "vct_2025_americas_stage2",
    "vct_2025_emea_stage2",
    "vct_2025_pacific_stage2",
    "vct_2025_cn_stage2",
    # 2026 Kickoffs
    "vct_2026_kickoff_americas",
    # 2026 Stage 1
    "vct_2026_americas_stage1",
    "vct_2026_emea_stage1",
    "vct_2026_pacific_stage1",
    "vct_2026_cn_stage1",
]

ACTIVE_MAP_POOL = [
    "Abyss", "Ascent", "Bind", "Haven",
    "Icebox", "Lotus", "Pearl", "Split", "Sunset",
]
