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

    # ── 2025 Kickoff ──────────────────────────────────────────────────────────
    "vct_2025_kickoff_americas":        "2300",
    "vct_2025_kickoff_emea":            "2301",
    "vct_2025_kickoff_pacific":         "2302",
    "vct_2025_kickoff_cn":              "2303",

    # ── 2025 International ────────────────────────────────────────────────────
    "vct_2025_masters_bangkok":         "2310",
    "vct_2025_masters_toronto":         "2320",
    "vct_2025_champions":               "2400",

    # ── 2025 Regional Leagues ─────────────────────────────────────────────────
    "vct_2025_americas_league":         "2350",
    "vct_2025_emea_league":             "2351",
    "vct_2025_pacific_league":          "2352",
    "vct_2025_cn_league":               "2353",

    # ── 2026 ──  (fill in when announced) ────────────────────────────────────
    # "vct_2026_kickoff": "XXXX",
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
    # 2025
    "vct_2025_kickoff_americas",
    "vct_2025_kickoff_emea",
    "vct_2025_kickoff_pacific",
    "vct_2025_kickoff_cn",
    "vct_2025_masters_bangkok",
    "vct_2025_masters_toronto",
    "vct_2025_americas_league",
    "vct_2025_emea_league",
    "vct_2025_pacific_league",
    "vct_2025_cn_league",
    "vct_2025_champions",
]

ACTIVE_MAP_POOL = [
    "Abyss", "Ascent", "Bind", "Haven",
    "Icebox", "Lotus", "Pearl", "Split", "Sunset",
]
