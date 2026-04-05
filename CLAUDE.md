# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the App

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit dashboard (always use headless to suppress email prompt)
python -m streamlit run app/main.py --server.headless=true --server.port=8501

# Kill a process occupying port 8501 on macOS/Linux
pkill -f "streamlit run app/main.py"
```

## CLI Pipeline Commands

`run_pipeline.py` is the headless entry point for all pipeline operations:

```bash
python run_pipeline.py init                                    # full VCT historical backfill
python run_pipeline.py ingest --pages 10                       # recent completed matches
python run_pipeline.py ingest --event vct_2025_masters_bangkok # single VCT event by config key
python run_pipeline.py elo                                     # recompute all Elo ratings
python run_pipeline.py features                                # rebuild feature matrix
python run_pipeline.py train                                   # train all 3 model families
python run_pipeline.py evaluate                                # holdout metrics + calibration
python run_pipeline.py predict "Team A" "Team B"               # single match prediction
python run_pipeline.py predict-upcoming                        # predict all upcoming VLR matches
python run_pipeline.py full --pages 5                          # ingest+elo+features+train+predict
python run_pipeline.py leaderboard --top 20                    # Elo rankings table
```

## Architecture

### Data Flow

```
VLR.gg HTML  →  src/scraper.py  →  src/ingest.py  →  SQLite DB (data_clean/valorant.db)
                                                          ↓
                                                    src/elo.py  (elo_ratings table)
                                                          ↓
                                                    src/features.py  →  features/features.parquet
                                                          ↓
                                                    src/train.py  →  models/best_model.pkl
                                                          ↓
                                                    src/predict.py  →  data_clean/predictions_latest.csv
                                                          ↓
                                                    src/daily_intel.py  →  daily_intel_posts table
```

### Key Modules

- **`config.py`** — single source of truth for all paths, thresholds, Elo K-factors, and the canonical `VCT_EVENT_IDS` / `VCT_BACKFILL_PRIORITY` event lists. `PipelineStatus` constants class lives here.
- **`src/database.py`** — SQLite schema (WAL mode, FK enforcement) and `db_conn()` context manager. All tables are created idempotently via `initialize_db()`. Includes `daily_intel_posts` table.
- **`src/scraper.py`** — `VLRScraper` fetches VLR.gg HTML, caches raw pages to `data_raw/html_cache/` by MD5-hashed URL. `SCRAPE_DELAY=1.5s` between requests.
- **`src/ingest.py`** — `Ingestor` turns scraped stubs/details into DB rows. `ingest_event(event_id)` for a full VCT event; `ingest_recent_pages(n)` for maintenance. Uses `INSERT OR IGNORE` so reruns are safe.
- **`src/elo.py`** — `compute_overall_elo()` and `compute_map_elo()` are **fully independent and idempotent**: each scopes its DELETE to `WHERE map_name = 'overall'` or `WHERE map_name != 'overall'` respectively. Never delete `WHERE 1=1`.
- **`src/features.py`** — `build_feature_matrix()` builds one row per completed match with per-team Elo, rolling win-rates (windows: 5/10/20), ACS/KD/ADR averages, roster stability, and `elo_diff`. `EXCLUDE_COLS` and `get_feature_cols()` are the contract between features and training.
- **`src/train.py`** — `train_all(df)` trains LR, RF, and XGBoost with walk-forward CV (time-ordered, no leakage). Best model by log-loss is saved to `models/best_model.pkl` as a joblib bundle: `{model, model_name, feature_cols, results}`.
- **`src/predict.py`** — loads `best_model.pkl`, constructs live feature vectors for upcoming matches using `_team_features()`, returns win probabilities. Falls back to Elo-only if model missing.
- **`src/auto_pipeline.py`** — high-level orchestrator. `auto_init_if_empty()` is the full 5-step bootstrap (schema → backfill → elo → features+train+predict → READY). `update_pipeline()` is the incremental maintenance path. `get_dashboard_summary()` aggregates everything the UI needs in one call.
- **`src/state.py`** — thread-safe JSON state file (`data_clean/app_state.json`). Tracks `pipeline_status`, `bootstrap_done`, entity counts, timestamps, and a rolling activity log. All writes use a `threading.Lock`.
- **`src/scheduler.py`** — single daemon thread. On start: calls `auto_init_if_empty()` (idempotent). Then loops every 6 hours calling `update_pipeline()` **and** `generate_daily_posts()` to refresh stat cards. Uses `_stop_event` for graceful shutdown.
- **`src/stats_center.py`** — analytics layer over the match DB. Provides `load_stats_facts()`, `apply_stats_filters()`, and leaderboard builders (`build_player_leaderboard`, `build_team_leaderboard`, `build_agent_leaderboard`, etc.). Intentionally Streamlit-free so the same queries back both UI and daily intel.
- **`src/stats_profiles.py`** — extended leaderboard builders for event/stage splits, player scope tables, team reliance, and side splits. Imports from `stats_center`.
- **`src/daily_intel.py`** — auto-generates willminder-style stat cards and persists them to `daily_intel_posts`. Public API: `generate_daily_posts(scope, region, tier, force)`, `load_daily_posts(...)`, `delete_old_posts(keep_days)`, `get_post_summary()`. `CARD_CATALOGUE` defines 15 card types (player, team, agent).
- **`src/intelligence.py`** — match-level intelligence helpers used by the prediction pages.
- **`src/scrape_audit.py`** — coverage audit for scraped data; surfaces gaps in the Pipeline Control page.
- **`src/match_metadata.py`** — enriches match rows with event tier, region, and stage metadata.
- **`src/stat_registry.py`** — registry of metric definitions (label, formula, supported flag) loaded by `stats_ui.py`.
- **`src/model_history.py`** — tracks training run history; read by the Model Lab page.
- **`src/data_loader.py`** — alternative CSV-based data loader for non-VLR data sources.

### Streamlit App (`app/`)

- **`app/main.py`** — entry point. Uses `@st.cache_resource` to start the scheduler exactly once per process. Caches `get_dashboard_summary()` (TTL=60s), `load_predictions()` (TTL=120s), and `load_daily_posts()` (TTL=120s) to avoid expensive re-runs on every rerun. Shows pipeline status badge + auto-refresh while bootstrapping. Includes Intelligence Brief section (today's matches, top pick, upset alerts, data freshness) and Daily Intel preview strip.
- **`app/sidebar_nav.py`** — renders the left nav. Uses `st.page_link` (real `<a>` tags, no Python rerun on click) for all nav items — not `st.button`. Sidebar nav groups: Home / Intelligence / Analytics / AI Lab / System. `safe_page_link()` falls back to `st.button + st.switch_page` only when `query_params` are required (e.g. "Open Profile" drill-downs). `_cached_sidebar_status()` caches pipeline/scheduler status reads at TTL=15s to avoid hitting disk on every rerun.
- **`app/styles.py`** — all CSS injected via `inject_css()`. Dark theme with Rajdhani font, `--accent: #ff4655` (red), `--secondary: #00d4ff` (cyan). Sidebar nav items use `[data-testid="stPageLink"]` CSS for clean linear styling (no button borders). Filter bar classes: `.filter-bar-label`, `.filter-active-strip`, `.filter-bar-sep`. Exports: `intel_card`, `match_status_pill`, `tier_badge`, `reason_tag`, `section_label`, `status_badge`, `page_header`.
- **`app/prediction_utils.py`** — helpers for the Match Intelligence page: `load_predictions()`, `prepare_predictions()`, `match_status_label()`, `confidence_reasons()`, `top_confident_picks()`, `upset_candidates()`, `region_options()`, `tier_options()`.
- **`app/stats_ui.py`** — shared UI components for all stats pages. Two filter systems: `render_stats_sidebar()` (legacy, still available), and `render_top_filters()` (current — renders all filter controls at the top of the page content area, not in the sidebar). `render_top_filters` layout: Row 1 = date radio chips + region + tier + reset; expander "More Filters" = event/map/stage/team/player; expander "Thresholds" = min maps/matches/rounds/picks; active badge strip + result count. Both return the same dict shape `{filtered, player_view, team_map_view, comp_view, active_bits, thresholds}`. Other exports: `render_stat_post_card()`, `render_page_shell()`, `render_active_badges()`, `bar_chart()`, `load_stats_bundle()`, `display_frame()`.

### Pages

| File | Page | Filter location |
|---|---|---|
| `app/pages/0_Daily_Intel.py` | Daily Intel — auto-generated stat card feed, Generate Now button, quality filters | sidebar |
| `app/pages/1_Match_Intelligence.py` | Match Intelligence — upcoming predictions with status pills, tier badges, reason tags, detail expanders | **top of page** |
| `app/pages/2_Pipeline_Control.py` | Pipeline Control — manual pipeline triggers, activity log, DB inspector, scrape audit | n/a |
| `app/pages/3_Model_Lab.py` | Model Lab — holdout metrics, confusion matrix, per-model comparison, calibration chart | n/a |
| `app/pages/4_Stats_Center.py` | Stats Center — overview leaderboards for players, teams, agents, and maps | **top of page** (render_top_filters) |
| `app/pages/5_Player_Explorer.py` | Player Explorer — player leaderboards, event/stage splits, event-day performers, stat cards | **top of page** (render_top_filters) |
| `app/pages/6_Team_Analytics.py` | Team Analytics — team metrics, player reliance, event comparison, side splits | **top of page** (render_top_filters) |
| `app/pages/7_Map_Intelligence.py` | Map Intelligence — map-level stats and pick/ban trends | **top of page** (render_top_filters) |
| `app/pages/8_Event_Explorer.py` | Event Explorer — per-event leaderboards and performance breakdowns | **top of page** (render_top_filters) |
| `app/pages/9_Player_Profile.py` | Player Profile — deep-dive for a single player | inline controls only |
| `app/pages/10_Team_Profile.py` | Team Profile — deep-dive for a single team | inline controls only |
| `app/pages/11_Pipeline_Status.py` | Pipeline Status — live status summary | n/a |
| `app/pages/12_Scheduler.py` | Scheduler — daemon control and schedule config | n/a |
| `app/pages/13_Update_Data.py` | Update Data — manual ingest triggers | n/a |

### Important State Constraints

- `MIN_MATCHES_TO_TRAIN = 80` — training is skipped below this threshold; full backfill is required before the model can train.
- Bootstrap is guarded by `state.bootstrap_done()` — the flag is set in `app_state.json` after the first successful full bootstrap and persists across restarts.
- `_init_from_existing_db()` is used when the app restarts with a populated DB but missing model artifacts — it skips re-ingestion and only rebuilds features/model/predictions.
- The HTML cache (`data_raw/html_cache/`) is persistent across runs. Clearing it forces fresh scraping of all events.
- Daily intel posts are auto-pruned after 30 days. `generate_daily_posts()` skips cards already generated today unless `force=True`.

### HTML Rendering in Streamlit

`st.markdown(..., unsafe_allow_html=True)` uses CommonMark parsing. **HTML blocks terminate at the first blank line.** When building multi-part HTML cards, always use **string concatenation** instead of multi-line f-strings — empty optional variables (meta_html, reasons_html, etc.) contribute nothing to the output and never introduce blank lines that would break the block.

```python
# Safe: string concatenation
card_html = '<div>' + part_a + optional_b + part_c + '</div>'

# Dangerous: multi-line f-string with optional parts
card_html = f"""
<div>
{optional_b}   ← blank line when empty → terminates HTML block
</div>
"""
```

### Navigation Architecture

The sidebar is navigation-only. `app/sidebar_nav.py` owns all nav logic:

- `render_sidebar_navigation(current_page)` — renders the full nav using `st.page_link` (no button reruns). Every page calls this inside `with st.sidebar:`.
- `safe_page_link(page, *, label, icon, query_params)` — use only when `query_params` are needed (e.g. "Open Profile" drill-downs). Falls back to `st.button + st.switch_page`.
- System section (Pipeline Status / Scheduler / Update Data) is a plain nav section, not a collapsible expander.
- `_cached_sidebar_status()` caches filesystem reads (pipeline status, scheduler state) at TTL=15s.

### Filter Architecture

Page-level filters live at the **top of the page content area**, not the sidebar.

`render_top_filters(facts, *, key_prefix, include_agent_filter, include_player_filter, include_team_filter, include_sample_sliders)` in `app/stats_ui.py`:
- **Row 1** (always visible): date radio chips + Region multiselect + Tier multiselect + Reset
- **"More Filters" expander**: Event / Map / Stage / Team / Player (shown per-page via `include_*` flags)
- **"Thresholds" expander**: Min maps / Min matches / Min rounds / Min agent picks
- Active badge strip + result count + empty-result warning
- Returns `{filtered, player_view, team_map_view, comp_view, active_bits, thresholds}` — same shape as legacy `render_stats_sidebar`

Match Intelligence uses a custom inline filter bar (confidence slider, event/region/tier selects, date options in expander).

### Directory Layout

```
config.py                  # all constants and event IDs
run_pipeline.py            # CLI entry point
requirements.txt
app/
  main.py                  # Streamlit home dashboard (cached data loads)
  sidebar_nav.py           # st.page_link navigation + cached status reads
  styles.py                # CSS injection helpers + filter bar classes
  prediction_utils.py      # prediction page helpers
  stats_ui.py              # shared stats UI: render_top_filters, render_stats_sidebar (legacy),
                           #   render_stat_post_card, bar_chart, load_stats_bundle, display_frame
  pages/
    0_Daily_Intel.py       # auto-generated stat card feed
    1_Match_Intelligence.py  # top filter bar (inline)
    2_Pipeline_Control.py
    3_Model_Lab.py
    4_Stats_Center.py      # top filter bar (render_top_filters)
    5_Player_Explorer.py   # top filter bar (render_top_filters)
    6_Team_Analytics.py    # top filter bar (render_top_filters)
    7_Map_Intelligence.py  # top filter bar (render_top_filters)
    8_Event_Explorer.py    # top filter bar (render_top_filters)
    9_Player_Profile.py
    10_Team_Profile.py
    11_Pipeline_Status.py
    12_Scheduler.py
    13_Update_Data.py
src/
  database.py              # SQLite schema + db_conn()
  scraper.py               # VLR.gg HTML fetching + caching
  ingest.py                # HTML → SQLite rows
  elo.py                   # Elo rating computation
  features.py              # Feature matrix construction
  train.py                 # Model training + walk-forward CV
  evaluate.py              # Holdout metrics + calibration
  predict.py               # Live match prediction
  pipeline.py              # Lower-level pipeline helpers
  auto_pipeline.py         # High-level orchestration + dashboard data
  state.py                 # Thread-safe JSON state tracking
  scheduler.py             # Background auto-update daemon + daily intel
  stats_center.py          # Analytics layer: leaderboard builders + filters
  stats_profiles.py        # Extended leaderboards: splits, reliance, side tables
  daily_intel.py           # Willminder stat card generation engine
  intelligence.py          # Match-level intelligence helpers
  match_metadata.py        # Event tier/region/stage enrichment
  scrape_audit.py          # Coverage audit for scraped data
  stat_registry.py         # Metric definitions registry
  model_history.py         # Training run history tracker
  data_loader.py           # Alternative CSV-based data loader
data_clean/                # SQLite DB, state JSON, predictions CSV (gitignored)
data_raw/html_cache/       # Cached VLR.gg HTML pages (gitignored)
features/                  # Parquet feature matrix (gitignored)
models/                    # Trained model pkl files (gitignored)
```
