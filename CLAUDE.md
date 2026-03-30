# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the App

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit dashboard (always use headless to suppress email prompt)
python -m streamlit run app/main.py --server.headless=true --server.port=8501

# Kill a process occupying port 8501 on Windows
netstat -ano | findstr ":8501"
taskkill /F /PID <PID>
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
```

### Key Modules

- **`config.py`** — single source of truth for all paths, thresholds, Elo K-factors, and the canonical `VCT_EVENT_IDS` / `VCT_BACKFILL_PRIORITY` event lists. `PipelineStatus` constants class lives here.
- **`src/database.py`** — SQLite schema (WAL mode, FK enforcement) and `db_conn()` context manager. All tables are created idempotently via `initialize_db()`.
- **`src/scraper.py`** — `VLRScraper` fetches VLR.gg HTML, caches raw pages to `data_raw/html_cache/` by MD5-hashed URL. `SCRAPE_DELAY=1.5s` between requests.
- **`src/ingest.py`** — `Ingestor` turns scraped stubs/details into DB rows. `ingest_event(event_id)` for a full VCT event; `ingest_recent_pages(n)` for maintenance. Uses `INSERT OR IGNORE` so reruns are safe.
- **`src/elo.py`** — `compute_overall_elo()` and `compute_map_elo()` are **fully independent and idempotent**: each scopes its DELETE to `WHERE map_name = 'overall'` or `WHERE map_name != 'overall'` respectively. Never delete `WHERE 1=1`.
- **`src/features.py`** — `build_feature_matrix()` builds one row per completed match with per-team Elo, rolling win-rates (windows: 5/10/20), ACS/KD/ADR averages, roster stability, and `elo_diff`. `EXCLUDE_COLS` and `get_feature_cols()` are the contract between features and training.
- **`src/train.py`** — `train_all(df)` trains LR, RF, and XGBoost with walk-forward CV (time-ordered, no leakage). Best model by log-loss is saved to `models/best_model.pkl` as a joblib bundle: `{model, model_name, feature_cols, results}`.
- **`src/predict.py`** — loads `best_model.pkl`, constructs live feature vectors for upcoming matches using `_team_features()`, returns win probabilities. Falls back to Elo-only if model missing.
- **`src/auto_pipeline.py`** — high-level orchestrator. `auto_init_if_empty()` is the full 5-step bootstrap (schema → backfill → elo → features+train+predict → READY). `update_pipeline()` is the incremental maintenance path. `get_dashboard_summary()` aggregates everything the UI needs in one call.
- **`src/state.py`** — thread-safe JSON state file (`data_clean/app_state.json`). Tracks `pipeline_status`, `bootstrap_done`, entity counts, timestamps, and a rolling activity log. All writes use a `threading.Lock`.
- **`src/scheduler.py`** — single daemon thread. On start: calls `auto_init_if_empty()` (idempotent). Then loops every 6 hours calling `update_pipeline()`. Uses `_stop_event` for graceful shutdown.

### Streamlit App (`app/`)

- **`app/main.py`** — entry point. Uses `@st.cache_resource` to start the scheduler exactly once per process. Shows pipeline status badge + auto-refresh (`<meta http-equiv="refresh" content="15">`) while bootstrapping.
- **`app/styles.py`** — all CSS injected via `inject_css()`. Dark theme with Rajdhani font, `--accent: #ff4655` (red), `--secondary: #00d4ff` (cyan).
- **`app/pages/1_Predictions.py`** — upcoming match predictions with confidence filter.
- **`app/pages/2_Data_Update.py`** — manual pipeline controls + activity log + DB inspector tabs.
- **`app/pages/3_Model_Performance.py`** — holdout metrics, feature importance, calibration chart.

### Important State Constraints

- `MIN_MATCHES_TO_TRAIN = 80` — training is skipped below this threshold; full backfill is required before the model can train.
- Bootstrap is guarded by `state.bootstrap_done()` — the flag is set in `app_state.json` after the first successful full bootstrap and persists across restarts.
- `_init_from_existing_db()` is used when the app restarts with a populated DB but missing model artifacts — it skips re-ingestion and only rebuilds features/model/predictions.
- The HTML cache (`data_raw/html_cache/`) is persistent across runs. Clearing it forces fresh scraping of all events.

### Directory Layout

```
config.py                  # all constants and event IDs
run_pipeline.py            # CLI entry point
requirements.txt
app/
  main.py                  # Streamlit home dashboard
  styles.py                # CSS injection helpers
  pages/                   # Streamlit multi-page app pages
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
  scheduler.py             # Background auto-update daemon thread
data_clean/                # SQLite DB, state JSON, predictions CSV (gitignored)
data_raw/html_cache/       # Cached VLR.gg HTML pages (gitignored)
features/                  # Parquet feature matrix (gitignored)
models/                    # Trained model pkl files (gitignored)
```
