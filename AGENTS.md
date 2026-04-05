# Repository Guidelines

## Project Structure & Module Organization
- `app/` contains the Streamlit UI. `app/main.py` is the dashboard entrypoint; `app/pages/` now holds the full product surface: Daily Intel, Match Intelligence, Stats Center, Player Explorer, Team Explorer, Map Intelligence, Event Explorer, Model Lab, Pipeline Control, Pipeline Status, Scheduler, Update Data, Player Profile, and Team Profile pages.
- `app/sidebar_nav.py` contains the custom grouped sidebar navigation. Reuse it instead of rebuilding per-page nav markup.
- `app/stats_ui.py` contains shared Stats Center UI helpers and reusable stat-card/table components. Reuse these instead of duplicating layout or filter code across pages.
- `.streamlit/config.toml` disables Streamlit's default sidebar page list so the app can use the custom grouped navigation instead.
- `src/` contains the application logic: scraping (`scraper.py`), ingestion (`ingest.py`), Elo (`elo.py`), feature building (`features.py`), training (`train.py`), prediction (`predict.py`), analytics/query layers (`stats_center.py`, `stats_profiles.py`, `stat_registry.py`), discovery utilities (`willminder_discovery.py`), and app orchestration (`auto_pipeline.py`, `scheduler.py`, `state.py`).
- `src/config/` contains reusable analytics configuration, including `stat_taxonomy.json`, `metric_definitions.json`, and `metric_definitions.ts`.
- `config.py` defines paths, VCT event IDs, and runtime constants.
- Runtime data is written to `data_clean/`, `data_raw/html_cache/`, `features/`, `models/`, and `data/` for discovery/catalog artifacts such as `willminder_post_catalog.json` and `willminder_post_catalog.csv`.
- `docs/` contains implementation audits and product-facing technical notes such as `WILLMINDER_STAT_AUDIT.md`.
- `tests/` contains Python unit and Streamlit smoke tests. Add focused regression coverage whenever fixing scraper, aggregation, or page-render bugs.

## Build, Test, and Development Commands
- `pip install -r requirements.txt` installs Python dependencies.
- `python -m streamlit run app/main.py --server.headless=true --server.port=8501` starts the local UI.
- `python run_pipeline.py ingest --pages 5` scrapes recent completed matches.
- `python run_pipeline.py elo` recomputes Elo ratings.
- `python run_pipeline.py features` rebuilds `features/features.parquet`.
- `python run_pipeline.py train` retrains the model bundle in `models/`.
- `python run_pipeline.py evaluate` refreshes holdout metrics and grouped evaluation artifacts.
- `python run_pipeline.py predict-upcoming --use-cache` regenerates upcoming match predictions from the latest trained bundle.
- `python run_pipeline.py audit` writes the scraper/data completeness audit used by Pipeline Control.
- `python run_pipeline.py stats-refresh` refreshes DB-backed stats facts from cached completed match detail pages.
- `python run_pipeline.py discover-willminder` rebuilds the public stat-post discovery catalog in `data/`.
- `python -m unittest tests.test_upcoming_parser tests.test_match_metadata tests.test_stats_center tests.test_stats_page_smoke tests.test_stats_profiles tests.test_stats_explorer_pages tests.test_system_pages` runs the main regression suite for parser, metadata, analytics, navigation, and Streamlit page health.
- `python -m compileall src app tests run_pipeline.py` is a fast syntax check before shipping changes.

## Coding Style & Naming Conventions
- Follow existing Python style: 4-space indentation, snake_case for functions/variables, PascalCase for classes, and small module-level helpers where appropriate.
- Keep parsing logic in `src/scraper.py` and orchestration in `src/auto_pipeline.py` or `src/predict.py`; avoid duplicating HTML parsing in UI code.
- Keep stats aggregation and leaderboard logic in `src/stats_center.py`, `src/stats_profiles.py`, or shared helpers; avoid rebuilding analytics math inside Streamlit pages.
- Keep navigation logic in `app/sidebar_nav.py`. Do not reintroduce ad hoc page lists in individual pages unless the page is intentionally a local drill-down.
- Prefer small, targeted changes. Preserve existing prediction features and page routing unless the task explicitly requires broader refactoring.
- Profile pages are drill-down destinations, not top-level navigation items. Open them from Player Explorer or Team Explorer instead of adding them back to the primary sidebar.
- When using `st.page_link` or `st.switch_page`, use paths relative to `app/main.py` such as `main.py` or `pages/5_Player_Explorer.py`, not repo-root paths like `app/pages/...`.
- Avoid raw HTML anchor tags for internal navigation unless there is a specific reason and the browser behavior is acceptable. Prefer Streamlit-native navigation helpers so routing stays in the same tab.
- Do not fabricate unsupported stats. If the source data cannot support a requested metric, leave it unimplemented and document the gap clearly.
- Stats calculations must be pandas-safe. Avoid fragile nullable coercions such as `replace(0, pd.NA)` in numeric denominator paths; prefer explicit numeric coercion plus `np.nan` and shared safe-ratio helpers.
- Filtered, sparse, and empty datasets must degrade gracefully. Leaderboards and cards should render empty states instead of throwing dtype, schema, or divide-by-zero errors.

## Testing Guidelines
- Use `unittest` for regression tests.
- Name test files `test_*.py` and test methods `test_*`.
- For scraper fixes, include HTML-shape regression coverage and at least one filtering assertion (for example, valid teams pass while `TBD` cards are skipped).
- For stats/analytics changes, add coverage for normal, sparse, filtered, and empty slices so nullable data cannot crash calculations.
- For Streamlit page changes, add or update page smoke tests to confirm the page renders without exceptions on real project artifacts.
- When touching shared stats helpers, verify Match Intelligence, Pipeline Control, Model Lab, and Stats Center still render cleanly.
- When touching the sidebar or routing, verify the grouped navigation still renders and that system pages (`Pipeline Status`, `Scheduler`, `Update Data`) are covered by smoke tests.

## Commit & Pull Request Guidelines
- This workspace does not include root Git history, so no local commit convention can be inferred. In a tracked clone, use short imperative commit subjects such as `Fix VLR upcoming match parser`.
- PRs should include: a clear problem statement, affected files, local verification steps, and screenshots for UI-visible changes.

## Security & Configuration Tips
- Do not hardcode secrets. Keep local configuration in `.env`-style files only if introduced intentionally.
- Be careful with VLR requests: the scraper uses caching and a request delay; keep both intact unless there is a specific operational reason to change them.
- If direct X/Twitter scraping is blocked for willminder discovery, use indexed/public fallbacks only. Do not invent post metadata or stat formats.
