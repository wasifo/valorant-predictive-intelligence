# Repository Guidelines

## Project Structure & Module Organization
- `app/` contains the Streamlit UI. `app/main.py` is the dashboard entrypoint; `app/pages/` holds the Predictions, Data Update, and Model Performance pages.
- `src/` contains the application logic: scraping (`scraper.py`), ingestion (`ingest.py`), Elo (`elo.py`), feature building (`features.py`), training (`train.py`), prediction (`predict.py`), and app orchestration (`auto_pipeline.py`, `scheduler.py`, `state.py`).
- `config.py` defines paths, VCT event IDs, and runtime constants.
- Runtime data is written to `data_clean/`, `data_raw/html_cache/`, `features/`, and `models/`.
- `tests/` contains Python unit tests. Add new focused regression tests here when fixing parser or pipeline bugs.

## Build, Test, and Development Commands
- `pip install -r requirements.txt` installs Python dependencies.
- `python -m streamlit run app/main.py --server.headless=true --server.port=8501` starts the local UI.
- `python run_pipeline.py ingest --pages 5` scrapes recent completed matches.
- `python run_pipeline.py elo` recomputes Elo ratings.
- `python run_pipeline.py features` rebuilds `features/features.parquet`.
- `python run_pipeline.py train` retrains the model bundle in `models/`.
- `python -m unittest tests.test_upcoming_parser` runs the current regression test suite.
- `python -m compileall src tests` is a fast syntax check before shipping changes.

## Coding Style & Naming Conventions
- Follow existing Python style: 4-space indentation, snake_case for functions/variables, PascalCase for classes, and small module-level helpers where appropriate.
- Keep parsing logic in `src/scraper.py` and orchestration in `src/auto_pipeline.py` or `src/predict.py`; avoid duplicating HTML parsing in UI code.
- Prefer small, targeted changes. Preserve current pipeline behavior unless the task explicitly requires broader refactoring.

## Testing Guidelines
- Use `unittest` for regression tests.
- Name test files `test_*.py` and test methods `test_*`.
- For scraper fixes, include HTML-shape regression coverage and at least one filtering assertion (for example, valid teams pass while `TBD` cards are skipped).

## Commit & Pull Request Guidelines
- This workspace does not include root Git history, so no local commit convention can be inferred. In a tracked clone, use short imperative commit subjects such as `Fix VLR upcoming match parser`.
- PRs should include: a clear problem statement, affected files, local verification steps, and screenshots for UI-visible changes.

## Security & Configuration Tips
- Do not hardcode secrets. Keep local configuration in `.env`-style files only if introduced intentionally.
- Be careful with VLR requests: the scraper uses caching and a request delay; keep both intact unless there is a specific operational reason to change them.
