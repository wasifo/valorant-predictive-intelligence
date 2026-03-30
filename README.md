# Valorant Predictive Intelligence Model

A full ML pipeline that predicts professional VALORANT match outcomes for 2026 VCT events.

## Architecture

```
val-pred-test/
├── app/                   # Streamlit dashboard (4 pages)
│   ├── main.py            # Home Dashboard
│   ├── pages/
│   │   ├── 1_Predictions.py
│   │   ├── 2_Data_Update.py
│   │   └── 3_Model_Performance.py
│   └── styles.py          # Shared CSS / UI components
├── src/
│   ├── config.py          # Central config (paths, Elo params, event IDs)
│   ├── database.py        # SQLite schema + connection helpers
│   ├── scraper.py         # VLR.gg HTML scraper with caching
│   ├── ingest.py          # Scraper → DB pipeline
│   ├── elo.py             # Match + map Elo rating engine
│   ├── features.py        # Feature matrix builder
│   ├── train.py           # Model training (LogReg / RF / XGBoost)
│   ├── evaluate.py        # Evaluation + feature importance
│   └── predict.py         # Single-match + batch + live predictions
├── data_raw/html_cache/   # Cached HTML from VLR.gg
├── data_clean/            # SQLite DB + predictions CSV
├── features/              # Saved feature matrix (parquet)
├── models/                # Saved model (best_model.pkl)
├── run_pipeline.py        # CLI entry point
└── requirements.txt
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Bootstrap historical data (one-time)
This scrapes all known VCT events from VLR.gg and populates the database.
Takes 20–60 minutes depending on internet speed.
```bash
python run_pipeline.py init
```

Or ingest just the last few pages of completed matches (fast):
```bash
python run_pipeline.py ingest --pages 10
```

### 3. Compute Elo ratings
```bash
python run_pipeline.py elo
```

### 4. Build feature matrix
```bash
python run_pipeline.py features
```

### 5. Train the model
```bash
python run_pipeline.py train
```

### 6. Launch the dashboard
```bash
streamlit run app/main.py
```

Open http://localhost:8501 in your browser.

---

## Dashboard Pages

| Page | What it does |
|------|-------------|
| **Home** | Stats overview, latest predictions, Elo leaderboard |
| **Predictions** | Generate + view upcoming match win probabilities |
| **Data Update** | One-click ingest, elo recompute, feature rebuild |
| **Model Performance** | Train model, view accuracy / calibration / feature importance |

---

## CLI Commands

```bash
python run_pipeline.py init                         # bootstrap all VCT history
python run_pipeline.py ingest --pages 5             # ingest 5 pages of recent matches
python run_pipeline.py ingest --event vct_2024_champions_london
python run_pipeline.py elo                          # recompute Elo
python run_pipeline.py features                     # rebuild feature matrix
python run_pipeline.py train                        # train all models
python run_pipeline.py evaluate                     # evaluate on holdout set
python run_pipeline.py predict "Team Liquid" "NAVI" # single match prediction
python run_pipeline.py predict-upcoming             # predict all upcoming VLR matches
python run_pipeline.py update                       # ingest + elo + features
python run_pipeline.py full                         # ingest + elo + features + train + predict
python run_pipeline.py leaderboard                  # show Elo rankings
```

---

## Data Source

All data is scraped from **VLR.gg** — a community site tracking professional VALORANT matches.
HTML is cached locally in `data_raw/html_cache/` to minimize repeat requests.

## Notes

- Data is scraped at ~1.5s per request to be respectful to VLR.gg.
- Not affiliated with Riot Games or VLR.gg.
- Version 1 focuses on match-level predictions (BO1/BO3/BO5).
