"""
Orchestration pipeline.

Runs the full update → compute → predict workflow:
  1. Ingest new completed matches (configurable: event list or recent pages)
  2. Recompute Elo ratings
  3. Rebuild feature matrix
  4. Retrain models (optional)
  5. Output predictions for upcoming matches

Usage (programmatic):
  from src.pipeline import run_full_pipeline
  run_full_pipeline(retrain=True)

Usage (CLI):  see run_pipeline.py in project root
"""
from __future__ import annotations

import time
from datetime import datetime

import config
from src.elo import compute_overall_elo, compute_map_elo
from src.features import build_feature_matrix
from src.ingest import Ingestor
from src.predict import predict_upcoming, predict_from_vlr_upcoming


def run_full_pipeline(
    event_ids: list[str] | None = None,
    recent_pages: int = 5,
    retrain: bool = False,
    predict_upcoming_matches: bool = True,
) -> None:
    """
    Full pipeline:
      1. Ingest data
      2. Compute Elo
      3. Build features
      4. (Optional) retrain model
      5. Predict upcoming matches
    """
    start = time.time()
    print(f"\n{'='*60}")
    print(f"  VALORANT PREDICTION PIPELINE  —  {datetime.utcnow():%Y-%m-%d %H:%M} UTC")
    print(f"{'='*60}\n")

    # ── Step 1: Ingest ────────────────────────────────────────────────────────
    ingestor = Ingestor()

    if event_ids:
        for eid in event_ids:
            ingestor.ingest_event(eid)
    else:
        print(f"[pipeline] Ingesting last {recent_pages} pages of completed matches…")
        ingestor.ingest_recent_pages(n=recent_pages)

    # ── Step 2: Elo ───────────────────────────────────────────────────────────
    print("\n[pipeline] Computing Elo ratings…")
    compute_overall_elo()
    compute_map_elo()

    # ── Step 3: Features ──────────────────────────────────────────────────────
    print("\n[pipeline] Building feature matrix…")
    df = build_feature_matrix(save=True)

    if df.empty:
        print("[pipeline] No feature data. Stopping pipeline.")
        return

    print(f"[pipeline] Feature matrix: {len(df)} rows × {df.shape[1]} cols")

    # ── Step 4: Train ─────────────────────────────────────────────────────────
    if retrain:
        print("\n[pipeline] Training models…")
        from src.train import train_all
        train_all(df)

    # ── Step 5: Predict ───────────────────────────────────────────────────────
    if predict_upcoming_matches:
        print("\n[pipeline] Fetching upcoming matches and generating predictions…")
        try:
            predictions = predict_from_vlr_upcoming()
            if not predictions.empty:
                out_path = config.DATA_CLEAN / "predictions_latest.csv"
                predictions.to_csv(out_path, index=False)
                from src.scrape_audit import save_pipeline_audit_report
                save_pipeline_audit_report()
                print(f"\n[pipeline] Predictions saved → {out_path}")
        except Exception as e:
            print(f"[pipeline] Prediction step failed: {e}")

    elapsed = time.time() - start
    print(f"\n[pipeline] Done in {elapsed:.1f}s.\n")


def ingest_vct_history(seasons: list[str] | None = None) -> None:
    """
    Bootstraps the database with historical VCT data.

    seasons: list of keys from config.VCT_EVENT_IDS, e.g. ["vct_2024_champions_london"]
             If None, ingests ALL known events in config.VCT_EVENT_IDS.
    """
    ingestor = Ingestor()

    event_ids_to_ingest: dict[str, str] = {}
    if seasons:
        for s in seasons:
            if s in config.VCT_EVENT_IDS:
                event_ids_to_ingest[s] = config.VCT_EVENT_IDS[s]
            else:
                print(f"[pipeline] Unknown season key: {s}")
    else:
        event_ids_to_ingest = config.VCT_EVENT_IDS

    print(f"[pipeline] Ingesting {len(event_ids_to_ingest)} VCT events…")
    for name, eid in event_ids_to_ingest.items():
        print(f"\n  → {name}  (id={eid})")
        ingestor.ingest_event(eid)

    print("\n[pipeline] Historical ingest complete. Run compute_elo + build_features next.")
