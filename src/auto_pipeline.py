"""
High-level pipeline orchestration.

Public API
----------
backfill_all_vct_history()   Full 2021-present historical ingest (one-time)
update_pipeline()            Incremental: ingest recent → elo → features → train? → predict
train_if_needed()            Train only when model is missing or stale
generate_predictions()       Scrape upcoming matches, predict, save CSV
auto_init_if_empty()         Called on first app launch — runs full bootstrap
needs_update()               True if last update was > UPDATE_INTERVAL_HOURS ago
get_dashboard_summary()      All data the Home Dashboard needs
"""
from __future__ import annotations

import io
import contextlib
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

import config
from config import PipelineStatus
from src.ml_dependencies import MLDependencyError, ensure_ml_dependencies_ready
from src import state

# ── thresholds ────────────────────────────────────────────────────────────────
UPDATE_INTERVAL_HOURS  = 6
RETRAIN_AFTER_DAYS     = 7
MIN_MATCHES_TO_TRAIN   = 80   # need enough history for meaningful walk-forward CV
MAINTENANCE_PAGES      = 5    # pages to scrape on routine maintenance updates


# ── helpers ───────────────────────────────────────────────────────────────────

def _capture(fn, *args, **kwargs) -> tuple[bool, str, Any]:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = fn(*args, **kwargs)
        return True, buf.getvalue(), result
    except Exception as exc:
        buf.write(f"\n[ERROR] {type(exc).__name__}: {exc}\n")
        return False, buf.getvalue(), None


def _db_match_count() -> int:
    db = Path(config.DB_PATH)
    if not db.exists():
        return 0
    try:
        conn = sqlite3.connect(str(db))
        n = conn.execute(
            "SELECT COUNT(*) FROM matches WHERE winner_id IS NOT NULL"
        ).fetchone()[0]
        conn.close()
        return int(n)
    except Exception:
        return 0


def _ensure_schema() -> None:
    """Create the SQLite schema if it doesn't exist yet."""
    from src.database import initialize_db
    initialize_db()


def _ml_dependency_error() -> str | None:
    try:
        ensure_ml_dependencies_ready()
    except MLDependencyError as exc:
        msg = str(exc)
        state.add_log("ml_dependencies", "error", msg)
        return msg
    return None


# ── full historical backfill ──────────────────────────────────────────────────

def backfill_all_vct_history(
    priority_only: bool = True,
    progress_cb=None,
) -> dict:
    """
    Ingest all official VCT events from 2021 to present.

    Uses config.VCT_BACKFILL_PRIORITY when priority_only=True (recommended),
    otherwise ingests every key in config.VCT_EVENT_IDS.

    progress_cb: optional callable(event_name, idx, total) for progress reporting.

    Returns:
        {total_new, events_ok, events_skipped, events_failed, total_events}
    """
    _ensure_schema()

    event_keys = (
        config.VCT_BACKFILL_PRIORITY if priority_only
        else list(config.VCT_EVENT_IDS.keys())
    )
    total = len(event_keys)
    results = {
        "total_new":       0,
        "events_ok":       0,
        "events_skipped":  0,
        "events_failed":   0,
        "total_events":    total,
    }

    from src.ingest import Ingestor
    ing = Ingestor()

    for idx, key in enumerate(event_keys, 1):
        event_id = config.VCT_EVENT_IDS.get(key, key)

        if progress_cb:
            progress_cb(key, idx, total)

        print(f"[backfill] ({idx}/{total}) {key}  id={event_id}")
        state.add_log("backfill", "started", f"({idx}/{total}) {key}")

        try:
            new = ing.ingest_event(event_id)
            results["total_new"]  += int(new or 0)
            results["events_ok"]  += 1
            state.add_log("backfill", "success",
                          f"{key}: {new} new matches (total so far: "
                          f"{_db_match_count()})")
        except Exception as exc:
            results["events_failed"] += 1
            print(f"[backfill] SKIP {key}: {exc}")
            state.add_log("backfill", "error", f"{key}: {exc}")

        # Update counts in state after each event so the UI shows progress
        state.refresh_db_counts()

    print(f"[backfill] Complete — {results['total_new']} new matches across "
          f"{results['events_ok']} events ({results['events_failed']} failed).")
    return results


# ── full auto-init (first launch) ─────────────────────────────────────────────

def auto_init_if_empty() -> bool:
    """
    Full automated bootstrap sequence on first launch.

    Steps:
      1. Ensure DB schema exists
      2. Backfill all VCT history (2021-present)
      3. Recompute Elo (overall + per-map)
      4. Rebuild feature matrix
      5. Train best model
      6. Generate predictions
      7. Mark status READY

    Returns True if bootstrap was triggered, False if DB already had data.
    Idempotent — safe to call multiple times.
    """
    # If already done, skip
    if state.bootstrap_done():
        # Even if bootstrap is done, update pipeline status to READY
        if state.get_pipeline_status() not in (
            PipelineStatus.READY, PipelineStatus.UPDATING,
        ):
            state.set_pipeline_status(PipelineStatus.READY)
        return False

    if _db_match_count() > MIN_MATCHES_TO_TRAIN:
        # DB already populated — skip ingest, just run the rest
        _init_from_existing_db()
        return True

    # ── Step 1: Schema ────────────────────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.BOOTSTRAPPING,
                               "Initialising database schema…")
    state.add_log("auto_init", "started",
                  "DB empty — running full historical backfill")
    _ensure_schema()

    # ── Step 2: Historical backfill ───────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.BOOTSTRAPPING,
                               "Ingesting VCT history 2021→present…")
    try:
        bf = backfill_all_vct_history(priority_only=True)
        state.add_log("auto_init", "success",
                      f"Backfill complete: {bf['total_new']} matches, "
                      f"{bf['events_ok']}/{bf['total_events']} events OK")
    except Exception as exc:
        state.set_pipeline_status(PipelineStatus.ERROR, str(exc))
        state.add_log("auto_init", "error", f"Backfill failed: {exc}")
        return True

    # ── Step 3: Elo ───────────────────────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.BOOTSTRAPPING,
                               "Computing Elo ratings…")
    _run_elo()

    # ── Steps 4-6: features, train, predict ───────────────────────────────────
    _run_features_train_predict()

    return True


def _init_from_existing_db() -> None:
    """
    DB already has data (e.g. app restarted after a partial bootstrap).
    Skip ingestion, just rebuild features/model/predictions if missing.
    """
    state.add_log("auto_init", "started",
                  f"DB has {_db_match_count()} matches — rebuilding pipeline artifacts")
    state.set_pipeline_status(PipelineStatus.BOOTSTRAPPING, "Rebuilding from existing data…")

    _run_elo()
    _run_features_train_predict()


def _run_elo() -> None:
    state.set_pipeline_status(PipelineStatus.BOOTSTRAPPING, "Computing Elo ratings…")
    try:
        from src.elo import compute_overall_elo, compute_map_elo
        _capture(compute_overall_elo)
        _capture(compute_map_elo)
        state.add_log("elo", "success", "Overall + map Elo recomputed")
    except Exception as exc:
        state.add_log("elo", "error", str(exc))


def _run_features_train_predict() -> None:
    """Rebuild features, train model, generate predictions — update status throughout."""
    # ── Features ──────────────────────────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.BUILDING_FEATURES,
                               "Building feature matrix…")
    feat_rows = 0
    try:
        from src.features import build_feature_matrix
        ok, _, df = _capture(build_feature_matrix, save=True)
        if ok and df is not None:
            feat_rows = len(df)
        state.update_counts(feature_rows=feat_rows)
        state.add_log("features", "success" if ok else "error",
                      f"{feat_rows} rows")
    except Exception as exc:
        state.add_log("features", "error", str(exc))

    dep_error = _ml_dependency_error()
    if dep_error:
        state.set_pipeline_status(PipelineStatus.ERROR, dep_error)
        return

    # ── Train ─────────────────────────────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.TRAINING, "Training prediction model…")
    tr = train_if_needed(force=True)
    state.add_log("train", "success" if tr.get("trained") else "skipped",
                  tr.get("model_name") or tr.get("reason", ""))

    # ── Predict ───────────────────────────────────────────────────────────────
    state.set_pipeline_status(PipelineStatus.GENERATING_PREDICTIONS,
                               "Generating predictions for upcoming matches…")
    pred_df = generate_predictions()
    state.add_log("predict", "success",
                  f"{len(pred_df)} predictions generated")

    # ── Finalise ──────────────────────────────────────────────────────────────
    state.refresh_db_counts()
    state.set_bootstrap_done(True)   # also sets status → READY
    state.set_last_update()
    state.add_log("auto_init", "success", "System is READY")


# ── incremental update ────────────────────────────────────────────────────────

def update_pipeline(
    pages: int = MAINTENANCE_PAGES,
    event_id: str | None = None,
    retrain: bool = True,
    force_retrain: bool = False,
) -> dict:
    """
    Maintenance update: ingest new matches → elo → features → [train] → predict.
    Used by the scheduler and the "Full Update" button.
    """
    state.set_pipeline_status(PipelineStatus.UPDATING, "Running update…")

    results: dict = {
        "started_at":   datetime.utcnow().isoformat(),
        "new_matches":  0,
        "elo_ok":       False,
        "feature_rows": 0,
        "train":        {},
        "predictions":  0,
        "errors":       [],
        "log":          [],
    }

    def _log(msg: str) -> None:
        results["log"].append(msg)

    # ── Ingest ────────────────────────────────────────────────────────────────
    _log("── Step 1/5  Ingesting data …")
    try:
        from src.ingest import Ingestor
        ing = Ingestor()
        if event_id:
            ok, txt, new = _capture(ing.ingest_event, event_id)
        else:
            ok, txt, new = _capture(ing.ingest_recent_pages, n=pages)
        results["new_matches"] = int(new or 0)
        _log(txt.strip() or f"  {results['new_matches']} new matches.")
        if not ok:
            results["errors"].append("ingest failed")
    except Exception as e:
        results["errors"].append(f"ingest: {e}")
        _log(f"  ERROR: {e}")

    # ── Elo ───────────────────────────────────────────────────────────────────
    _log("── Step 2/5  Computing Elo …")
    try:
        from src.elo import compute_overall_elo, compute_map_elo
        ok1, _, _ = _capture(compute_overall_elo)
        ok2, _, _ = _capture(compute_map_elo)
        results["elo_ok"] = ok1 and ok2
        if not results["elo_ok"]:
            results["errors"].append("elo partial failure")
        _log("  Elo updated." if results["elo_ok"] else "  Elo partial failure.")
    except Exception as e:
        results["errors"].append(f"elo: {e}")
        _log(f"  ERROR: {e}")

    # ── Features ──────────────────────────────────────────────────────────────
    _log("── Step 3/5  Building features …")
    try:
        from src.features import build_feature_matrix
        state.set_pipeline_status(PipelineStatus.BUILDING_FEATURES)
        ok, txt, df = _capture(build_feature_matrix, save=True)
        results["feature_rows"] = len(df) if df is not None else 0
        _log(txt.strip() or f"  {results['feature_rows']} rows.")
        if not ok:
            results["errors"].append("features failed")
    except Exception as e:
        results["errors"].append(f"features: {e}")
        _log(f"  ERROR: {e}")

    dep_error = _ml_dependency_error()

    # ── Train ─────────────────────────────────────────────────────────────────
    _log("── Step 4/5  Checking model …")
    if dep_error:
        results["errors"].append(f"ml_dependencies: {dep_error}")
        results["train"] = {"trained": False, "reason": dep_error}
        _log(f"  ERROR: {dep_error}")
    elif retrain:
        try:
            state.set_pipeline_status(PipelineStatus.TRAINING)
            tr = train_if_needed(force=force_retrain)
            results["train"] = tr
            _log(f"  {tr.get('reason') or ('Trained: ' + tr.get('model_name', ''))}")
        except Exception as e:
            results["errors"].append(f"train: {e}")
            _log(f"  ERROR: {e}")
            results["train"] = {"trained": False, "reason": str(e)}
    else:
        results["train"] = {"trained": False, "reason": "retrain=False"}
        _log("  Skipped (retrain=False).")

    # ── Predict ───────────────────────────────────────────────────────────────
    _log("── Step 5/5  Generating predictions …")
    if dep_error:
        _log("  Skipped because the ML dependency check failed.")
    else:
        try:
            state.set_pipeline_status(PipelineStatus.GENERATING_PREDICTIONS)
            pred_df = generate_predictions()
            results["predictions"] = len(pred_df)
            _log(f"  {results['predictions']} predictions saved.")
        except Exception as e:
            results["errors"].append(f"predict: {e}")
            _log(f"  ERROR: {e}")

    # ── Finalise ──────────────────────────────────────────────────────────────
    status = "success" if not results["errors"] else "partial"
    state.refresh_db_counts()
    state.set_last_update({k: v for k, v in results.items() if k != "log"})
    state.add_log("update_pipeline", status,
                  f"new={results['new_matches']} feat={results['feature_rows']} "
                  f"pred={results['predictions']} err={results['errors']}")

    # Restore READY (or ERROR) status
    if results["errors"]:
        state.set_pipeline_status(PipelineStatus.READY,
                                   f"Update complete with {len(results['errors'])} warning(s)")
    else:
        state.set_pipeline_status(PipelineStatus.READY, "Up to date")

    _log(f"── Done  ({status})")
    return results


# ── train ─────────────────────────────────────────────────────────────────────

def train_if_needed(force: bool = False) -> dict:
    """
    Train the model when:
      - no model exists, OR
      - model is older than RETRAIN_AFTER_DAYS, OR
      - force=True

    Returns dict with keys: trained, reason/model_name, metrics.
    """
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    feat_path  = Path(config.FEATURES_DIR) / "features.parquet"

    if not feat_path.exists():
        return {"trained": False, "reason": "No feature matrix — run Build Features first"}

    dep_error = _ml_dependency_error()
    if dep_error:
        return {"trained": False, "reason": dep_error}

    # Load feature matrix and check volume
    try:
        df = pd.read_parquet(feat_path)
    except Exception as e:
        return {"trained": False, "reason": f"Cannot load feature matrix: {e}"}

    if len(df) < MIN_MATCHES_TO_TRAIN:
        return {
            "trained": False,
            "reason": (
                f"Only {len(df)} samples (need ≥ {MIN_MATCHES_TO_TRAIN}). "
                "Run a full historical backfill first."
            ),
        }

    # Check model age
    if not force and model_path.exists():
        age_days = (
            datetime.utcnow() - datetime.fromtimestamp(model_path.stat().st_mtime)
        ).days
        if age_days < RETRAIN_AFTER_DAYS:
            return {
                "trained": False,
                "reason": (
                    f"Model is {age_days}d old "
                    f"(threshold {RETRAIN_AFTER_DAYS}d) — skipping"
                ),
            }

    # Train
    try:
        from src.train import train_all
        ok, txt, train_results = _capture(train_all, df)
        if not ok or not train_results:
            return {"trained": False, "reason": "train_all() returned no results"}

        best_name = min(
            train_results,
            key=lambda k: train_results[k]["holdout"].get("log_loss", 99),
        )
        state.set_last_train(best_name)
        state.add_log(
            "train", "success",
            f"best={best_name} "
            f"ll={train_results[best_name]['holdout'].get('log_loss', '?'):.4f} "
            f"acc={train_results[best_name]['holdout'].get('accuracy', '?'):.1%}",
        )
        return {
            "trained":    True,
            "model_name": best_name,
            "metrics": {
                k: {sk: sv for sk, sv in v.items() if sk != "model"}
                for k, v in train_results.items()
            },
        }
    except Exception as e:
        state.add_log("train", "error", str(e))
        return {"trained": False, "reason": str(e)}


# ── predict ───────────────────────────────────────────────────────────────────

def generate_predictions() -> pd.DataFrame:
    """
    Scrape upcoming matches from VLR.gg, run the model, save to CSV.
    Returns the predictions DataFrame (empty on failure).
    """
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    if not model_path.exists():
        state.add_log("predict", "skipped", "No trained model")
        return pd.DataFrame()

    dep_error = _ml_dependency_error()
    if dep_error:
        state.add_log("predict", "error", dep_error)
        return pd.DataFrame()

    try:
        from src.predict import predict_from_vlr_upcoming
        from src.scrape_audit import save_pipeline_audit_report, summarize_pipeline_audit_lines
        ok, txt, df = _capture(predict_from_vlr_upcoming)
        if df is None or df.empty:
            state.add_log("predict", "skipped",
                          "No upcoming matches found on VLR.gg")
            return pd.DataFrame()

        out_dir = Path(config.DATA_CLEAN)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "predictions_latest.csv", index=False)
        audit_report = save_pipeline_audit_report()
        for line in summarize_pipeline_audit_lines(audit_report):
            print(line)

        state.set_last_predict(len(df))
        unique_events = int(df["event"].nunique()) if "event" in df.columns else 0
        state.add_log("predict", "success", f"{len(df)} predictions saved across {unique_events} events")
        return df
    except Exception as e:
        state.add_log("predict", "error", str(e))
        return pd.DataFrame()


# ── scheduling helpers ────────────────────────────────────────────────────────

def needs_update() -> bool:
    """True if last successful update was > UPDATE_INTERVAL_HOURS ago."""
    s = state.get_state()
    last = s.get("last_update")
    if not last:
        return True
    try:
        elapsed = datetime.utcnow() - datetime.fromisoformat(last)
        return elapsed > timedelta(hours=UPDATE_INTERVAL_HOURS)
    except Exception:
        return True


# ── dashboard data ────────────────────────────────────────────────────────────

def get_dashboard_summary() -> dict:
    """
    Return all data the Home Dashboard needs.
    Never raises — returns safe defaults on any error.
    """
    app_state = state.get_state()
    counts    = app_state.get("counts", state._default()["counts"])

    out: dict = {
        # pipeline
        "pipeline_status":  app_state.get("pipeline_status", PipelineStatus.EMPTY),
        "pipeline_message": app_state.get("pipeline_message", ""),
        "bootstrap_done":   app_state.get("bootstrap_done", False),
        # counts (from state — refreshed after each pipeline step)
        "total_matches":    counts.get("matches", 0),
        "total_teams":      counts.get("teams",   0),
        "total_maps":       counts.get("maps",    0),
        "total_players":    counts.get("players", 0),
        "feature_rows":     counts.get("feature_rows", 0),
        "prediction_count": counts.get("predictions",  0),
        # dates
        "last_match_date":  "—",
        # model
        "model_trained":    False,
        "model_name":       "—",
        "model_trained_at": "—",
        "model_log_loss":   None,
        "model_accuracy":   None,
        # predictions
        "latest_predictions": [],
        # elo
        "elo_top_teams": [],
        # recent matches
        "recent_matches": [],
        # timestamps
        "last_update":  state.last_update_str(),
        "last_train":   state.last_train_str(),
        "last_predict": state.last_predict_str(),
        "logs":         state.get_logs(20),
        # scheduler
        "scheduler_running": False,
    }

    # ── DB live queries ───────────────────────────────────────────────────────
    db_path = Path(config.DB_PATH)
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row

            last = conn.execute(
                "SELECT MAX(date) FROM matches WHERE winner_id IS NOT NULL"
            ).fetchone()[0]
            out["last_match_date"] = str(last)[:10] if last else "—"

            # Top 10 Elo
            elo_rows = conn.execute("""
                SELECT t.team_name, ROUND(e.elo, 1) AS elo
                FROM   elo_ratings e
                JOIN   teams t USING (team_id)
                WHERE  e.map_name = 'overall'
                  AND  e.date = (
                         SELECT MAX(e2.date) FROM elo_ratings e2
                         WHERE  e2.team_id = e.team_id AND e2.map_name = 'overall'
                       )
                ORDER  BY e.elo DESC LIMIT 10
            """).fetchall()
            out["elo_top_teams"] = [dict(r) for r in elo_rows]

            # 10 most recent results
            recent = conn.execute("""
                SELECT m.date,
                       ta.team_name AS team_a, tb.team_name AS team_b,
                       m.team_a_score, m.team_b_score,
                       tw.team_name AS winner, m.event
                FROM   matches m
                JOIN   teams ta ON ta.team_id = m.team_a_id
                JOIN   teams tb ON tb.team_id = m.team_b_id
                JOIN   teams tw ON tw.team_id = m.winner_id
                WHERE  m.winner_id IS NOT NULL
                ORDER  BY m.date DESC LIMIT 10
            """).fetchall()
            out["recent_matches"] = [dict(r) for r in recent]

            conn.close()
        except Exception:
            pass

    # ── Model ─────────────────────────────────────────────────────────────────
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    if model_path.exists():
        out["model_trained"]    = True
        out["model_trained_at"] = datetime.fromtimestamp(
            model_path.stat().st_mtime
        ).strftime("%Y-%m-%d %H:%M")
        try:
            import joblib
            bundle = joblib.load(model_path)
            out["model_name"] = bundle.get("model_name", "unknown")
            res = bundle.get("results", {})
            best = bundle.get("model_name", "")
            if best in res:
                hld = res[best].get("holdout", {})
                out["model_log_loss"] = hld.get("log_loss")
                out["model_accuracy"] = hld.get("accuracy")
        except Exception:
            pass

    # ── Predictions ───────────────────────────────────────────────────────────
    pred_path = Path(config.DATA_CLEAN) / "predictions_latest.csv"
    if pred_path.exists():
        try:
            preds = pd.read_csv(pred_path)
            out["prediction_count"]   = len(preds)
            out["latest_predictions"] = preds.head(8).to_dict("records")
        except Exception:
            pass

    # ── Scheduler ─────────────────────────────────────────────────────────────
    try:
        from src.scheduler import is_running
        out["scheduler_running"] = is_running()
    except Exception:
        pass

    return out
