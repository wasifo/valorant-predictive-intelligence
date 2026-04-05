from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.database import db_conn, initialize_db


def summarize_calibration(y_true, probs, n_bins: int = 10) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    if len(y_arr) == 0:
        return {
            "calibration_error": 0.0,
            "calibration_mean_pred": 0.0,
            "calibration_mean_actual": 0.0,
        }

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    weighted_error = 0.0
    total = float(len(y_arr))

    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi >= 1.0:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        if not np.any(mask):
            continue
        mean_pred = float(np.mean(p_arr[mask]))
        mean_actual = float(np.mean(y_arr[mask]))
        weighted_error += abs(mean_pred - mean_actual) * (float(np.sum(mask)) / total)

    return {
        "calibration_error": float(weighted_error),
        "calibration_mean_pred": float(np.mean(p_arr)),
        "calibration_mean_actual": float(np.mean(y_arr)),
    }


def record_training_run(
    *,
    selected_model: str,
    results: dict[str, Any],
    y_test,
    probs,
    training_rows: int,
    holdout_rows: int,
    feature_count: int,
    run_type: str = "train",
    created_at: str | None = None,
) -> int:
    initialize_db()
    cv = results.get(selected_model, {}).get("cv", {})
    holdout = results.get(selected_model, {}).get("holdout", {})
    calibration = summarize_calibration(y_test, probs)
    metrics_json = json.dumps(_to_builtin(_strip_model_objects(results)), sort_keys=True)

    with db_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (
                run_type,
                created_at,
                selected_model,
                training_rows,
                holdout_rows,
                feature_count,
                cv_log_loss,
                cv_accuracy,
                cv_brier,
                holdout_log_loss,
                holdout_accuracy,
                holdout_brier,
                holdout_roc_auc,
                calibration_error,
                calibration_mean_pred,
                calibration_mean_actual,
                metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_type,
                created_at or datetime.utcnow().isoformat(timespec="seconds"),
                selected_model,
                int(training_rows),
                int(holdout_rows),
                int(feature_count),
                _safe_float(cv.get("log_loss")),
                _safe_float(cv.get("accuracy")),
                _safe_float(cv.get("brier")),
                _safe_float(holdout.get("log_loss")),
                _safe_float(holdout.get("accuracy")),
                _safe_float(holdout.get("brier")),
                _safe_float(holdout.get("roc_auc")),
                _safe_float(calibration["calibration_error"]),
                _safe_float(calibration["calibration_mean_pred"]),
                _safe_float(calibration["calibration_mean_actual"]),
                metrics_json,
            ),
        )
        return int(cur.lastrowid)


def load_training_history(limit: int | None = None) -> pd.DataFrame:
    initialize_db()
    _bootstrap_history_from_bundle()
    query = """
        SELECT
            run_id,
            run_type,
            created_at,
            selected_model,
            training_rows,
            holdout_rows,
            feature_count,
            cv_log_loss,
            cv_accuracy,
            cv_brier,
            holdout_log_loss,
            holdout_accuracy,
            holdout_brier,
            holdout_roc_auc,
            calibration_error,
            calibration_mean_pred,
            calibration_mean_actual,
            metrics_json
        FROM training_runs
    """
    query += " ORDER BY created_at ASC, run_id ASC"
    if limit:
        query += f" LIMIT {int(limit)}"

    with db_conn() as conn:
        df = pd.read_sql_query(query, conn)

    if df.empty:
        return df

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df


def _bootstrap_history_from_bundle() -> None:
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    feat_path = Path(config.FEATURES_DIR) / "features.parquet"
    if not model_path.exists() or not feat_path.exists():
        return

    with db_conn() as conn:
        existing = conn.execute("SELECT COUNT(*) AS n FROM training_runs").fetchone()["n"]
    if int(existing or 0) > 0:
        return

    bundle = joblib.load(model_path)
    selected_model = bundle.get("model_name")
    results = bundle.get("results", {})
    model = bundle.get("model")
    feature_cols = bundle.get("feature_cols", [])
    if not selected_model or selected_model not in results or model is None or not feature_cols:
        return

    df = pd.read_parquet(feat_path).sort_values("date").reset_index(drop=True)
    if df.empty:
        return

    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:]
    if test_df.empty:
        return

    X_test = test_df[feature_cols].fillna(0).values
    y_test = test_df["label"].to_numpy()
    probs = model.predict_proba(X_test)[:, 1]
    created_at = datetime.utcfromtimestamp(model_path.stat().st_mtime).isoformat(timespec="seconds")

    record_training_run(
        selected_model=selected_model,
        results=results,
        y_test=y_test,
        probs=probs,
        training_rows=split_idx,
        holdout_rows=len(test_df),
        feature_count=len(feature_cols),
        run_type="bootstrap",
        created_at=created_at,
    )


def _strip_model_objects(results: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for name, payload in results.items():
        if not isinstance(payload, dict):
            cleaned[name] = payload
            continue
        cleaned[name] = {key: value for key, value in payload.items() if key != "model"}
    return cleaned


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return [_to_builtin(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
