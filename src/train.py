"""
Model training with time-based cross-validation.

Trains three model families:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. XGBoost

Saves the best model (by log-loss on walk-forward CV) to models/best_model.pkl.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features import load_feature_matrix, get_feature_cols, EXCLUDE_COLS  # noqa: F401
from src.ml_dependencies import ensure_ml_dependencies_ready
from src.model_history import record_training_run


# ── walk-forward CV ───────────────────────────────────────────────────────────

def walk_forward_cv(
    df: pd.DataFrame,
    model_factory,
    n_splits: int = 5,
    min_train: int = 100,
) -> dict[str, float]:
    """
    Time-ordered walk-forward evaluation.
    Splits data into n_splits folds after ensuring min_train samples in first train set.
    Returns mean {log_loss, accuracy, brier} across folds.
    """
    df = df.sort_values("date").reset_index(drop=True)
    feature_cols = get_feature_cols(df)
    X = df[feature_cols].fillna(0).values
    y = df["label"].values

    fold_size = max(1, (len(df) - min_train) // n_splits)
    results = {"log_loss": [], "accuracy": [], "brier": []}

    for i in range(n_splits):
        train_end = min_train + i * fold_size
        test_end  = min(train_end + fold_size, len(df))
        if train_end >= len(df):
            break

        X_tr, y_tr = X[:train_end], y[:train_end]
        X_te, y_te = X[train_end:test_end], y[train_end:test_end]

        model = model_factory()
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)

        results["log_loss"].append(_safe_log_loss(y_te, probs))
        results["accuracy"].append(accuracy_score(y_te, preds))
        results["brier"].append(brier_score_loss(y_te, probs))

    return {k: float(np.mean(v)) for k, v in results.items() if v}


# ── model factories ───────────────────────────────────────────────────────────

def make_logistic() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs",
            random_state=config.RANDOM_STATE,
        )),
    ])


def make_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def make_xgboost() -> Pipeline:
    ensure_ml_dependencies_ready()
    from xgboost import XGBClassifier

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        use_label_encoder=False,
        verbosity=0,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", xgb),
    ])


# ── training ──────────────────────────────────────────────────────────────────

MODELS: dict[str, Any] = {
    "logistic":      make_logistic,
    "random_forest": make_random_forest,
    "xgboost":       make_xgboost,
}


def train_all(df: pd.DataFrame | None = None) -> dict[str, dict]:
    ensure_ml_dependencies_ready()

    if df is None:
        df = load_feature_matrix()

    if len(df) < 50:
        print(f"[train] Only {len(df)} samples — need at least 50 to train. Skipping.")
        return {}

    feature_cols = get_feature_cols(df)
    df_sorted    = df.sort_values("date").reset_index(drop=True)

    # Time-based 80/20 split
    split_idx = int(len(df_sorted) * 0.8)
    train_df  = df_sorted.iloc[:split_idx]
    test_df   = df_sorted.iloc[split_idx:]

    X_train = train_df[feature_cols].fillna(0).values
    y_train = train_df["label"].values
    X_test  = test_df[feature_cols].fillna(0).values
    y_test  = test_df["label"].values

    results   = {}
    best_name = None
    best_ll   = float("inf")
    best_model = None

    for name, factory in MODELS.items():
        print(f"\n[train] Training {name}…")

        # Walk-forward CV
        cv_scores = walk_forward_cv(df_sorted, factory, n_splits=5)

        # Final fit on full train set
        model = factory()
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        holdout = {
            "log_loss": _safe_log_loss(y_test, probs),
            "accuracy": accuracy_score(y_test, preds),
            "brier":    brier_score_loss(y_test, probs),
            "roc_auc":  _safe_roc_auc(y_test, probs),
        }

        results[name] = {"cv": cv_scores, "holdout": holdout, "model": model}

        print(f"  CV    log_loss={cv_scores['log_loss']:.4f}  "
              f"acc={cv_scores['accuracy']:.4f}  brier={cv_scores['brier']:.4f}")
        print(f"  Hold  log_loss={holdout['log_loss']:.4f}  "
              f"acc={holdout['accuracy']:.4f}  brier={holdout['brier']:.4f}")

        if holdout["log_loss"] < best_ll:
            best_ll    = holdout["log_loss"]
            best_name  = name
            best_model = model

    # Persist best model + metadata
    _save_model(best_model, best_name, feature_cols, results)
    if best_model is not None and best_name is not None:
        best_probs = best_model.predict_proba(X_test)[:, 1]
        record_training_run(
            selected_model=best_name,
            results=results,
            y_test=y_test,
            probs=best_probs,
            training_rows=len(train_df),
            holdout_rows=len(test_df),
            feature_count=len(feature_cols),
        )
    print(f"\n[train] Best model: {best_name}  (log-loss {best_ll:.4f})")
    return results


def _save_model(model, name: str, feature_cols: list[str], results: dict) -> None:
    out_dir = Path(config.MODELS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model":        model,
        "model_name":   name,
        "feature_cols": feature_cols,
        "candidate_models": {k: v["model"] for k, v in results.items() if "model" in v},
        "results":      {k: {sk: sv for sk, sv in v.items() if sk != "model"}
                         for k, v in results.items()},
    }
    path = out_dir / "best_model.pkl"
    joblib.dump(bundle, path)
    print(f"[train] Saved → {path}")


def load_model() -> dict:
    ensure_ml_dependencies_ready()

    path = Path(config.MODELS_DIR) / "best_model.pkl"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Run train_all() first.")
    return joblib.load(path)


def _safe_roc_auc(y_true, probs) -> float | None:
    try:
        return float(roc_auc_score(y_true, probs))
    except ValueError:
        return None


def _safe_log_loss(y_true, probs) -> float:
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return float(log_loss(y_true, clipped, labels=[0, 1]))
