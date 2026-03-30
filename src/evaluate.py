"""
Model evaluation utilities.

  evaluate_model()   – full evaluation report on the holdout set
  calibration_plot() – plots predicted vs observed probabilities
  feature_importance() – for tree-based models
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    classification_report,
)

import config
from src.features import load_feature_matrix, get_feature_cols
from src.train import load_model


def evaluate_model(verbose: bool = True) -> dict:
    bundle  = load_model()
    model   = bundle["model"]
    feat_cols = bundle["feature_cols"]

    df = load_feature_matrix().sort_values("date").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    test_df   = df.iloc[split_idx:]

    X_test = test_df[feat_cols].fillna(0).values
    y_test = test_df["label"].values

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "log_loss":  round(log_loss(y_test, probs), 4),
        "accuracy":  round(accuracy_score(y_test, preds), 4),
        "brier":     round(brier_score_loss(y_test, probs), 4),
        "roc_auc":   round(roc_auc_score(y_test, probs), 4),
        "n_samples": len(y_test),
    }

    if verbose:
        print(f"\n[evaluate] Model: {bundle['model_name']}")
        print(f"  Holdout samples : {metrics['n_samples']}")
        print(f"  Log-loss        : {metrics['log_loss']}")
        print(f"  Accuracy        : {metrics['accuracy']}")
        print(f"  Brier score     : {metrics['brier']}")
        print(f"  ROC-AUC         : {metrics['roc_auc']}")
        print("\nClassification report:")
        print(classification_report(y_test, preds, target_names=["team_b_wins", "team_a_wins"]))

    return metrics


def feature_importance(top_n: int = 20) -> pd.DataFrame:
    bundle = load_model()
    model  = bundle["model"]
    feats  = bundle["feature_cols"]

    # Navigate pipeline if necessary
    clf = model
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf", model)

    if hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imps = np.abs(clf.coef_[0])
    else:
        print("[evaluate] Model type does not expose feature importances.")
        return pd.DataFrame()

    df = pd.DataFrame({"feature": feats, "importance": imps})
    df = df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    print(f"\n[evaluate] Top {top_n} features:")
    print(df.to_string(index=False))
    return df


def calibration_analysis(n_bins: int = 10) -> pd.DataFrame:
    """Breaks predictions into probability bins and shows mean predicted vs observed."""
    bundle = load_model()
    model  = bundle["model"]
    feats  = bundle["feature_cols"]

    df = load_feature_matrix().sort_values("date").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    test_df   = df.iloc[split_idx:]

    X_test = test_df[feats].fillna(0).values
    y_test = test_df["label"].values
    probs  = model.predict_proba(X_test)[:, 1]

    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_center":   round((lo + hi) / 2, 2),
            "mean_pred":    round(probs[mask].mean(), 3),
            "mean_actual":  round(y_test[mask].mean(), 3),
            "count":        int(mask.sum()),
        })

    cal_df = pd.DataFrame(rows)
    print("\n[evaluate] Calibration analysis:")
    print(cal_df.to_string(index=False))
    return cal_df
