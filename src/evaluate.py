"""
Model evaluation utilities.

  evaluate_model()         – full evaluation report on the holdout set
  load_holdout_predictions() – holdout rows with predictions + match metadata
  performance_by_region()  – grouped metrics by event region
  performance_by_tier()    – grouped metrics by event tier
  calibration_analysis()   – predicted vs observed probability bins
  feature_importance()     – feature ranking for the active model
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    log_loss,
    roc_auc_score,
)

from src.features import load_feature_matrix
from src.match_metadata import ensure_match_metadata, load_match_metadata_frame
from src.train import load_model


GROUP_UNKNOWN = "Unknown"


def evaluate_model(verbose: bool = True) -> dict:
    holdout = load_holdout_predictions()
    if holdout.empty:
        return {
            "log_loss": 0.0,
            "accuracy": 0.0,
            "brier": 0.0,
            "roc_auc": 0.0,
            "n_samples": 0,
        }

    y_true = holdout["actual_label"].to_numpy()
    probs = holdout["pred_prob"].to_numpy()
    preds = holdout["pred_label"].to_numpy()

    metrics = {
        "log_loss": round(_safe_log_loss(y_true, probs), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "roc_auc": round(_safe_roc_auc(y_true, probs), 4),
        "n_samples": int(len(holdout)),
    }

    if verbose:
        bundle = load_model()
        print(f"\n[evaluate] Model: {bundle['model_name']}")
        print(f"  Holdout samples : {metrics['n_samples']}")
        print(f"  Log-loss        : {metrics['log_loss']}")
        print(f"  Accuracy        : {metrics['accuracy']}")
        print(f"  Brier score     : {metrics['brier']}")
        print(f"  ROC-AUC         : {metrics['roc_auc']}")
        print("\nClassification report:")
        print(classification_report(y_true, preds, target_names=["team_b_wins", "team_a_wins"]))

    return metrics


def load_holdout_predictions() -> pd.DataFrame:
    bundle = load_model()
    model = bundle["model"]
    feat_cols = bundle["feature_cols"]

    df = load_feature_matrix().sort_values("date").reset_index(drop=True)
    if df.empty:
        return df

    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].copy()
    if test_df.empty:
        return test_df

    X_test = test_df[feat_cols].fillna(0).values
    y_test = test_df["label"].to_numpy()
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    test_df["actual_label"] = y_test
    test_df["pred_prob"] = probs
    test_df["pred_label"] = preds
    test_df = _attach_match_metadata(test_df)
    return test_df


def performance_by_region() -> pd.DataFrame:
    return performance_by_group("event_region")


def performance_by_tier() -> pd.DataFrame:
    return performance_by_group("event_tier")


def performance_by_group(group_col: str) -> pd.DataFrame:
    holdout = load_holdout_predictions()
    if holdout.empty:
        return pd.DataFrame()

    if group_col not in holdout.columns:
        return pd.DataFrame()

    grouped = holdout.copy()
    grouped[group_col] = (
        grouped[group_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"": GROUP_UNKNOWN, "nan": GROUP_UNKNOWN, "None": GROUP_UNKNOWN})
    )

    rows: list[dict] = []
    for group_value, group_df in grouped.groupby(group_col):
        y_true = group_df["actual_label"].to_numpy()
        probs = group_df["pred_prob"].to_numpy()
        preds = group_df["pred_label"].to_numpy()

        rows.append(
            {
                group_col: group_value,
                "accuracy": float(accuracy_score(y_true, preds)),
                "log_loss": _safe_log_loss(y_true, probs),
                "brier": float(brier_score_loss(y_true, probs)),
                "n_samples": int(len(group_df)),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["n_samples", group_col], ascending=[False, True]).reset_index(drop=True)


def feature_importance(top_n: int = 20) -> pd.DataFrame:
    bundle = load_model()
    model = bundle["model"]
    feats = bundle["feature_cols"]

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
    holdout = load_holdout_predictions()
    if holdout.empty:
        return pd.DataFrame()

    y_test = holdout["actual_label"].to_numpy()
    probs = holdout["pred_prob"].to_numpy()

    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi >= 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_center": round((lo + hi) / 2, 2),
                "mean_pred": round(float(probs[mask].mean()), 3),
                "mean_actual": round(float(y_test[mask].mean()), 3),
                "count": int(mask.sum()),
            }
        )

    cal_df = pd.DataFrame(rows)
    print("\n[evaluate] Calibration analysis:")
    if not cal_df.empty:
        print(cal_df.to_string(index=False))
    return cal_df


def _attach_match_metadata(test_df: pd.DataFrame) -> pd.DataFrame:
    ensure_match_metadata(backfill_missing_only=True)
    metadata_df = load_match_metadata_frame()
    if metadata_df.empty or "match_id" not in test_df.columns:
        return test_df

    meta_cols = ["match_id", "event_name", "stage_name", "event_tier", "event_region", "vlr_url"]
    merged = test_df.merge(
        metadata_df[meta_cols].drop_duplicates(subset=["match_id"]),
        on="match_id",
        how="left",
        suffixes=("", "_meta"),
    )

    for col in ["event_name", "stage_name", "event_tier", "event_region", "vlr_url"]:
        meta_col = f"{col}_meta"
        if meta_col not in merged.columns:
            continue
        if col in merged.columns:
            merged[col] = merged[col].fillna("")
            replacement = merged[meta_col].fillna("")
            merged[col] = np.where(
                merged[col].astype(str).str.strip().isin(["", "nan", "Unknown", "Other"]),
                replacement,
                merged[col],
            )
            merged.drop(columns=[meta_col], inplace=True)
        else:
            merged.rename(columns={meta_col: col}, inplace=True)

    return merged


def _safe_log_loss(y_true, probs) -> float:
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return float(log_loss(y_true, clipped, labels=[0, 1]))


def _safe_roc_auc(y_true, probs) -> float:
    try:
        return float(roc_auc_score(y_true, probs))
    except ValueError:
        return 0.0
