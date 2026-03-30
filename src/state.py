"""
Pipeline state tracking.

Persists all runtime state to data_clean/app_state.json so the UI can
show pipeline status, timestamps, entity counts, and activity logs.

Thread-safe: used by both the Streamlit thread and the background scheduler.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import config
from config import PipelineStatus

# ── constants ─────────────────────────────────────────────────────────────────
STATE_FILE = Path(config.DATA_CLEAN) / "app_state.json"
MAX_LOGS   = 150

_lock = threading.Lock()


# ── internal ──────────────────────────────────────────────────────────────────

def _load() -> dict:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not STATE_FILE.exists():
        return _default()
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return _default()


def _default() -> dict:
    return {
        # pipeline readiness
        "pipeline_status":   PipelineStatus.EMPTY,
        "pipeline_message":  "",
        "bootstrap_done":    False,
        # timestamps
        "last_update":       None,
        "last_train":        None,
        "last_predict":      None,
        "last_model":        None,
        # entity counts (updated after each ingest/feature/predict run)
        "counts": {
            "matches":      0,
            "maps":         0,
            "teams":        0,
            "players":      0,
            "feature_rows": 0,
            "predictions":  0,
        },
        # last run details
        "last_update_details": {},
        # activity log
        "logs": [],
    }


def _save(s: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(s, indent=2, default=str),
        encoding="utf-8",
    )


def _now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def _fmt(iso: str | None) -> str:
    if not iso:
        return "Never"
    return str(iso)[:16].replace("T", " ") + " UTC"


# ── public read ───────────────────────────────────────────────────────────────

def get_state() -> dict:
    with _lock:
        return _load()


def get_pipeline_status() -> str:
    return get_state().get("pipeline_status", PipelineStatus.EMPTY)


def is_ready() -> bool:
    return get_pipeline_status() == PipelineStatus.READY


def is_bootstrapping() -> bool:
    s = get_pipeline_status()
    return s in (
        PipelineStatus.BOOTSTRAPPING,
        PipelineStatus.BUILDING_FEATURES,
        PipelineStatus.TRAINING,
        PipelineStatus.GENERATING_PREDICTIONS,
    )


def bootstrap_done() -> bool:
    return get_state().get("bootstrap_done", False)


def get_counts() -> dict:
    return get_state().get("counts", _default()["counts"])


def last_update_str() -> str:
    return _fmt(get_state().get("last_update"))


def last_train_str() -> str:
    return _fmt(get_state().get("last_train"))


def last_predict_str() -> str:
    return _fmt(get_state().get("last_predict"))


def get_logs(n: int = 30) -> list[dict]:
    return get_state().get("logs", [])[:n]


# ── public write ──────────────────────────────────────────────────────────────

def set_pipeline_status(status: str, message: str = "") -> None:
    with _lock:
        s = _load()
        s["pipeline_status"]  = status
        s["pipeline_message"] = message
        _save(s)


def set_bootstrap_done(done: bool = True) -> None:
    with _lock:
        s = _load()
        s["bootstrap_done"] = done
        if done:
            s["pipeline_status"] = PipelineStatus.READY
        _save(s)


def set_last_update(details: dict | None = None) -> None:
    with _lock:
        s = _load()
        s["last_update"] = _now_iso()
        if details:
            s["last_update_details"] = details
        _save(s)


def set_last_train(model_name: str = "") -> None:
    with _lock:
        s = _load()
        s["last_train"] = _now_iso()
        s["last_model"] = model_name
        _save(s)


def set_last_predict(count: int = 0) -> None:
    with _lock:
        s = _load()
        s["last_predict"] = _now_iso()
        s["counts"]["predictions"] = count
        _save(s)


def update_counts(
    matches: int | None   = None,
    maps:    int | None   = None,
    teams:   int | None   = None,
    players: int | None   = None,
    feature_rows: int | None = None,
    predictions: int | None  = None,
) -> None:
    """Refresh any subset of entity counts."""
    with _lock:
        s = _load()
        c = s.setdefault("counts", _default()["counts"])
        if matches      is not None: c["matches"]      = matches
        if maps         is not None: c["maps"]         = maps
        if teams        is not None: c["teams"]        = teams
        if players      is not None: c["players"]      = players
        if feature_rows is not None: c["feature_rows"] = feature_rows
        if predictions  is not None: c["predictions"]  = predictions
        _save(s)


def refresh_db_counts() -> dict:
    """
    Read entity counts directly from SQLite and persist them.
    Safe to call at any time; returns the counts dict.
    """
    import sqlite3
    counts = _default()["counts"].copy()
    db = Path(config.DB_PATH)
    if not db.exists():
        return counts
    try:
        conn = sqlite3.connect(str(db))
        counts["matches"] = conn.execute(
            "SELECT COUNT(*) FROM matches WHERE winner_id IS NOT NULL"
        ).fetchone()[0] or 0
        counts["maps"]    = conn.execute(
            "SELECT COUNT(*) FROM maps"
        ).fetchone()[0] or 0
        counts["teams"]   = conn.execute(
            "SELECT COUNT(*) FROM teams"
        ).fetchone()[0] or 0
        counts["players"] = conn.execute(
            "SELECT COUNT(*) FROM players"
        ).fetchone()[0] or 0
        conn.close()
    except Exception:
        pass

    fp = Path(config.FEATURES_DIR) / "features.parquet"
    if fp.exists():
        try:
            import pandas as pd
            counts["feature_rows"] = len(pd.read_parquet(fp))
        except Exception:
            pass

    pred_p = Path(config.DATA_CLEAN) / "predictions_latest.csv"
    if pred_p.exists():
        try:
            import pandas as pd
            counts["predictions"] = len(pd.read_csv(pred_p))
        except Exception:
            pass

    update_counts(**counts)
    return counts


def add_log(action: str, status: str, details: Any = "") -> None:
    with _lock:
        s = _load()
        logs = s.get("logs", [])
        logs.insert(0, {
            "ts":      _now_iso(),
            "action":  action,
            "status":  status,
            "details": str(details)[:600],
        })
        s["logs"] = logs[:MAX_LOGS]
        _save(s)
