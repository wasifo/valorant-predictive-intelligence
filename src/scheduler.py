"""
Background auto-update scheduler.

On first process start:
  - Calls auto_init_if_empty() which runs the full bootstrap if needed
  - After bootstrap completes, switches to maintenance mode

In maintenance mode:
  - Wakes every UPDATE_INTERVAL_HOURS and calls update_pipeline()
  - Only ingests recent pages (no full backfill)

Safe to call start_scheduler() multiple times — only one thread runs.
"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger("val_intel.scheduler")

_thread:      threading.Thread | None = None
_stop_event:  threading.Event         = threading.Event()
_lock:        threading.Lock          = threading.Lock()

DEFAULT_INTERVAL = 6 * 60 * 60   # 6 hours in seconds
_POLL_TICK       = 5              # seconds between loop ticks (responsive stop)


# ── public ────────────────────────────────────────────────────────────────────

def start_scheduler(interval_seconds: int = DEFAULT_INTERVAL) -> None:
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            logger.debug("[scheduler] Already running — skip start")
            return
        _stop_event.clear()
        _thread = threading.Thread(
            target=_run_loop,
            args=(interval_seconds,),
            daemon=True,
            name="val-intel-scheduler",
        )
        _thread.start()
        logger.info(
            f"[scheduler] Started  interval={interval_seconds}s "
            f"({interval_seconds/3600:.1f}h)"
        )


def stop_scheduler() -> None:
    _stop_event.set()
    logger.info("[scheduler] Stop requested")


def is_running() -> bool:
    return _thread is not None and _thread.is_alive()


def status() -> dict:
    return {
        "running":        is_running(),
        "interval_hours": DEFAULT_INTERVAL / 3600,
        "thread_name":    _thread.name if _thread else None,
    }


# ── internal loop ─────────────────────────────────────────────────────────────

def _run_loop(interval: int) -> None:
    from src.auto_pipeline import auto_init_if_empty, needs_update, update_pipeline
    from src import state
    from config import PipelineStatus

    logger.info("[scheduler] Thread started — running bootstrap check")

    # ── Bootstrap (runs once; idempotent if already done) ────────────────────
    try:
        state.add_log("scheduler", "started", "Bootstrap check")
        triggered = auto_init_if_empty()
        if triggered:
            logger.info("[scheduler] Bootstrap complete — switching to maintenance mode")
        else:
            logger.info("[scheduler] Bootstrap already done — maintenance mode")
    except Exception as exc:
        logger.error(f"[scheduler] Bootstrap error: {exc}")
        state.add_log("scheduler", "error", f"Bootstrap: {exc}")
        state.set_pipeline_status(PipelineStatus.ERROR, str(exc))

    # ── Maintenance loop ──────────────────────────────────────────────────────
    elapsed = 0
    while not _stop_event.is_set():
        time.sleep(_POLL_TICK)
        elapsed += _POLL_TICK

        if elapsed >= interval:
            elapsed = 0
            _run_maintenance()

    logger.info("[scheduler] Thread exiting")


def _run_maintenance() -> None:
    from src.auto_pipeline import update_pipeline
    from src.daily_intel import delete_old_posts, generate_daily_posts
    from src import state
    from config import PipelineStatus

    # Don't run maintenance during bootstrap
    if state.is_bootstrapping():
        return

    state.add_log("scheduler", "started", "Scheduled maintenance update")
    try:
        results = update_pipeline(retrain=True)
        errs    = results.get("errors", [])
        status  = "success" if not errs else "partial"
        state.add_log(
            "scheduler", status,
            f"new={results.get('new_matches',0)} "
            f"feat={results.get('feature_rows',0)} "
            f"pred={results.get('predictions',0)} "
            f"err={errs}",
        )
        logger.info(f"[scheduler] Maintenance update: {status}")
    except Exception as exc:
        state.add_log("scheduler", "error", str(exc))
        logger.error(f"[scheduler] Maintenance update failed: {exc}")

    # ── Daily Intel generation ────────────────────────────────────────────────
    try:
        ids = generate_daily_posts(scope="last_30_days", force=False)
        if ids:
            state.add_log("scheduler", "success", f"Daily intel: generated {len(ids)} post(s)")
            logger.info(f"[scheduler] Daily intel: {len(ids)} post(s) generated")
        delete_old_posts(keep_days=30)
    except Exception as exc:
        logger.warning(f"[scheduler] Daily intel generation failed: {exc}")
