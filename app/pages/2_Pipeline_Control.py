"""
Pipeline Control — data ingestion, feature rebuild, training, prediction.

All pipeline work is delegated to src.auto_pipeline.update_pipeline()
which handles ingest → elo → features → train → predict in a single call.
Individual step buttons let advanced users run steps separately.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from app.sidebar_nav import render_sidebar_navigation
from app.prediction_utils import predictions_age_hours
from app.styles import inject_css, page_header, section_label, status_badge
from src import state

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pipeline Control · VAL INTEL",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _query(sql: str) -> pd.DataFrame:
    db = Path(config.DB_PATH)
    if not db.exists():
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(str(db))
        df = pd.read_sql_query(sql, conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def _scalar(sql: str, default=0):
    df = _query(sql)
    if df.empty:
        return default
    v = df.iloc[0, 0]
    return v if v is not None else default


def _load_pipeline_audit() -> dict:
    try:
        from src.scrape_audit import build_pipeline_audit_report
        return build_pipeline_audit_report()
    except Exception:
        return {}


def _counter_frame(counter: dict, label: str, value_label: str) -> pd.DataFrame:
    if not counter:
        return pd.DataFrame(columns=[label, value_label])
    rows = [{label: key, value_label: value} for key, value in counter.items()]
    return pd.DataFrame(rows).sort_values(value_label, ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    render_sidebar_navigation("pipeline_control")

    st.markdown("**Ingest settings**")
    pages_input = st.number_input(
        "Recent pages to scrape",
        min_value=1, max_value=100, value=5, step=1,
        help="Each page ≈ 20 match results. More pages = more history but slower.",
    )

    event_keys = list(config.VCT_EVENT_IDS.keys())
    selected_event = st.selectbox(
        "Or: specific VCT event",
        ["(use recent pages)"] + event_keys,
    )

    force_retrain = st.checkbox(
        "Force retrain",
        value=False,
        help="Retrain even if model is recent.",
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)

    # data freshness trust signal
    _pred_age = predictions_age_hours()
    if _pred_age is not None:
        _fl = "FRESH" if _pred_age < 1 else f"{_pred_age:.0f}h OLD"
        st.markdown(
            f'<div style="font-size:0.78rem; color:#8888aa; margin-top:0.4rem;">'
            f'Predictions &nbsp;{status_badge(_fl, "ok" if _pred_age < 4 else "warn")}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)
    st.caption(f"Last update: {state.last_update_str()}")


# ─────────────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────

page_header("Pipeline Control", "Pull fresh data · rebuild features · train · predict")

# ── Live DB stats ─────────────────────────────────────────────────────────────
total_matches  = _scalar("SELECT COUNT(*) FROM matches WHERE winner_id IS NOT NULL")
total_teams    = _scalar("SELECT COUNT(*) FROM teams")
total_maps     = _scalar("SELECT COUNT(*) FROM maps")
feat_ready     = (Path(config.FEATURES_DIR) / "features.parquet").exists()
model_ready    = (Path(config.MODELS_DIR) / "best_model.pkl").exists()

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Matches",       f"{total_matches:,}" if total_matches else "—")
with c2:
    st.metric("Teams",         f"{total_teams:,}"   if total_teams   else "—")
with c3:
    st.metric("Maps Recorded", f"{total_maps:,}"    if total_maps    else "—")
with c4:
    st.markdown(
        f'<div style="margin-top:0.3rem;">'
        f'{status_badge("Features READY" if feat_ready else "Features MISSING", "ok" if feat_ready else "warn")}'
        f'</div>',
        unsafe_allow_html=True,
    )
with c5:
    st.markdown(
        f'<div style="margin-top:0.3rem;">'
        f'{status_badge("Model READY" if model_ready else "Model MISSING", "ok" if model_ready else "warn")}'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.2rem 0;'>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN ACTION BUTTONS
# ─────────────────────────────────────────────────────────────────────────────

section_label("Pipeline Controls")
st.markdown("<div style='margin-top:0.4rem;'></div>", unsafe_allow_html=True)

col_full, col_sep, col_ingest, col_elo, col_feat = st.columns([2, 0.1, 1.2, 1.2, 1.2])

with col_full:
    btn_full = st.button(
        "⚡ Full Update Pipeline",
        width="stretch",
        help="Ingest → Elo → Features → Train → Predict  (recommended)",
    )

with col_ingest:
    btn_ingest = st.button("1 · Ingest Only",      width="stretch")
with col_elo:
    btn_elo    = st.button("2 · Recompute Elo",    width="stretch")
with col_feat:
    btn_features = st.button("3 · Rebuild Features", width="stretch")

col_train, col_pred, col_spacer = st.columns([1.2, 1.2, 3.8])
with col_train:
    btn_train = st.button("4 · Train Model",          width="stretch")
with col_pred:
    btn_pred  = st.button("5 · Generate Predictions", width="stretch")

st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)

section_label("Stats Data")
st.markdown(
    '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.55rem;">'
    'Re-parse cached completed-match pages to rebuild player, map, and round stats for the Stats Center.'
    '</div>',
    unsafe_allow_html=True,
)
btn_stats_refresh = st.button("🧠 Refresh Stats Tables", width="stretch")
st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  PIPELINE EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def _get_event_id():
    if selected_event and selected_event != "(use recent pages)":
        return config.VCT_EVENT_IDS.get(selected_event, selected_event)
    return None


# ── Full pipeline ─────────────────────────────────────────────────────────────
if btn_full:
    from src.auto_pipeline import update_pipeline
    eid = _get_event_id()

    with st.status("Running full pipeline…", expanded=True) as pipeline_status:
        results = update_pipeline(
            pages=int(pages_input),
            event_id=eid,
            retrain=True,
            force_retrain=force_retrain,
        )
        for line in results.get("log", []):
            st.write(line)

        errs = results.get("errors", [])
        pipeline_status.update(
            label=(
                f"✓ Complete — {results['new_matches']} new matches, "
                f"{results['feature_rows']} features, "
                f"{results['predictions']} predictions"
                + (f"  ⚠ {len(errs)} error(s)" if errs else "")
            ),
            state="complete" if not errs else "error",
        )
    st.rerun()


# ── Ingest only ───────────────────────────────────────────────────────────────
elif btn_ingest:
    eid = _get_event_id()

    with st.status("Ingesting data from VLR.gg…", expanded=True) as s:
        import io, contextlib
        from src.ingest import Ingestor
        buf = io.StringIO()

        def _do():
            ing = Ingestor()
            if eid:
                return ing.ingest_event(eid)
            return ing.ingest_recent_pages(n=int(pages_input))

        try:
            with contextlib.redirect_stdout(buf):
                new = _do()
            state.set_last_update({"new_matches": new})
            state.add_log("ingest", "success", f"{new} new matches")
            st.write(buf.getvalue().strip() or f"Done — {new} new matches added.")
            s.update(label=f"✓ Ingested {new} new matches", state="complete")
        except Exception as e:
            state.add_log("ingest", "error", str(e))
            st.error(str(e))
            s.update(label="Ingest failed", state="error")
    st.rerun()


# ── Stats refresh ────────────────────────────────────────────────────────────
elif btn_stats_refresh:
    from src.ingest import Ingestor

    with st.status("Refreshing cached match stats…", expanded=True) as refresh_status:
        result = Ingestor().refresh_completed_stats()
        refresh_status.update(
            label=(
                f"✓ Rebuilt stats for {result.get('refreshed', 0)} match(es)"
                + (f" · {result.get('failed', 0)} failed" if result.get("failed", 0) else "")
            ),
            state="complete" if not result.get("failed", 0) else "error",
        )
    st.rerun()


# ── Elo only ──────────────────────────────────────────────────────────────────
elif btn_elo:
    with st.status("Recomputing Elo ratings…", expanded=True) as s:
        import io, contextlib
        from src.elo import compute_overall_elo, compute_map_elo
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                compute_overall_elo()
                compute_map_elo()
            state.add_log("elo", "success", "Overall + map Elo recomputed")
            st.write(buf.getvalue().strip() or "Elo ratings updated.")
            s.update(label="✓ Elo recomputed", state="complete")
        except Exception as e:
            state.add_log("elo", "error", str(e))
            st.error(str(e))
            s.update(label="Elo failed", state="error")
    st.rerun()


# ── Features only ─────────────────────────────────────────────────────────────
elif btn_features:
    with st.status("Rebuilding feature matrix…", expanded=True) as s:
        import io, contextlib
        from src.features import build_feature_matrix
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                df = build_feature_matrix(save=True)
            state.add_log("features", "success", f"{len(df)} rows")
            st.write(buf.getvalue().strip() or f"{len(df)} feature rows built.")
            s.update(label=f"✓ {len(df)} feature rows built", state="complete")
        except Exception as e:
            state.add_log("features", "error", str(e))
            st.error(str(e))
            s.update(label="Feature build failed", state="error")
    st.rerun()


# ── Train only ────────────────────────────────────────────────────────────────
elif btn_train:
    from src.auto_pipeline import train_if_needed
    with st.status("Training model…", expanded=True) as s:
        result = train_if_needed(force=force_retrain)
        if result["trained"]:
            st.write(f"Best model: **{result['model_name']}**")
            metrics = result.get("metrics", {})
            for name, res in metrics.items():
                hld = res.get("holdout", {})
                st.write(
                    f"  {name}: log-loss={hld.get('log_loss', '?'):.4f}  "
                    f"acc={hld.get('accuracy', '?'):.1%}"
                )
            s.update(label=f"✓ Trained — best: {result['model_name']}", state="complete")
        else:
            st.write(result.get("reason", "Skipped"))
            s.update(label=f"Skipped: {result.get('reason', '')}", state="complete")
    st.rerun()


# ── Predict only ──────────────────────────────────────────────────────────────
elif btn_pred:
    from src.auto_pipeline import generate_predictions
    with st.status("Generating predictions…", expanded=True) as s:
        df = generate_predictions()
        if df.empty:
            st.write("No upcoming matches found, or model not ready.")
            s.update(label="No predictions generated", state="complete")
        else:
            st.write(f"{len(df)} predictions saved.")
            s.update(label=f"✓ {len(df)} predictions generated", state="complete")
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  SCRAPER / DATA AUDIT
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
    unsafe_allow_html=True,
)
section_label("Scraper & Data Audit")

audit_report = _load_pipeline_audit()
if not audit_report:
    st.info("Audit report unavailable. Generate predictions once to create the latest scrape report.")
else:
    schedule_audit = audit_report.get("schedule_scrape", {})
    dataset_audit = audit_report.get("dataset", {})
    predictions_audit = audit_report.get("predictions", {})
    major_presence = audit_report.get("major_region_presence", {})

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.metric("Schedule Scrape", f"{schedule_audit.get('matches_scraped', 0):,} matches")
    with a2:
        st.metric("Completed Dataset", f"{dataset_audit.get('matches_scraped', 0):,} matches")
    with a3:
        st.metric("Saved Predictions", f"{predictions_audit.get('matches_scraped', 0):,} rows")
    with a4:
        healthy_major_regions = sum(1 for values in major_presence.values() if all(values.values()))
        st.metric("Major VCT Coverage", f"{healthy_major_regions}/{len(major_presence) or 4}")

    warnings = audit_report.get("warnings", [])
    if warnings:
        st.markdown(
            '<div style="font-size:0.8rem; color:#ffb347; margin:0.6rem 0 0.2rem;">'
            'Audit warnings</div>',
            unsafe_allow_html=True,
        )
        for warning in warnings[:8]:
            st.caption(f"• {warning}")

    audit_tab1, audit_tab2, audit_tab3 = st.tabs(
        ["Region / Tier Coverage", "Major VCT Regions", "Detected Events"]
    )

    with audit_tab1:
        region_col, tier_col = st.columns(2)
        with region_col:
            region_df = _counter_frame(dataset_audit.get("counts_by_region", {}), "Region", "Completed matches")
            if region_df.empty:
                st.info("No region audit data yet.")
            else:
                st.dataframe(region_df, width="stretch", hide_index=True)
        with tier_col:
            tier_df = _counter_frame(dataset_audit.get("counts_by_tier", {}), "Tier", "Completed matches")
            if tier_df.empty:
                st.info("No tier audit data yet.")
            else:
                st.dataframe(tier_df, width="stretch", hide_index=True)

        st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)
        pred_region_df = _counter_frame(predictions_audit.get("counts_by_region", {}), "Region", "Prediction rows")
        if not pred_region_df.empty:
            st.dataframe(pred_region_df, width="stretch", hide_index=True)

    with audit_tab2:
        rows = []
        for region, presence in major_presence.items():
            rows.append(
                {
                    "Region": region,
                    "Schedule scrape": "Yes" if presence.get("schedule") else "No",
                    "Completed dataset": "Yes" if presence.get("dataset") else "No",
                    "Saved predictions": "Yes" if presence.get("predictions") else "No",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with audit_tab3:
        event_rows = pd.DataFrame(
            {
                "Schedule events": pd.Series(schedule_audit.get("event_names_detected", [])),
                "Dataset events": pd.Series(dataset_audit.get("event_names_detected", [])),
                "Prediction events": pd.Series(predictions_audit.get("event_names_detected", [])),
            }
        )
        if event_rows.empty:
            st.info("No detected events yet.")
        else:
            st.dataframe(event_rows, width="stretch", hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ACTIVITY LOG
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
    unsafe_allow_html=True,
)
section_label("Activity Log")

logs = state.get_logs(30)

if not logs:
    st.info("No activity recorded yet. Run the pipeline to see logs here.")
else:
    STATUS_COLORS = {
        "success":  "#00ff94",
        "complete": "#00ff94",
        "error":    "#ff4655",
        "started":  "#00d4ff",
        "partial":  "#ffb347",
        "skipped":  "#8888aa",
    }
    for entry in logs:
        color = STATUS_COLORS.get(entry.get("status", ""), "#8888aa")
        st.markdown(
            f"""
            <div style="display:flex; gap:10px; padding:0.28rem 0;
                        border-bottom:1px solid rgba(255,255,255,0.04);
                        font-family:'Share Tech Mono',monospace; font-size:0.75rem;">
                <span style="color:#666688; min-width:150px;">{entry.get('ts','')[:16]}</span>
                <span style="color:{color}; min-width:65px; font-weight:600;">
                    {entry.get('status','').upper()}</span>
                <span style="color:#8888aa; min-width:130px;">{entry.get('action','')}</span>
                <span style="color:#aaaacc; word-break:break-all;">{entry.get('details','')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  DATABASE INSPECTOR (tabs)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
    unsafe_allow_html=True,
)
section_label("Database Inspector")

tab_events, tab_teams, tab_recent = st.tabs(
    ["Matches by Event", "Teams + Elo", "Recent Matches"]
)

with tab_events:
    df = _query("""
        SELECT event, COUNT(*) AS matches
        FROM   matches WHERE winner_id IS NOT NULL
        GROUP  BY event ORDER BY matches DESC LIMIT 30
    """)
    if df.empty:
        st.info("No data yet.")
    else:
        st.dataframe(df, width="stretch", hide_index=True)

with tab_teams:
    df = _query("""
        SELECT t.team_name,
               COUNT(DISTINCT m.match_id) AS matches_played,
               ROUND(e.elo, 1)            AS current_elo
        FROM   teams t
        LEFT JOIN matches m ON (m.team_a_id = t.team_id OR m.team_b_id = t.team_id)
        LEFT JOIN (
            SELECT team_id, elo
            FROM   elo_ratings
            WHERE  map_name = 'overall'
              AND  date = (
                       SELECT MAX(date) FROM elo_ratings e2
                       WHERE  e2.team_id  = elo_ratings.team_id
                         AND  e2.map_name = 'overall'
                   )
        ) e ON e.team_id = t.team_id
        GROUP  BY t.team_id
        ORDER  BY matches_played DESC
        LIMIT  50
    """)
    if df.empty:
        st.info("No team data yet.")
    else:
        st.dataframe(df, width="stretch", hide_index=True)

with tab_recent:
    df = _query("""
        SELECT m.date, ta.team_name team_a, tb.team_name team_b,
               m.team_a_score, m.team_b_score, m.event
        FROM   matches m
        JOIN   teams ta ON ta.team_id = m.team_a_id
        JOIN   teams tb ON tb.team_id = m.team_b_id
        WHERE  m.winner_id IS NOT NULL
        ORDER  BY m.date DESC LIMIT 25
    """)
    if df.empty:
        st.info("No data yet.")
    else:
        df["date"] = df["date"].str[:10]
        st.dataframe(df, width="stretch", hide_index=True)
