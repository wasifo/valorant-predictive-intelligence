"""
Model Lab — train, evaluate, and inspect the prediction model.

Includes: holdout metrics, confusion matrix, feature importance,
calibration analysis, and per-model comparison cards.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import io
import contextlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, page_header, section_label, status_badge
from src import state

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Lab · VAL INTEL",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _model_exists() -> bool:
    return (Path(config.MODELS_DIR) / "best_model.pkl").exists()


def _features_exist() -> bool:
    return (Path(config.FEATURES_DIR) / "features.parquet").exists()


def _load_bundle():
    import joblib
    return joblib.load(Path(config.MODELS_DIR) / "best_model.pkl")


def _model_age_days() -> float | None:
    p = Path(config.MODELS_DIR) / "best_model.pkl"
    if not p.exists():
        return None
    return (datetime.now(timezone.utc) - datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)).days


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = fn(*args, **kwargs)
        return True, buf.getvalue(), result
    except Exception as e:
        buf.write(f"\n[ERROR] {type(e).__name__}: {e}\n")
        return False, buf.getvalue(), None


def _load_holdout_predictions():
    """Load holdout rows with predictions. Returns (y_test, probs, preds, df) or None."""
    if not _model_exists() or not _features_exist():
        return None
    try:
        from src.evaluate import load_holdout_predictions
        holdout_df = load_holdout_predictions()
        if holdout_df.empty:
            return None
        return (
            holdout_df["actual_label"].to_numpy(),
            holdout_df["pred_prob"].to_numpy(),
            holdout_df["pred_label"].to_numpy(),
            holdout_df,
        )
    except Exception:
        return None


def _styled_metric_table(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    table = df.copy()
    table["accuracy"] = table["accuracy"].map(lambda value: f"{value:.1%}")
    table["log_loss"] = table["log_loss"].map(lambda value: f"{value:.4f}")
    table["brier"] = table["brier"].map(lambda value: f"{value:.4f}")
    table = table.rename(
        columns={
            label_col: label_col.replace("_", " ").title(),
            "accuracy": "Accuracy",
            "log_loss": "Log-Loss",
            "brier": "Brier",
            "n_samples": "Samples",
        }
    )
    return table


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    render_sidebar_navigation("model_lab")

    feat_ok  = _features_exist()
    model_ok = _model_exists()
    age      = _model_age_days()

    st.markdown(
        f"""
        <div style="font-size:0.82rem; padding:0.3rem 0; line-height:2.2;">
            Features &nbsp;{status_badge("READY"    if feat_ok  else "MISSING",
                                          "ok"       if feat_ok  else "warn")}<br>
            Model &nbsp;&nbsp;&nbsp;{status_badge("TRAINED" if model_ok else "UNTRAINED",
                                       "ok"       if model_ok else "warn")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if age is not None:
        age_status = "ok" if age < 7 else "warn"
        st.markdown(
            f'<div style="font-size:0.78rem; color:#8888aa; margin-top:0.2rem;">'
            f'Model age: {status_badge(f"{age}d old", age_status)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    if not feat_ok:
        st.warning("No feature matrix. Run the Pipeline Control first.")

    force_retrain = st.checkbox("Force retrain (ignore age)", value=False)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)
    st.caption(f"Last train: {state.last_train_str()}")

    if model_ok:
        try:
            bundle = _load_bundle()
            st.markdown(
                f"""
                <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                            border-radius:4px; padding:0.7rem; font-size:0.78rem; color:#8888aa;">
                    <div><b style="color:#e8e8f5;">{bundle.get('model_name','?').replace('_',' ').title()}</b></div>
                    <div>Features: {len(bundle.get('feature_cols',[]))}</div>
                    <div>Trained: {state.last_train_str()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────

page_header("Model Lab", "Train · evaluate · inspect the prediction model")

# ── Status strip ──────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Model Status", "Trained" if _model_exists() else "Not trained")
with c2:
    st.metric("Last Trained", state.last_train_str())
with c3:
    if _model_exists():
        try:
            b = _load_bundle()
            st.metric("Model Type", b.get("model_name", "?").replace("_", " ").title())
        except Exception:
            st.metric("Model Type", "Load error")
    else:
        st.metric("Model Type", "—")
with c4:
    st.metric("Feature Matrix",
              f"{pd.read_parquet(Path(config.FEATURES_DIR)/'features.parquet').shape[0]:,} rows"
              if _features_exist() else "—")

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.2rem 0;'>",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN BUTTON
# ─────────────────────────────────────────────────────────────────────────────

section_label("Train / Retrain")
st.markdown("<div style='margin-top:0.4rem;'></div>", unsafe_allow_html=True)

col_btn, col_info = st.columns([1.5, 6])
with col_btn:
    train_clicked = st.button("🤖 Train Model", width="stretch")
with col_info:
    st.markdown(
        """
        <div style="font-size:0.85rem; color:#8888aa; padding-top:0.5rem;">
            Trains Logistic Regression, Random Forest, and XGBoost on a time-ordered
            80/20 split. Picks the best model by holdout log-loss.
            Auto-skips if the model was trained within 7 days (override with
            <b style="color:#e8e8f5;">Force retrain</b> in the sidebar).
        </div>
        """,
        unsafe_allow_html=True,
    )

if train_clicked:
    if not feat_ok:
        st.error("No feature matrix found. Go to **Pipeline Control** → Build Features first.")
    else:
        from src.auto_pipeline import train_if_needed
        with st.status("Training models…", expanded=True) as train_status:
            result = train_if_needed(force=force_retrain)
            if result["trained"]:
                st.write(f"**Best model:** {result['model_name']}")
                metrics = result.get("metrics", {})
                for mname, mres in metrics.items():
                    hld = mres.get("holdout", {})
                    cv  = mres.get("cv", {})
                    st.write(
                        f"  **{mname}** — holdout: log-loss={hld.get('log_loss',0):.4f} "
                        f"acc={hld.get('accuracy',0):.1%}  |  "
                        f"CV: log-loss={cv.get('log_loss',0):.4f} acc={cv.get('accuracy',0):.1%}"
                    )
                train_status.update(
                    label=f"✓ Trained — best model: {result['model_name']}",
                    state="complete",
                )
            else:
                st.write(result.get("reason", "Skipped."))
                train_status.update(
                    label=f"Skipped: {result.get('reason','')}",
                    state="complete",
                )
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<hr style='border-color:rgba(255,255,255,0.06); margin:1.2rem 0;'>",
    unsafe_allow_html=True,
)
section_label("Evaluation Metrics")
st.markdown(
    '<div style="font-size:0.8rem; color:#8888aa; margin-bottom:0.75rem;">'
    'All metrics computed on the held-out 20% test set (time-ordered, no leakage).'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

if not _model_exists():
    st.markdown(
        """
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-radius:4px; padding:2.5rem; text-align:center; color:#8888aa;">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">🤖</div>
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.1rem; letter-spacing:0.06em;">
                No trained model yet
            </div>
            <div style="font-size:0.85rem; margin-top:0.4rem;">
                Click <b style="color:#ff4655;">Train Model</b> above.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # ── Live holdout metrics ──────────────────────────────────────────────────
    try:
        from src.evaluate import evaluate_model
        ok_eval, _, metrics = _capture(evaluate_model, verbose=False)

        if ok_eval and metrics:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Accuracy",    f"{metrics.get('accuracy', 0):.1%}",
                          help="Fraction of matches predicted correctly")
            with m2:
                st.metric("Log-Loss",    f"{metrics.get('log_loss', 0):.4f}",
                          help="Lower = better. Random guessing ≈ 0.693")
            with m3:
                st.metric("Brier Score", f"{metrics.get('brier', 0):.4f}",
                          help="Lower = better. Measures probability calibration.")
            with m4:
                st.metric("ROC-AUC",     f"{metrics.get('roc_auc', 0):.4f}",
                          help="Higher = better. 0.5 = random.")

            # ── metric explanations ───────────────────────────────────────────
            with st.expander("What do these metrics mean?"):
                st.markdown(
                    """
                    | Metric | What it measures | Good value |
                    |--------|-----------------|------------|
                    | **Accuracy** | % of matches the model calls correctly | > 55% (esports is hard) |
                    | **Log-Loss** | How well-calibrated the probabilities are | < 0.65 (baseline ≈ 0.693) |
                    | **Brier Score** | Mean squared error of probabilities | < 0.25 |
                    | **ROC-AUC** | Ability to rank winner vs loser | > 0.60 |

                    A log-loss improvement over baseline means the model adds real signal
                    beyond just "pick the Elo favourite."
                    """
                )

            # ── Improvement vs random ──────────────────────────────────────────
            st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)
            ic1, ic2, ic3 = st.columns(3)

            ll_val  = metrics.get("log_loss", 0.693)
            impr    = (0.693 - ll_val) / 0.693 * 100
            impr_color = "#00ff94" if impr > 5 else ("#ffb347" if impr > 0 else "#ff4655")

            with ic1:
                st.markdown(
                    f"""
                    <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                                border-radius:4px; padding:0.8rem 1rem;">
                        <div style="font-family:'Rajdhani',sans-serif; font-size:0.72rem;
                                    letter-spacing:0.1em; color:#8888aa; text-transform:uppercase;
                                    margin-bottom:0.3rem;">vs Random Baseline</div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:1.4rem;
                                    color:{impr_color};">{impr:+.1f}%</div>
                        <div style="font-size:0.75rem; color:#8888aa;">log-loss improvement</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ic2:
                n = metrics.get("n_samples", 0)
                st.markdown(
                    f"""
                    <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                                border-radius:4px; padding:0.8rem 1rem;">
                        <div style="font-family:'Rajdhani',sans-serif; font-size:0.72rem;
                                    letter-spacing:0.1em; color:#8888aa; text-transform:uppercase;
                                    margin-bottom:0.3rem;">Holdout Set</div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:1.4rem;
                                    color:#00d4ff;">{n:,}</div>
                        <div style="font-size:0.75rem; color:#8888aa;">test matches</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ic3:
                bundle = _load_bundle()
                mname  = bundle.get("model_name", "?").replace("_", " ").title()
                nf     = len(bundle.get("feature_cols", []))
                st.markdown(
                    f"""
                    <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                                border-radius:4px; padding:0.8rem 1rem;">
                        <div style="font-family:'Rajdhani',sans-serif; font-size:0.72rem;
                                    letter-spacing:0.1em; color:#8888aa; text-transform:uppercase;
                                    margin-bottom:0.3rem;">Active Model</div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:1.1rem;
                                    color:#7e5bef;">{mname}</div>
                        <div style="font-size:0.75rem; color:#8888aa;">{nf} features</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Could not compute live metrics — need at least 20% holdout samples.")

    except Exception as e:
        st.error(f"Evaluation error: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  PERFORMANCE BY REGION / TIER
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Performance by Region / Tier")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        "Grouped holdout metrics using real match metadata joined back by match_id."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        from src.evaluate import performance_by_region, performance_by_tier

        ok_region, _, region_perf = _capture(performance_by_region)
        ok_tier, _, tier_perf = _capture(performance_by_tier)
        perf_tab1, perf_tab2 = st.tabs(["By Region", "By Tier"])

        with perf_tab1:
            if ok_region and region_perf is not None and not region_perf.empty:
                region_plot = region_perf.sort_values("n_samples", ascending=True)
                fig_region = go.Figure()
                fig_region.add_trace(go.Bar(
                    x=region_plot["accuracy"],
                    y=region_plot["event_region"],
                    orientation="h",
                    name="Accuracy",
                    marker_color="#00d4ff",
                    text=[f"{v:.1%}" for v in region_plot["accuracy"]],
                    textposition="outside",
                ))
                fig_region.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                    font=dict(color="#8888aa", family="Rajdhani"),
                    xaxis=dict(tickformat=".0%", color="#8888aa", gridcolor="#2a2a50"),
                    yaxis=dict(color="#e8e8f5"),
                    margin=dict(l=10, r=40, t=10, b=10), height=320,
                    showlegend=False,
                )
                st.plotly_chart(fig_region, width="stretch")
                st.dataframe(
                    _styled_metric_table(region_perf, "event_region"),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Region-level evaluation is not available yet.")

        with perf_tab2:
            if ok_tier and tier_perf is not None and not tier_perf.empty:
                tier_plot = tier_perf.sort_values("n_samples", ascending=True)
                fig_tier = go.Figure()
                fig_tier.add_trace(go.Bar(
                    x=tier_plot["accuracy"],
                    y=tier_plot["event_tier"],
                    orientation="h",
                    name="Accuracy",
                    marker_color="#7e5bef",
                    text=[f"{v:.1%}" for v in tier_plot["accuracy"]],
                    textposition="outside",
                ))
                fig_tier.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                    font=dict(color="#8888aa", family="Rajdhani"),
                    xaxis=dict(tickformat=".0%", color="#8888aa", gridcolor="#2a2a50"),
                    yaxis=dict(color="#e8e8f5"),
                    margin=dict(l=10, r=40, t=10, b=10), height=280,
                    showlegend=False,
                )
                st.plotly_chart(fig_tier, width="stretch")
                st.dataframe(
                    _styled_metric_table(tier_perf, "event_tier"),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Tier-level evaluation is not available yet.")
    except Exception as e:
        st.warning(f"Could not compute grouped performance: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  CONFUSION MATRIX
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Confusion Matrix")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        'Rows = actual outcome, Columns = predicted outcome. '
        'Diagonal = correct predictions.'
        '</div>',
        unsafe_allow_html=True,
    )

    holdout = _load_holdout_predictions()
    if holdout is not None:
        y_test, probs_h, preds_h, _holdout_df = holdout
        try:
            from sklearn.metrics import confusion_matrix as _cm
            cm = _cm(y_test, preds_h)
            # cm[0,0]=TN, cm[0,1]=FP, cm[1,0]=FN, cm[1,1]=TP
            labels = ["Team B wins", "Team A wins"]
            fig_cm = go.Figure(go.Heatmap(
                z=cm,
                x=[f"Predicted: {l}" for l in labels],
                y=[f"Actual: {l}" for l in labels],
                text=cm,
                texttemplate="%{text}",
                colorscale=[[0, "#14142b"], [0.5, "#7e5bef"], [1, "#ff4655"]],
                showscale=False,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            ))
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                font=dict(color="#e8e8f5", family="Rajdhani", size=13),
                xaxis=dict(color="#8888aa"),
                yaxis=dict(color="#8888aa"),
                margin=dict(l=10, r=10, t=10, b=10), height=280,
            )
            cm_col, cm_legend_col = st.columns([2, 3])
            with cm_col:
                st.plotly_chart(fig_cm, width="stretch")
            with cm_legend_col:
                tn, fp, fn, tp = cm.ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                st.markdown(
                    f"""
                    <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                                border-radius:4px; padding:1rem; font-size:0.82rem;
                                line-height:2.2; margin-top:1rem;">
                        <div style="font-family:'Rajdhani',sans-serif; font-size:0.72rem;
                                    letter-spacing:0.12em; color:#8888aa; text-transform:uppercase;
                                    margin-bottom:0.5rem;">Team A Wins — Class Metrics</div>
                        <b>True Positives:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#00ff94;">
                            {tp:,}</span><br>
                        <b>True Negatives:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#00ff94;">
                            {tn:,}</span><br>
                        <b>False Positives:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#ff4655;">
                            {fp:,}</span><br>
                        <b>False Negatives:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#ff4655;">
                            {fn:,}</span><br>
                        <hr style="border-color:rgba(255,255,255,0.06); margin:0.4rem 0;">
                        <b>Precision:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#e8e8f5;">
                            {precision:.1%}</span><br>
                        <b>Recall:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#e8e8f5;">
                            {recall:.1%}</span><br>
                        <b>F1 Score:</b>
                        <span style="font-family:'Share Tech Mono',monospace; color:#7e5bef;">
                            {f1:.3f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.warning(f"Could not compute confusion matrix: {e}")
    else:
        st.info("Train a model and build features first.")

    # ─────────────────────────────────────────────────────────────────────────
    #  ALL MODELS CV COMPARISON CARDS
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Model Comparison")

    try:
        bundle     = _load_bundle()
        cv_results = bundle.get("results", {})
        best_model = bundle.get("model_name", "")

        if cv_results:
            model_cols = st.columns(len(cv_results))
            for col, (name, res) in zip(model_cols, cv_results.items()):
                hld      = res.get("holdout", {})
                cv       = res.get("cv", {})
                is_best  = name == best_model
                acc      = hld.get("accuracy", 0)
                ll       = hld.get("log_loss",  0)
                brier    = hld.get("brier",      0)
                cv_acc   = cv.get("accuracy",    0)
                border   = "#ff4655" if is_best else "rgba(255,255,255,0.06)"
                badge    = '&nbsp;<span style="background:rgba(255,70,85,0.15); color:#ff4655; border:1px solid #ff465533; border-radius:2px; font-size:0.6rem; padding:1px 5px;">BEST</span>' if is_best else ""

                with col:
                    st.markdown(
                        f"""
                        <div style="background:#1a1a35; border:1px solid {border};
                                    border-top:2px solid {border}; border-radius:4px;
                                    padding:0.9rem 1rem; text-align:center;">
                            <div style="font-family:'Rajdhani',sans-serif; font-size:1rem;
                                        font-weight:700; color:#e8e8f5; margin-bottom:0.5rem;">
                                {name.replace('_',' ').title()}{badge}
                            </div>
                            <div style="font-family:'Share Tech Mono',monospace;
                                        font-size:0.75rem; color:#8888aa; line-height:2.0;
                                        text-align:left;">
                                Holdout acc &nbsp;<b style="color:#00ff94;">{acc:.1%}</b><br>
                                Holdout ll &nbsp;&nbsp;<b style="color:#ff4655;">{ll:.4f}</b><br>
                                Brier score &nbsp;<b style="color:#7e5bef;">{brier:.4f}</b><br>
                                CV accuracy &nbsp;<b style="color:#00d4ff;">{cv_acc:.1%}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
            with st.expander("Full CV results table"):
                rows = []
                for name, res in cv_results.items():
                    cv  = res.get("cv", {})
                    hld = res.get("holdout", {})
                    is_best = name == best_model
                    rows.append({
                        "Model":         ("★ " if is_best else "  ") + name.replace("_", " ").title(),
                        "CV Log-Loss":   f"{cv.get('log_loss',  0):.4f}",
                        "CV Accuracy":   f"{cv.get('accuracy',  0):.1%}",
                        "CV Brier":      f"{cv.get('brier',     0):.4f}",
                        "Hold Log-Loss": f"{hld.get('log_loss', 0):.4f}",
                        "Hold Accuracy": f"{hld.get('accuracy', 0):.1%}",
                        "Hold Brier":    f"{hld.get('brier',    0):.4f}",
                    })
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("No cross-validation results stored. Retrain the model to see them.")
    except Exception as e:
        st.warning(f"Could not load model comparison: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  FEATURE IMPORTANCE
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Feature Importance")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        'Which input signals drive the model predictions most. '
        'For tree models: mean impurity decrease. For logistic: absolute coefficient magnitude.'
        '</div>',
        unsafe_allow_html=True,
    )

    try:
        from src.evaluate import feature_importance
        ok_fi, _, fi_df = _capture(feature_importance, top_n=20)

        if ok_fi and fi_df is not None and not fi_df.empty:
            fi_plot = fi_df.sort_values("importance").tail(15)
            fig = go.Figure(go.Bar(
                x=fi_plot["importance"],
                y=fi_plot["feature"],
                orientation="h",
                marker=dict(
                    color=fi_plot["importance"],
                    colorscale=[[0, "#2a2a50"], [0.5, "#7e5bef"], [1, "#ff4655"]],
                    showscale=False,
                ),
                text=[f"{v:.4f}" for v in fi_plot["importance"]],
                textposition="outside",
                textfont=dict(color="#8888aa", size=10),
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                font=dict(color="#8888aa", family="Rajdhani"),
                xaxis=dict(gridcolor="#2a2a50", color="#8888aa"),
                yaxis=dict(gridcolor="rgba(0,0,0,0)", color="#e8e8f5", tickfont=dict(size=11)),
                margin=dict(l=10, r=60, t=10, b=10), height=420,
            )
            st.plotly_chart(fig, width="stretch")

            with st.expander("Full feature importance table"):
                st.dataframe(fi_df, width="stretch", hide_index=True)
        else:
            st.info("Feature importance not available for this model type.")
    except Exception as e:
        st.warning(f"Could not compute feature importance: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  CALIBRATION CHART
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Calibration Analysis")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        "A well-calibrated model follows the diagonal — when it predicts 70%, "
        "the outcome happens ~70% of the time. Deviation means over- or under-confidence."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        from src.evaluate import calibration_analysis
        ok_cal, _, cal_df = _capture(calibration_analysis)

        if ok_cal and cal_df is not None and not cal_df.empty:
            # compute calibration summary stats
            if holdout is not None:
                y_t, p_t, _pred_t, _holdout_df = holdout
                mean_pred = float(np.mean(p_t))
                mean_actual = float(np.mean(y_t))
                calibration_error = float(np.mean(np.abs(cal_df["mean_pred"] - cal_df["mean_actual"])))
                cal_col1, cal_col2, cal_col3 = st.columns(3)
                with cal_col1:
                    st.markdown(
                        f'<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05); '
                        f'border-radius:4px; padding:0.7rem 0.9rem; text-align:center;">'
                        f'<div style="font-size:0.67rem; color:#8888aa; text-transform:uppercase; '
                        f'letter-spacing:0.1em; margin-bottom:0.2rem;">Mean Predicted</div>'
                        f'<div style="font-family:\'Share Tech Mono\',monospace; '
                        f'font-size:1.2rem; color:#7e5bef;">{mean_pred:.1%}</div></div>',
                        unsafe_allow_html=True,
                    )
                with cal_col2:
                    st.markdown(
                        f'<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05); '
                        f'border-radius:4px; padding:0.7rem 0.9rem; text-align:center;">'
                        f'<div style="font-size:0.67rem; color:#8888aa; text-transform:uppercase; '
                        f'letter-spacing:0.1em; margin-bottom:0.2rem;">Mean Actual</div>'
                        f'<div style="font-family:\'Share Tech Mono\',monospace; '
                        f'font-size:1.2rem; color:#00d4ff;">{mean_actual:.1%}</div></div>',
                        unsafe_allow_html=True,
                    )
                with cal_col3:
                    ece_color = "#00ff94" if calibration_error < 0.05 else "#ffb347"
                    st.markdown(
                        f'<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05); '
                        f'border-radius:4px; padding:0.7rem 0.9rem; text-align:center;">'
                        f'<div style="font-size:0.67rem; color:#8888aa; text-transform:uppercase; '
                        f'letter-spacing:0.1em; margin-bottom:0.2rem;">Cal. Error (ECE)</div>'
                        f'<div style="font-family:\'Share Tech Mono\',monospace; '
                        f'font-size:1.2rem; color:{ece_color};">{calibration_error:.4f}</div></div>',
                        unsafe_allow_html=True,
                    )
                st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(color="#444466", dash="dash", width=1),
                name="Perfect calibration",
            ))
            fig.add_trace(go.Scatter(
                x=cal_df["mean_pred"], y=cal_df["mean_actual"],
                mode="lines+markers",
                line=dict(color="#ff4655", width=2),
                marker=dict(size=8, color="#ff4655", line=dict(color="#0d0d1a", width=2)),
                name="Model calibration",
                hovertemplate=(
                    "Predicted: %{x:.1%}<br>Actual: %{y:.1%}"
                    "<br>Count: %{customdata}<extra></extra>"
                ),
                customdata=cal_df["count"],
            ))
            fig.update_layout(
                xaxis_title="Mean predicted probability",
                yaxis_title="Fraction of positives (actual)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                font=dict(color="#8888aa", family="Rajdhani"),
                xaxis=dict(tickformat=".0%", range=[0, 1],
                           gridcolor="#2a2a50", color="#8888aa"),
                yaxis=dict(tickformat=".0%", range=[0, 1],
                           gridcolor="#2a2a50", color="#8888aa"),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8888aa")),
                margin=dict(l=10, r=10, t=10, b=10), height=340,
            )
            st.plotly_chart(fig, width="stretch")

            with st.expander("Calibration table"):
                st.dataframe(cal_df, width="stretch", hide_index=True)
        else:
            st.info("Not enough holdout data for calibration analysis.")
    except Exception as e:
        st.warning(f"Could not compute calibration: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  PERFORMANCE OVER TIME
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
        unsafe_allow_html=True,
    )
    section_label("Performance Over Time")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        "Persisted training history for holdout metrics, calibration, and model selection."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        from src.model_history import load_training_history

        history_df = load_training_history()
        if history_df.empty:
            st.info("No persisted training history yet. Train the model to start tracking runs.")
        else:
            history_df = history_df.copy()
            history_df["run_label"] = history_df["created_at"].dt.strftime("%Y-%m-%d %H:%M")
            history_df["selected_model_label"] = (
                history_df["selected_model"].fillna("unknown").astype(str).str.replace("_", " ").str.title()
            )

            hist_col1, hist_col2 = st.columns(2)
            with hist_col1:
                fig_acc = go.Figure()
                fig_acc.add_trace(go.Scatter(
                    x=history_df["created_at"],
                    y=history_df["holdout_accuracy"],
                    mode="lines+markers",
                    line=dict(color="#00d4ff", width=2),
                    marker=dict(color="#00d4ff", size=8),
                    customdata=history_df["selected_model_label"],
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M}<br>Accuracy: %{y:.1%}"
                        "<br>Model: %{customdata}<extra></extra>"
                    ),
                    name="Holdout accuracy",
                ))
                fig_acc.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                    font=dict(color="#8888aa", family="Rajdhani"),
                    xaxis=dict(color="#8888aa", gridcolor="#2a2a50"),
                    yaxis=dict(color="#8888aa", tickformat=".0%", gridcolor="#2a2a50"),
                    margin=dict(l=10, r=10, t=10, b=10), height=280,
                    showlegend=False,
                )
                st.plotly_chart(fig_acc, width="stretch")

            with hist_col2:
                fig_ll = go.Figure()
                fig_ll.add_trace(go.Scatter(
                    x=history_df["created_at"],
                    y=history_df["holdout_log_loss"],
                    mode="lines+markers",
                    line=dict(color="#ff4655", width=2),
                    marker=dict(color="#ff4655", size=8),
                    customdata=history_df["selected_model_label"],
                    hovertemplate=(
                        "%{x|%Y-%m-%d %H:%M}<br>Log-Loss: %{y:.4f}"
                        "<br>Model: %{customdata}<extra></extra>"
                    ),
                    name="Holdout log-loss",
                ))
                fig_ll.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
                    font=dict(color="#8888aa", family="Rajdhani"),
                    xaxis=dict(color="#8888aa", gridcolor="#2a2a50"),
                    yaxis=dict(color="#8888aa", gridcolor="#2a2a50"),
                    margin=dict(l=10, r=10, t=10, b=10), height=280,
                    showlegend=False,
                )
                st.plotly_chart(fig_ll, width="stretch")

            history_table = history_df[[
                "created_at",
                "selected_model_label",
                "training_rows",
                "holdout_rows",
                "holdout_accuracy",
                "holdout_log_loss",
                "calibration_error",
            ]].copy()
            history_table = history_table.sort_values("created_at", ascending=False)
            history_table["created_at"] = history_table["created_at"].dt.strftime("%Y-%m-%d %H:%M")
            history_table["holdout_accuracy"] = history_table["holdout_accuracy"].map(
                lambda value: f"{value:.1%}" if pd.notna(value) else "—"
            )
            history_table["holdout_log_loss"] = history_table["holdout_log_loss"].map(
                lambda value: f"{value:.4f}" if pd.notna(value) else "—"
            )
            history_table["calibration_error"] = history_table["calibration_error"].map(
                lambda value: f"{value:.4f}" if pd.notna(value) else "—"
            )
            history_table = history_table.rename(
                columns={
                    "created_at": "Run",
                    "selected_model_label": "Selected model",
                    "training_rows": "Train rows",
                    "holdout_rows": "Holdout rows",
                    "holdout_accuracy": "Accuracy",
                    "holdout_log_loss": "Log-Loss",
                    "calibration_error": "Cal. Error",
                }
            )
            st.dataframe(history_table, width="stretch", hide_index=True)
    except Exception as e:
        st.warning(f"Could not load training history: {e}")
