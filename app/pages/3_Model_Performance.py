"""
Model Performance Page — train, evaluate, and inspect the model.

Uses src.auto_pipeline.train_if_needed() for all training decisions.
Reads live holdout metrics from the saved model bundle.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import io
import contextlib
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from app.styles import inject_css, page_header, section_label, status_badge
from src import state

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Performance · VAL INTEL",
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
    return (datetime.utcnow() - datetime.fromtimestamp(p.stat().st_mtime)).days


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = fn(*args, **kwargs)
        return True, buf.getvalue(), result
    except Exception as e:
        buf.write(f"\n[ERROR] {type(e).__name__}: {e}\n")
        return False, buf.getvalue(), None


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding:1.2rem 0 1rem;">
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.6rem;
                        font-weight:700; letter-spacing:0.12em; color:#ff4655;">
                ◈ VAL INTEL
            </div>
        </div>
        <hr style="border-color:rgba(255,70,85,0.2);">
        """,
        unsafe_allow_html=True,
    )

    feat_ok  = _features_exist()
    model_ok = _model_exists()
    age      = _model_age_days()

    st.markdown(
        f"""
        <div style="font-size:0.82rem; padding:0.3rem 0; line-height:2.2;">
            Features &nbsp;{status_badge("READY" if feat_ok else "MISSING",
                                          "ok" if feat_ok else "warn")}<br>
            Model &nbsp;&nbsp;&nbsp;{status_badge("TRAINED" if model_ok else "UNTRAINED",
                                       "ok" if model_ok else "warn")}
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
        st.warning("No feature matrix. Run the Data Update pipeline first.")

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
                    <div><b style="color:#e8e8f5;">{bundle.get('model_name','?').title()}</b></div>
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

page_header("Model Performance", "Train · evaluate · inspect the prediction model")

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

st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin:1.2rem 0;'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN BUTTON
# ─────────────────────────────────────────────────────────────────────────────

section_label("Train / Retrain")
st.markdown("<div style='margin-top:0.4rem;'></div>", unsafe_allow_html=True)

col_btn, col_info = st.columns([1.5, 6])
with col_btn:
    train_clicked = st.button("🤖 Train Model", use_container_width=True)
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
        st.error("No feature matrix found. Go to **Data Update** → Build Features first.")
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

st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin:1.2rem 0;'>", unsafe_allow_html=True)
section_label("Evaluation Metrics")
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
                st.metric("Accuracy",   f"{metrics.get('accuracy', 0):.1%}",
                          help="Fraction of matches predicted correctly")
            with m2:
                st.metric("Log-Loss",   f"{metrics.get('log_loss', 0):.4f}",
                          help="Lower = better. Random guessing ≈ 0.693")
            with m3:
                st.metric("Brier Score", f"{metrics.get('brier', 0):.4f}",
                          help="Lower = better. Measures probability calibration.")
            with m4:
                st.metric("ROC-AUC",    f"{metrics.get('roc_auc', 0):.4f}",
                          help="Higher = better. 0.5 = random.")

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
    #  FEATURE IMPORTANCE
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
                unsafe_allow_html=True)
    section_label("Feature Importance")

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
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Full feature importance table"):
                st.dataframe(fi_df, use_container_width=True, hide_index=True)
        else:
            st.info("Feature importance not available for this model type.")
    except Exception as e:
        st.warning(f"Could not compute feature importance: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  CALIBRATION CHART
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
                unsafe_allow_html=True)
    section_label("Calibration Analysis")
    st.markdown(
        '<div style="font-size:0.82rem; color:#8888aa; margin-bottom:0.75rem;">'
        "A well-calibrated model follows the diagonal — when it predicts 70%, "
        "the outcome happens ~70% of the time."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        from src.evaluate import calibration_analysis
        ok_cal, _, cal_df = _capture(calibration_analysis)

        if ok_cal and cal_df is not None and not cal_df.empty:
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
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Calibration table"):
                st.dataframe(cal_df, use_container_width=True, hide_index=True)
        else:
            st.info("Not enough holdout data for calibration analysis.")
    except Exception as e:
        st.warning(f"Could not compute calibration: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    #  ALL MODELS CV TABLE
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>",
                unsafe_allow_html=True)
    section_label("All Models — Cross-Validation Results")

    try:
        bundle = _load_bundle()
        cv_results = bundle.get("results", {})
        if cv_results:
            rows = []
            for name, res in cv_results.items():
                cv  = res.get("cv", {})
                hld = res.get("holdout", {})
                is_best = name == bundle.get("model_name", "")
                rows.append({
                    "Model":         ("★ " if is_best else "  ") + name.replace("_", " ").title(),
                    "CV Log-Loss":   f"{cv.get('log_loss',  0):.4f}",
                    "CV Accuracy":   f"{cv.get('accuracy',  0):.1%}",
                    "CV Brier":      f"{cv.get('brier',     0):.4f}",
                    "Hold Log-Loss": f"{hld.get('log_loss', 0):.4f}",
                    "Hold Accuracy": f"{hld.get('accuracy', 0):.1%}",
                    "Hold Brier":    f"{hld.get('brier',    0):.4f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No cross-validation results stored. Retrain the model to see them.")
    except Exception as e:
        st.warning(f"Could not load CV results: {e}")
