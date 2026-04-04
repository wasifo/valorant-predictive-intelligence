"""
Predictions Page — upcoming match win probabilities.

Behaviour
---------
• On load: checks whether saved predictions are stale (> STALE_HOURS old).
  If stale and a model exists, auto-regenerates in background.
• "Generate Predictions" button: forces a fresh scrape + predict cycle.
• "Refresh from file" button: reloads the saved CSV without re-scraping.
"""
from __future__ import annotations

import sys
import threading
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from app.prediction_utils import (
    apply_prediction_filters,
    event_options as prediction_event_options,
    format_local_match_time,
    format_match_eta,
    load_predictions,
    local_today,
    local_timezone_label,
    predictions_age_hours,
)
from app.styles import inject_css, page_header, section_label, status_badge

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictions · VAL INTEL",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

STALE_HOURS = 4   # predictions older than this are considered stale


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _load_predictions() -> pd.DataFrame:
    return load_predictions(parse_features=True)


def _model_ready() -> bool:
    return (Path(config.MODELS_DIR) / "best_model.pkl").exists()


def _confidence_label(prob: float) -> tuple[str, str]:
    p = max(prob, 1 - prob)
    if p >= 0.80:
        return "HIGH",   "ok"
    if p >= 0.65:
        return "MEDIUM", "info"
    return "LOW", "warn"


# ─────────────────────────────────────────────────────────────────────────────
#  AUTO-REFRESH: regenerate if stale (background thread)
# ─────────────────────────────────────────────────────────────────────────────

age_hours = predictions_age_hours()
is_stale  = (age_hours is None) or (age_hours > STALE_HOURS)

if "pred_bg_started" not in st.session_state and is_stale and _model_ready():
    st.session_state["pred_bg_started"] = True

    def _bg_predict():
        from src.auto_pipeline import generate_predictions
        generate_predictions()
        st.session_state["pred_bg_done"] = True

    threading.Thread(target=_bg_predict, daemon=True).start()


predictions_df = _load_predictions()
event_options = prediction_event_options(predictions_df)
today_local = local_today()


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

    st.markdown("**Filters**")
    min_conf = st.slider(
        "Min. confidence (%)", min_value=50, max_value=95, value=50, step=5,
        key="pred_min_conf",
    )
    event_filter = st.selectbox("Event", event_options, index=0, key="pred_event_filter")
    date_filter_mode = st.radio("Date filter", ["Preset", "Exact Date", "Date Range"], key="pred_date_mode")

    if date_filter_mode == "Preset":
        date_preset = st.selectbox(
            "Preset",
            ["All Dates", "Today", "Next 7 Days", "This Month"],
            index=0,
            key="pred_date_preset",
        )
        exact_date = today_local
        date_range = (today_local, today_local + timedelta(days=6))
    elif date_filter_mode == "Exact Date":
        exact_date = st.date_input("Match date", value=today_local, key="pred_exact_date")
        date_preset = "All Dates"
        date_range = (today_local, today_local + timedelta(days=6))
    else:
        date_range = st.date_input(
            "Match date range",
            value=(today_local, today_local + timedelta(days=6)),
            key="pred_date_range",
        )
        date_preset = "All Dates"
        exact_date = today_local

    show_features = st.checkbox("Show supporting stats", value=True, key="pred_show_features")

    st.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)

    # Predictions freshness indicator
    if age_hours is None:
        freshness_html = status_badge("NO DATA", "warn")
    elif age_hours < 1:
        freshness_html = status_badge("FRESH", "ok")
    elif age_hours < STALE_HOURS:
        freshness_html = status_badge(f"{age_hours:.0f}h OLD", "info")
    else:
        freshness_html = status_badge("STALE", "warn")

    st.markdown(
        f'<div style="font-size:0.82rem; padding:0.3rem 0;">Predictions &nbsp;{freshness_html}</div>',
        unsafe_allow_html=True,
    )

    if age_hours is not None:
        st.caption(f"Last generated: {age_hours:.1f}h ago")
    st.caption(f"Times shown in {local_timezone_label()}")


# ─────────────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────

page_header("Predictions", "Win probability estimates for upcoming VCT matches")

# ── Stale / no-model banners ──────────────────────────────────────────────────
if not _model_ready():
    st.warning(
        "No trained model found. Go to **Model Performance** to train one first.",
        icon="🤖",
    )
elif is_stale and st.session_state.get("pred_bg_started") and not st.session_state.get("pred_bg_done"):
    st.info(
        f"Predictions are {'missing' if age_hours is None else f'{age_hours:.0f}h old'} "
        f"— auto-regenerating in background. "
        "Refresh the page in ~30 seconds to see updated results.",
        icon="🔄",
    )

# ── Action buttons ────────────────────────────────────────────────────────────
c1, c2, _ = st.columns([1.6, 1.4, 5])
with c1:
    btn_generate = st.button("🎯 Generate Predictions", use_container_width=True)
with c2:
    btn_reload   = st.button("🔄 Reload from File",    use_container_width=True)

st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  GENERATE
# ─────────────────────────────────────────────────────────────────────────────

if btn_generate:
    if not _model_ready():
        st.error("Train a model first (Model Performance page).")
    else:
        with st.status("Scraping upcoming matches and generating predictions…",
                       expanded=True) as s:
            from src.auto_pipeline import generate_predictions
            df = generate_predictions()
            if df.empty:
                s.update(label="No upcoming matches found on VLR.gg right now.",
                         state="error")
            else:
                s.update(label=f"✓ Generated {len(df)} predictions", state="complete")
        st.rerun()

if btn_reload:
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

if predictions_df.empty:
    st.markdown(
        """
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-radius:4px; padding:3rem; text-align:center; color:#8888aa; margin-top:1rem;">
            <div style="font-size:3rem; margin-bottom:0.75rem;">🎯</div>
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.2rem; letter-spacing:0.08em;
                        margin-bottom:0.5rem;">No predictions loaded</div>
            <div style="font-size:0.88rem;">
                Click <b style="color:#ff4655;">Generate Predictions</b> to scrape upcoming
                matches and run the model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    filtered, active_date_label, filter_bits = apply_prediction_filters(
        predictions_df,
        min_conf=min_conf,
        event_filter=event_filter,
        date_filter_mode=date_filter_mode,
        date_preset=date_preset,
        exact_date=exact_date,
        date_range=date_range,
    )

    if filtered.empty:
        st.info(f"No predictions match the current filters ({' · '.join(filter_bits)}).")
    else:
        section_label(
            f"{len(filtered)} matches · {' · '.join(filter_bits)}"
            + (f" · generated {age_hours:.0f}h ago" if age_hours else "")
        )
        st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

        for _, row in filtered.iterrows():
            team_a = str(row.get("team_a", "Team A"))
            team_b = str(row.get("team_b", "Team B"))
            prob_a = float(row.get("team_a_win_prob", 0.5))
            prob_b = 1.0 - prob_a
            model = str(row.get("model_used", "elo"))
            elo_a = row.get("elo_a", None)
            elo_b = row.get("elo_b", None)
            event_name = str(row.get("_event_name", "")).strip()
            stage_name = str(row.get("event_series") or row.get("stage") or "").strip()
            match_dt = row.get("_match_dt_local", pd.NaT)
            local_time_text = format_local_match_time(match_dt)
            eta_text = format_match_eta(match_dt, row.get("status", ""))

            conf_label, conf_status = _confidence_label(prob_a)
            conf_badge = status_badge(conf_label, conf_status)
            winner_prob = max(prob_a, prob_b)
            pct_a = f"{prob_a*100:.1f}%"
            pct_b = f"{prob_b*100:.1f}%"
            a_bold = "font-weight:700; color:#ff4655;" if prob_a >= prob_b else "color:#8888aa;"
            b_bold = "font-weight:700; color:#00d4ff;" if prob_b > prob_a else "color:#8888aa;"

            elo_html = ""
            if elo_a and elo_b:
                try:
                    elo_html = (
                        f'<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.76rem;'
                        f' color:#8888aa; margin-top:0.3rem;">'
                        f'Elo: <span style="color:#ff4655;">{float(elo_a):.0f}</span>'
                        f' vs <span style="color:#00d4ff;">{float(elo_b):.0f}</span>'
                        f' · Model: <span style="color:#7e5bef;">{model}</span>'
                        f'</div>'
                    )
                except Exception:
                    pass

            meta_parts = []
            if stage_name and stage_name != event_name:
                meta_parts.append(stage_name)
            if local_time_text:
                meta_parts.append(local_time_text)
            if eta_text:
                meta_parts.append(eta_text)
            meta_html = ""
            if event_name or meta_parts:
                meta_html = (
                    '<div style="margin-top:0.45rem;">'
                    + (
                        f'<div style="font-size:0.84rem; color:#e8e8f5;">{event_name}</div>'
                        if event_name else ""
                    )
                    + (
                        '<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.74rem; '
                        'color:#8888aa; margin-top:0.2rem;">'
                        + " &nbsp;·&nbsp; ".join(meta_parts)
                        + "</div>"
                        if meta_parts else ""
                    )
                    + "</div>"
                )

            kf = row.get("key_features", {})
            feats_html = ""
            if show_features and isinstance(kf, dict) and kf:
                parts = []
                if "win_rate_last_5_a" in kf and "win_rate_last_5_b" in kf:
                    wr_a = kf.get("win_rate_last_5_a")
                    wr_b = kf.get("win_rate_last_5_b")
                    if pd.notna(wr_a) and pd.notna(wr_b):
                        parts.append(
                            f"WR-5: <b style='color:#ff4655;'>{wr_a*100:.0f}%</b>"
                            f" vs <b style='color:#00d4ff;'>{wr_b*100:.0f}%</b>"
                        )
                if "avg_acs_a" in kf and "avg_acs_b" in kf:
                    acs_a = kf.get("avg_acs_a")
                    acs_b = kf.get("avg_acs_b")
                    if pd.notna(acs_a) and pd.notna(acs_b):
                        parts.append(
                            f"ACS: <b style='color:#ff4655;'>{acs_a:.0f}</b>"
                            f" vs <b style='color:#00d4ff;'>{acs_b:.0f}</b>"
                        )
                if parts:
                    feats_html = (
                        '<div style="font-size:0.76rem; color:#8888aa; margin-top:0.3rem;">'
                        + " &nbsp;·&nbsp; ".join(parts)
                        + "</div>"
                    )

            st.markdown(
                f"""
                <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);
                            border-radius:4px; padding:1rem 1.2rem; margin-bottom:0.65rem;">
                    <div style="display:flex; justify-content:space-between;
                                align-items:center; margin-bottom:0.55rem;">
                        <div style="display:flex; gap:10px; align-items:center;">
                            <span style="font-family:'Rajdhani',sans-serif; font-size:1.05rem;
                                         letter-spacing:0.04em; {a_bold}">{team_a}</span>
                            <span style="color:#444466; font-size:0.8rem;">vs</span>
                            <span style="font-family:'Rajdhani',sans-serif; font-size:1.05rem;
                                         letter-spacing:0.04em; {b_bold}">{team_b}</span>
                        </div>
                        <div style="display:flex; align-items:center; gap:8px;">
                            {conf_badge}
                            <span style="font-family:'Share Tech Mono',monospace; font-size:0.78rem;
                                         color:#8888aa;">{winner_prob*100:.1f}%</span>
                        </div>
                    </div>
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span style="font-family:'Share Tech Mono',monospace; font-size:0.88rem;
                                     color:#ff4655; min-width:44px;">{pct_a}</span>
                        <div style="flex:1; height:10px; background:#2a2a50;
                                    border-radius:5px; overflow:hidden;">
                            <div style="width:{pct_a}; height:100%;
                                        background:linear-gradient(90deg,#ff4655,#ff8c94);
                                        border-radius:5px;"></div>
                        </div>
                        <span style="font-family:'Share Tech Mono',monospace; font-size:0.88rem;
                                     color:#00d4ff; min-width:44px; text-align:right;">{pct_b}</span>
                    </div>
                    {meta_html}
                    {elo_html}
                    {feats_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        section_label("Confidence Distribution")

        max_probs = [
            max(float(r.get("team_a_win_prob", 0.5)), 1 - float(r.get("team_a_win_prob", 0.5)))
            for _, r in filtered.iterrows()
        ]
        fig = go.Figure(go.Histogram(
            x=max_probs, nbinsx=10,
            marker_color="#ff4655", marker_line_color="#0d0d1a", marker_line_width=1,
            opacity=0.85,
        ))
        fig.update_layout(
            xaxis_title="Predicted win probability (stronger side)",
            yaxis_title="Count",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#1a1a35",
            font=dict(color="#8888aa", family="Rajdhani"),
            xaxis=dict(tickformat=".0%", gridcolor="#2a2a50", color="#8888aa"),
            yaxis=dict(gridcolor="#2a2a50", color="#8888aa"),
            margin=dict(l=0, r=0, t=20, b=0), height=200,
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw predictions table"):
            disp = filtered.copy()
            for col in ["team_a_win_prob", "team_b_win_prob"]:
                if col in disp.columns:
                    disp[col] = disp[col].map("{:.1%}".format)
            drop_cols = [col for col in disp.columns if col.startswith("_")]
            if "key_features" in disp.columns:
                drop_cols.append("key_features")
            if drop_cols:
                disp = disp.drop(columns=drop_cols, errors="ignore")
            st.dataframe(disp, use_container_width=True, hide_index=True)
