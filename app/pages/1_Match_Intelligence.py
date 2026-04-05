"""
Match Intelligence — upgraded predictions page with rich match cards,
detailed expanders, enhanced filters, and trust signals.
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
from app.sidebar_nav import render_sidebar_navigation
from app.prediction_utils import (
    apply_prediction_filters,
    confidence_reasons,
    event_options as prediction_event_options,
    format_local_match_time,
    format_match_eta,
    load_predictions,
    local_today,
    local_timezone_label,
    match_status_label,
    predictions_age_hours,
    region_options,
    tier_options,
    top_confident_picks,
    upset_candidates,
)
from app.styles import (
    inject_css,
    match_status_pill,
    page_header,
    reason_tag,
    section_label,
    status_badge,
    tier_badge,
)

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Match Intelligence · VAL INTEL",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

STALE_HOURS = 4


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


def _team_id_from_row(row: pd.Series, id_col: str, name_col: str) -> str:
    value = str(row.get(id_col, "") or "").strip()
    if value and value.lower() != "nan":
        return value
    from src.ingest import team_id_from_name
    return team_id_from_name(str(row.get(name_col, "") or ""))


def _cutoff_from_row(row: pd.Series) -> str:
    for key in ("match_datetime", "parsed_datetime"):
        value = str(row.get(key, "") or "").strip()
        if value and value.lower() != "nan":
            return value

    match_dt = row.get("_match_dt_local")
    if isinstance(match_dt, pd.Timestamp) and not pd.isna(match_dt):
        return match_dt.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S") if match_dt.tzinfo else match_dt.strftime("%Y-%m-%d %H:%M:%S")
    return ""


# ─────────────────────────────────────────────────────────────────────────────
#  AUTO-REFRESH stale predictions
# ─────────────────────────────────────────────────────────────────────────────

age_hours = predictions_age_hours()
is_stale  = (age_hours is None) or (age_hours > STALE_HOURS)

if "mi_bg_started" not in st.session_state and is_stale and _model_ready():
    st.session_state["mi_bg_started"] = True

    def _bg_predict():
        from src.auto_pipeline import generate_predictions
        generate_predictions()
        st.session_state["mi_bg_done"] = True

    threading.Thread(target=_bg_predict, daemon=True).start()


predictions_df = _load_predictions()
event_opts     = prediction_event_options(predictions_df)
region_opts    = region_options(predictions_df)
tier_opts      = tier_options(predictions_df)
today_local    = local_today()


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR  — navigation only
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    render_sidebar_navigation("match_intelligence")


# ─────────────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────

page_header("Match Intelligence", "Win probability estimates for upcoming VCT matches")

# ── warnings ──────────────────────────────────────────────────────────────────
if not _model_ready():
    st.warning("No trained model found. Go to **Model Lab** to train one first.", icon="🤖")
elif is_stale and st.session_state.get("mi_bg_started") and not st.session_state.get("mi_bg_done"):
    st.info(
        f"Predictions are {'missing' if age_hours is None else f'{age_hours:.0f}h old'} "
        "— auto-regenerating in background. Refresh in ~30s.",
        icon="🔄",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  TOP FILTER BAR
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="filter-bar-label">Filters</div>', unsafe_allow_html=True)

# ── Row 1: core match filters ─────────────────────────────────────────────────
fc1, fc2, fc3, fc4, fc5 = st.columns([1.6, 2.2, 1.8, 1.8, 1.0])

with fc1:
    min_conf = st.slider(
        "Min. confidence (%)", min_value=50, max_value=95, value=50, step=5,
        key="mi_min_conf", label_visibility="collapsed",
    )

with fc2:
    event_filter = st.selectbox(
        "Event", event_opts, index=0, key="mi_event_filter",
        label_visibility="collapsed",
    )

with fc3:
    region_filter = (
        st.selectbox("Region", region_opts, index=0, key="mi_region_filter", label_visibility="collapsed")
        if len(region_opts) > 1 else "All Regions"
    )

with fc4:
    tier_filter = (
        st.selectbox("Tier", tier_opts, index=0, key="mi_tier_filter", label_visibility="collapsed")
        if len(tier_opts) > 1 else "All Tiers"
    )

with fc5:
    if st.button("↺ Reset", key="mi_reset", use_container_width=True):
        for k in list(st.session_state.keys()):
            if k.startswith("mi_") and k != "mi_reset":
                del st.session_state[k]
        st.rerun()

# ── Row 2: date + display options ────────────────────────────────────────────
with st.expander("Date Filter  ·  Display Options", expanded=False):
    d1, d2, d3 = st.columns([1.8, 1.4, 1.4])

    with d1:
        date_filter_mode = st.radio(
            "Date filter", ["Preset", "Exact Date", "Date Range"],
            horizontal=True, key="mi_date_mode",
        )

    with d2:
        if date_filter_mode == "Preset":
            date_preset = st.selectbox(
                "Preset", ["All Dates", "Today", "Next 7 Days", "This Month"],
                index=0, key="mi_date_preset",
            )
            exact_date = today_local
            date_range = (today_local, today_local + timedelta(days=6))
        elif date_filter_mode == "Exact Date":
            exact_date  = st.date_input("Match date", value=today_local, key="mi_exact_date")
            date_preset = "All Dates"
            date_range  = (today_local, today_local + timedelta(days=6))
        else:
            date_range  = st.date_input(
                "Date range",
                value=(today_local, today_local + timedelta(days=6)),
                key="mi_date_range",
            )
            date_preset = "All Dates"
            exact_date  = today_local

    with d3:
        show_features = st.checkbox("Show supporting stats", value=True, key="mi_show_features")
        show_reasons  = st.checkbox("Show insight tags",     value=True, key="mi_show_reasons")

# ── Freshness + action strip ──────────────────────────────────────────────────
if age_hours is None:
    freshness_html = status_badge("NO DATA", "warn")
elif age_hours < 1:
    freshness_html = status_badge("FRESH", "ok")
elif age_hours < STALE_HOURS:
    freshness_html = status_badge(f"{age_hours:.0f}h OLD", "info")
else:
    freshness_html = status_badge("STALE", "warn")

ab1, ab2, ab3 = st.columns([1.6, 1.4, 5])
with ab1:
    btn_generate = st.button("🎯 Generate Predictions", use_container_width=True)
with ab2:
    btn_reload   = st.button("🔄 Reload from File",     use_container_width=True)

st.markdown(
    f'<div class="filter-active-strip">'
    f'{freshness_html}'
    f'&nbsp;·&nbsp;<span style="font-size:0.72rem; color:#555577;">'
    f'Min confidence {min_conf}%'
    + (f' · {event_filter}' if event_filter != "All" else "")
    + (f' · {region_filter}' if region_filter != "All Regions" else "")
    + (f' · {tier_filter}'   if tier_filter   != "All Tiers"   else "")
    + f' · {local_timezone_label()}'
    + '</span></div>',
    unsafe_allow_html=True,
)
st.markdown("<hr class='filter-bar-sep'>", unsafe_allow_html=True)

st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  GENERATE
# ─────────────────────────────────────────────────────────────────────────────

if btn_generate:
    if not _model_ready():
        st.error("Train a model first (Model Lab page).")
    else:
        with st.status("Scraping upcoming matches and generating predictions…",
                       expanded=True) as s:
            from src.auto_pipeline import generate_predictions
            df = generate_predictions()
            if df.empty:
                s.update(label="No upcoming matches found on VLR.gg right now.", state="error")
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
                    border-radius:4px; padding:3rem; text-align:center;
                    color:#8888aa; margin-top:1rem;">
            <div style="font-size:3rem; margin-bottom:0.75rem;">🎯</div>
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.2rem;
                        letter-spacing:0.08em; margin-bottom:0.5rem;">No predictions loaded</div>
            <div style="font-size:0.88rem;">
                Click <b style="color:#ff4655;">Generate Predictions</b> to scrape
                upcoming matches and run the model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # ── apply core filters ────────────────────────────────────────────────────
    filtered, active_date_label, filter_bits = apply_prediction_filters(
        predictions_df,
        min_conf=min_conf,
        event_filter=event_filter,
        date_filter_mode=date_filter_mode,
        date_preset=date_preset,
        exact_date=exact_date,
        date_range=date_range,
    )

    # ── apply region + tier filters (additional) ──────────────────────────────
    if region_filter != "All Regions" and "region" in filtered.columns:
        filtered = filtered[filtered["region"].astype(str).str.strip() == region_filter].copy()
        filter_bits.append(region_filter)

    if tier_filter != "All Tiers" and "event_tier" in filtered.columns:
        filtered = filtered[filtered["event_tier"].astype(str).str.strip() == tier_filter].copy()
        filter_bits.append(tier_filter)

    # ── top picks summary ─────────────────────────────────────────────────────
    top_picks = top_confident_picks(filtered, n=3)
    upsets    = upset_candidates(filtered)

    if not top_picks.empty or not upsets.empty:
        section_label("Top Picks & Alerts")
        tp_cols = st.columns(min(len(top_picks) + (1 if not upsets.empty else 0), 4))
        col_idx = 0

        for _, tp_row in top_picks.iterrows():
            if col_idx >= len(tp_cols):
                break
            pa = float(tp_row.get("team_a_win_prob", 0.5))
            if pa >= 0.5:
                pick_name = str(tp_row.get("team_a", "?"))
                pick_pct  = f"{pa*100:.1f}%"
            else:
                pick_name = str(tp_row.get("team_b", "?"))
                pick_pct  = f"{(1-pa)*100:.1f}%"
            pick_event = str(tp_row.get("_event_name", "")).strip()[:22]
            with tp_cols[col_idx]:
                st.markdown(
                    f'<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06); '
                    f'border-top:2px solid #ff4655; border-radius:4px; padding:0.7rem 0.9rem; '
                    f'text-align:center;">'
                    f'<div style="font-size:0.65rem; letter-spacing:0.12em; color:#8888aa; '
                    f'text-transform:uppercase; margin-bottom:0.2rem;">Top Pick</div>'
                    f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:1rem; '
                    f'font-weight:700; color:#ff4655; white-space:nowrap; overflow:hidden; '
                    f'text-overflow:ellipsis;">{pick_name}</div>'
                    f'<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.85rem; '
                    f'color:#e8e8f5;">{pick_pct}</div>'
                    + (f'<div style="font-size:0.68rem; color:#666688; margin-top:0.15rem;">'
                       f'{pick_event}</div>' if pick_event else "")
                    + '</div>',
                    unsafe_allow_html=True,
                )
            col_idx += 1

        if not upsets.empty and col_idx < len(tp_cols):
            with tp_cols[col_idx]:
                up_row = upsets.iloc[0]
                pa = float(up_row.get("team_a_win_prob", 0.5))
                if pa >= 0.5:
                    up_name = str(up_row.get("team_a", "?"))
                else:
                    up_name = str(up_row.get("team_b", "?"))
                st.markdown(
                    f'<div style="background:#1a1a35; border:1px solid rgba(255,70,85,0.2); '
                    f'border-top:2px solid #ffb347; border-radius:4px; padding:0.7rem 0.9rem; '
                    f'text-align:center;">'
                    f'<div style="font-size:0.65rem; letter-spacing:0.12em; color:#ffb347; '
                    f'text-transform:uppercase; margin-bottom:0.2rem;">⚡ Upset Alert</div>'
                    f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:1rem; '
                    f'font-weight:700; color:#ffb347; white-space:nowrap; overflow:hidden; '
                    f'text-overflow:ellipsis;">{up_name}</div>'
                    f'<div style="font-size:0.68rem; color:#666688; margin-top:0.15rem;">'
                    f'{len(upsets)} upset pick{"s" if len(upsets) != 1 else ""}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)

    # ── match count label ─────────────────────────────────────────────────────
    if filtered.empty:
        st.info(f"No predictions match the current filters ({' · '.join(filter_bits)}).")
    else:
        section_label(
            f"{len(filtered)} matches · {' · '.join(filter_bits)}"
            + (f" · generated {age_hours:.0f}h ago" if age_hours else "")
        )
        st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

        # ── match cards ───────────────────────────────────────────────────────
        for idx, (_, row) in enumerate(filtered.iterrows()):
            team_a     = str(row.get("team_a", "Team A"))
            team_b     = str(row.get("team_b", "Team B"))
            prob_a     = float(row.get("team_a_win_prob", 0.5))
            prob_b     = 1.0 - prob_a
            model_used = str(row.get("model_used", "elo"))
            elo_a      = row.get("elo_a")
            elo_b      = row.get("elo_b")
            elo_diff   = row.get("elo_diff")
            event_name = str(row.get("_event_name", "")).strip()
            stage_name = str(row.get("event_series") or row.get("stage") or "").strip()
            event_tier = str(row.get("event_tier", "") or "").strip()
            match_region = str(row.get("region") or row.get("event_region") or "").strip()
            bo_type    = row.get("bo_type")
            match_url  = str(row.get("match_url", "") or "").strip()
            match_dt   = row.get("_match_dt_local", pd.NaT)
            agreement_summary = str(row.get("model_agreement_summary", "") or "").strip()
            agreement_score = row.get("model_agreement_score")

            local_time_text = format_local_match_time(match_dt)
            eta_text        = format_match_eta(match_dt, row.get("status", ""))
            status_lbl      = match_status_label(row)
            conf_label, conf_status = _confidence_label(prob_a)
            winner_prob     = max(prob_a, prob_b)
            pct_a           = f"{prob_a*100:.1f}%"
            pct_b           = f"{prob_b*100:.1f}%"
            a_bold = "font-weight:700; color:#ff4655;" if prob_a >= prob_b else "color:#8888aa;"
            b_bold = "font-weight:700; color:#00d4ff;" if prob_b > prob_a  else "color:#8888aa;"

            # build badge row
            status_html = match_status_pill(status_lbl)
            tier_html   = tier_badge(event_tier) if event_tier and event_tier.lower() != "nan" else ""
            conf_badge  = status_badge(conf_label, conf_status)

            # bo_type label
            bo_html = ""
            if bo_type and str(bo_type).strip() not in ("", "nan", "0"):
                try:
                    bo_n = int(float(bo_type))
                    if bo_n > 0:
                        bo_html = (
                            f'<span style="background:rgba(255,255,255,0.04); '
                            f'color:#8888aa; border:1px solid rgba(255,255,255,0.1); '
                            f'border-radius:2px; font-family:\'Share Tech Mono\',monospace; '
                            f'font-size:0.63rem; padding:1px 6px;">BO{bo_n}</span>'
                        )
                except (ValueError, TypeError):
                    pass

            # reason tags
            reasons = confidence_reasons(row) if show_reasons else []
            reasons_html = ""
            if reasons:
                tags = " ".join(reason_tag(r) for r in reasons)
                reasons_html = f'<div style="margin-top:0.35rem; display:flex; gap:4px; flex-wrap:wrap;">{tags}</div>'

            # elo row
            elo_html = ""
            if elo_a and elo_b:
                try:
                    elo_html = (
                        f'<div style="font-family:\'Share Tech Mono\',monospace; '
                        f'font-size:0.74rem; color:#8888aa; margin-top:0.28rem;">'
                        f'Elo <span style="color:#ff4655;">{float(elo_a):.0f}</span>'
                        f' vs <span style="color:#00d4ff;">{float(elo_b):.0f}</span>'
                        f'&nbsp;·&nbsp;Model <span style="color:#7e5bef;">'
                        f'{model_used.replace("_"," ").title()}</span>'
                        + (f'&nbsp;·&nbsp;<span style="color:#ffd700;">{float(elo_diff):+.0f} Elo diff</span>'
                           if elo_diff is not None else "")
                        + '</div>'
                    )
                except (TypeError, ValueError):
                    pass

            # supporting stats
            kf = row.get("key_features", {})
            feats_html = ""
            if show_features and isinstance(kf, dict) and kf:
                parts = []
                try:
                    wr_a = kf.get("win_rate_last_5_a")
                    wr_b = kf.get("win_rate_last_5_b")
                    if wr_a is not None and wr_b is not None and not pd.isna(wr_a) and not pd.isna(wr_b):
                        parts.append(
                            f"WR-5 <b style='color:#ff4655;'>{wr_a*100:.0f}%</b>"
                            f" vs <b style='color:#00d4ff;'>{wr_b*100:.0f}%</b>"
                        )
                    acs_a = kf.get("avg_acs_a")
                    acs_b = kf.get("avg_acs_b")
                    if acs_a is not None and acs_b is not None and not pd.isna(acs_a) and not pd.isna(acs_b):
                        parts.append(
                            f"ACS <b style='color:#ff4655;'>{acs_a:.0f}</b>"
                            f" vs <b style='color:#00d4ff;'>{acs_b:.0f}</b>"
                        )
                except (TypeError, ValueError):
                    pass
                if parts:
                    feats_html = (
                        '<div style="font-size:0.74rem; color:#8888aa; margin-top:0.28rem;">'
                        + " &nbsp;·&nbsp; ".join(parts) + "</div>"
                    )

            # meta line (time + eta)
            meta_parts = []
            if stage_name and stage_name != event_name:
                meta_parts.append(stage_name)
            if local_time_text:
                meta_parts.append(local_time_text)
            if eta_text:
                meta_parts.append(eta_text)
            meta_html = ""
            if meta_parts:
                meta_html = (
                    '<div style="font-family:\'Share Tech Mono\',monospace; '
                    'font-size:0.72rem; color:#8888aa; margin-top:0.2rem;">'
                    + " &nbsp;·&nbsp; ".join(meta_parts) + "</div>"
                )

            # event header row
            event_html = ""
            if event_name:
                event_html = (
                    f'<span style="font-size:0.78rem; color:#aaaacc; '
                    f'white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">'
                    f'{event_name}</span>'
                )

            badge_row = (
                f'<div style="display:flex; gap:5px; align-items:center; '
                f'flex-wrap:wrap; margin-bottom:0.42rem;">'
                + status_html
                + (f"&nbsp;{tier_html}" if tier_html else "")
                + (f"&nbsp;{bo_html}"   if bo_html   else "")
                + (f"&nbsp;{event_html}" if event_html else "")
                + f'<span style="margin-left:auto;">{conf_badge}'
                  f'&nbsp;<span style="font-family:\'Share Tech Mono\',monospace; '
                  f'font-size:0.76rem; color:#8888aa;">{winner_prob*100:.1f}%</span></span>'
                + '</div>'
            )

            # Build card as string concatenation — no blank lines from empty variables
            # which would terminate CommonMark's HTML block and cause raw HTML to leak.
            _card_fixed = (
                '<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.05);'
                'border-radius:4px; padding:1rem 1.2rem; margin-bottom:0.3rem;">'
                + badge_row
                + f'<div style="display:flex; justify-content:space-between;'
                  f'align-items:center; margin-bottom:0.5rem;">'
                  f'<span style="font-family:\'Rajdhani\',sans-serif; font-size:1.1rem;'
                  f'letter-spacing:0.04em; {a_bold}">{team_a}</span>'
                  f'<span style="color:#444466; font-size:0.8rem;">vs</span>'
                  f'<span style="font-family:\'Rajdhani\',sans-serif; font-size:1.1rem;'
                  f'letter-spacing:0.04em; {b_bold}">{team_b}</span>'
                  f'</div>'
                + f'<div style="display:flex; align-items:center; gap:8px;">'
                  f'<span style="font-family:\'Share Tech Mono\',monospace; font-size:0.88rem;'
                  f'color:#ff4655; min-width:44px;">{pct_a}</span>'
                  f'<div style="flex:1; height:10px; background:#2a2a50;'
                  f'border-radius:5px; overflow:hidden;">'
                  f'<div style="width:{pct_a}; height:100%;'
                  f'background:linear-gradient(90deg,#ff4655,#ff8c94);'
                  f'border-radius:5px;"></div></div>'
                  f'<span style="font-family:\'Share Tech Mono\',monospace; font-size:0.88rem;'
                  f'color:#00d4ff; min-width:44px; text-align:right;">{pct_b}</span>'
                  f'</div>'
                + meta_html      # empty str → no blank line
                + elo_html
                + feats_html
                + reasons_html
                + '</div>'
            )
            st.markdown(_card_fixed, unsafe_allow_html=True)

            # ── expandable detail panel ───────────────────────────────────────
            with st.expander(f"Details · {team_a} vs {team_b}"):
                d1, d2 = st.columns(2)

                with d1:
                    st.markdown(
                        f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.72rem; '
                        f'letter-spacing:0.12em; color:#8888aa; text-transform:uppercase; '
                        f'margin-bottom:0.5rem;">Prediction Breakdown</div>',
                        unsafe_allow_html=True,
                    )
                    pred_winner = team_a if prob_a >= 0.5 else team_b
                    pred_pct    = f"{max(prob_a,prob_b)*100:.1f}%"
                    st.markdown(
                        f'<div style="background:#14142b; border-radius:4px; '
                        f'padding:0.7rem 0.9rem; font-size:0.82rem; line-height:2.0;">'
                        f'<b style="color:#e8e8f5;">Predicted winner:</b> '
                        f'<span style="color:#ff4655; font-weight:700;">{pred_winner}</span><br>'
                        f'<b style="color:#e8e8f5;">Win probability:</b> '
                        f'<span style="font-family:\'Share Tech Mono\',monospace; '
                        f'color:#ff4655;">{pred_pct}</span><br>'
                        f'<b style="color:#e8e8f5;">Confidence:</b> {conf_label}<br>'
                        f'<b style="color:#e8e8f5;">Model:</b> '
                        f'<span style="color:#7e5bef;">{model_used.replace("_"," ").title()}</span>'
                        + (f'<br><b style="color:#e8e8f5;">Model agreement:</b> '
                           f'<span style="font-family:\'Share Tech Mono\',monospace; color:#00d4ff;">'
                           f'{agreement_summary}</span>'
                           if agreement_summary else "")
                        + (f'<br><b style="color:#e8e8f5;">Elo diff:</b> '
                           f'<span style="font-family:\'Share Tech Mono\',monospace;">'
                           f'{float(elo_diff):+.0f}</span>'
                           if elo_diff is not None else "")
                        + (f'<br><b style="color:#e8e8f5;">Region / Tier:</b> '
                           f'{match_region or "Unknown"}'
                           + (f' · {event_tier}' if event_tier else "")
                           if match_region or event_tier else "")
                        + '</div>',
                        unsafe_allow_html=True,
                    )

                with d2:
                    st.markdown(
                        f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.72rem; '
                        f'letter-spacing:0.12em; color:#8888aa; text-transform:uppercase; '
                        f'margin-bottom:0.5rem;">Team Stats</div>',
                        unsafe_allow_html=True,
                    )

                    stat_rows = []
                    if elo_a and elo_b:
                        try:
                            stat_rows.append(
                                f'<b>Elo:</b> '
                                f'<span style="color:#ff4655;">{float(elo_a):.0f}</span>'
                                f' vs '
                                f'<span style="color:#00d4ff;">{float(elo_b):.0f}</span>'
                            )
                        except (TypeError, ValueError):
                            pass

                    if isinstance(kf, dict):
                        try:
                            wr5a = kf.get("win_rate_last_5_a")
                            wr5b = kf.get("win_rate_last_5_b")
                            if wr5a is not None and not pd.isna(wr5a):
                                stat_rows.append(
                                    f'<b>Win rate (last 5):</b> '
                                    f'<span style="color:#ff4655;">{wr5a*100:.0f}%</span>'
                                    f' vs '
                                    f'<span style="color:#00d4ff;">{wr5b*100:.0f}%</span>'
                                )
                            wr10a = kf.get("win_rate_last_10_a")
                            wr10b = kf.get("win_rate_last_10_b")
                            if wr10a is not None and not pd.isna(wr10a):
                                stat_rows.append(
                                    f'<b>Win rate (last 10):</b> '
                                    f'<span style="color:#ff4655;">{wr10a*100:.0f}%</span>'
                                    f' vs '
                                    f'<span style="color:#00d4ff;">{wr10b*100:.0f}%</span>'
                                )
                            acs_a2 = kf.get("avg_acs_a")
                            acs_b2 = kf.get("avg_acs_b")
                            if acs_a2 is not None and not pd.isna(acs_a2):
                                stat_rows.append(
                                    f'<b>Avg ACS:</b> '
                                    f'<span style="color:#ff4655;">{acs_a2:.0f}</span>'
                                    f' vs '
                                    f'<span style="color:#00d4ff;">{acs_b2:.0f}</span>'
                                )
                            kd_a = kf.get("avg_kd_ratio_a")
                            kd_b = kf.get("avg_kd_ratio_b")
                            if kd_a is not None and not pd.isna(kd_a):
                                stat_rows.append(
                                    f'<b>Avg K/D:</b> '
                                    f'<span style="color:#ff4655;">{kd_a:.2f}</span>'
                                    f' vs '
                                    f'<span style="color:#00d4ff;">{kd_b:.2f}</span>'
                                )
                            adr_a = kf.get("avg_adr_a")
                            adr_b = kf.get("avg_adr_b")
                            if adr_a is not None and not pd.isna(adr_a):
                                stat_rows.append(
                                    f'<b>Avg ADR:</b> '
                                    f'<span style="color:#ff4655;">{adr_a:.0f}</span>'
                                    f' vs '
                                    f'<span style="color:#00d4ff;">{adr_b:.0f}</span>'
                                )
                        except (TypeError, ValueError):
                            pass

                    if stat_rows:
                        content = "<br>".join(stat_rows)
                        st.markdown(
                            f'<div style="background:#14142b; border-radius:4px; '
                            f'padding:0.7rem 0.9rem; font-size:0.82rem; '
                            f'line-height:2.0;">{content}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("Supporting stats not available for this match.")

                # trust signals
                trust_bits = []
                if agreement_summary:
                    trust_bits.append(f"Agreement: {agreement_summary}")
                if agreement_score is not None and not pd.isna(agreement_score):
                    try:
                        trust_bits.append(f"Consensus score: {float(agreement_score):.0%}")
                    except (TypeError, ValueError):
                        pass
                if match_url and match_url.startswith("http"):
                    trust_bits.append("Source-linked")
                if match_region:
                    trust_bits.append(f"Region: {match_region}")
                if event_tier:
                    trust_bits.append(f"Tier: {event_tier}")

                if trust_bits:
                    st.markdown(
                        '<div style="margin-top:0.6rem; background:#14142b; border-radius:4px; '
                        'padding:0.65rem 0.9rem; font-size:0.8rem; color:#8888aa;">'
                        '<b style="color:#e8e8f5;">Trust signals:</b> '
                        + " &nbsp;·&nbsp; ".join(trust_bits)
                        + '</div>',
                        unsafe_allow_html=True,
                    )

                # head-to-head history
                from src.intelligence import get_head_to_head_summary

                team_a_id = _team_id_from_row(row, "team_a_id", "team_a")
                team_b_id = _team_id_from_row(row, "team_b_id", "team_b")
                h2h = get_head_to_head_summary(team_a_id, team_b_id, before_date=_cutoff_from_row(row))

                st.markdown(
                    '<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.72rem; '
                    'letter-spacing:0.12em; color:#8888aa; text-transform:uppercase; '
                    'margin:0.8rem 0 0.45rem;">Head-to-Head History</div>',
                    unsafe_allow_html=True,
                )

                if h2h.get("total_meetings", 0):
                    hh1, hh2, hh3 = st.columns(3)
                    with hh1:
                        st.metric("Prior meetings", h2h.get("total_meetings", 0))
                    with hh2:
                        st.metric(f"{team_a} wins", h2h.get("team_a_wins", 0))
                    with hh3:
                        st.metric(f"{team_b} wins", h2h.get("team_b_wins", 0))

                    trend_text = ""
                    if h2h.get("recent_span", 0) >= 2:
                        a_recent = h2h.get("recent_team_a_wins", 0)
                        b_recent = h2h.get("recent_team_b_wins", 0)
                        if a_recent > b_recent:
                            trend_text = f"{team_a} won {a_recent} of the last {h2h['recent_span']}"
                        elif b_recent > a_recent:
                            trend_text = f"{team_b} won {b_recent} of the last {h2h['recent_span']}"
                        else:
                            trend_text = f"Split {a_recent}-{b_recent} over the last {h2h['recent_span']}"

                    last_text = h2h.get("last_meeting_date") or "Unknown"
                    st.caption(
                        f"Last meeting: {last_text}"
                        + (f" · Recent trend: {trend_text}" if trend_text else "")
                    )

                    recent_rows = []
                    for meeting in h2h.get("recent_meetings", [])[:5]:
                        if meeting.get("team_a_id") == team_a_id:
                            scoreline = f"{meeting.get('team_a_score', 0)}-{meeting.get('team_b_score', 0)}"
                        else:
                            scoreline = f"{meeting.get('team_b_score', 0)}-{meeting.get('team_a_score', 0)}"
                        winner_name = team_a if meeting.get("winner_id") == team_a_id else team_b
                        recent_rows.append(
                            {
                                "Date": meeting.get("date", ""),
                                "Event": meeting.get("event_name") or meeting.get("stage_name") or "Unknown",
                                "Score": scoreline,
                                "Winner": winner_name,
                            }
                        )
                    if recent_rows:
                        st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)
                else:
                    st.caption("No prior meetings found.")

                # insight tags row
                if reasons:
                    st.markdown(
                        '<div style="margin-top:0.5rem; font-size:0.72rem; '
                        'color:#8888aa;">Insights: '
                        + " ".join(reason_tag(r) for r in reasons)
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                # data quality notice
                has_model = model_used not in ("elo_baseline", "elo", "", "nan")
                if not has_model:
                    st.markdown(
                        '<div style="background:rgba(255,179,71,0.08); '
                        'border:1px solid rgba(255,179,71,0.25); border-radius:3px; '
                        'padding:0.5rem 0.75rem; margin-top:0.5rem; font-size:0.78rem; '
                        'color:#ffb347;">⚠ Prediction based on Elo only — '
                        'ML model not yet applied to this match.</div>',
                        unsafe_allow_html=True,
                    )

                # source link — pure Markdown link, never raw HTML in a string block
                if match_url and match_url.startswith("http"):
                    st.markdown(
                        f'<div style="margin-top:0.6rem; padding-top:0.5rem; '
                        f'border-top:1px solid rgba(255,255,255,0.05); '
                        f'font-family:\'Share Tech Mono\',monospace; font-size:0.68rem; '
                        f'color:#555577;">Source</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"[↗ vlr.gg]({match_url})")

            st.markdown("<div style='margin-bottom:0.3rem;'></div>", unsafe_allow_html=True)

        # ── confidence histogram ──────────────────────────────────────────────
        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        section_label("Confidence Distribution")

        max_probs = [
            max(float(r.get("team_a_win_prob", 0.5)), 1 - float(r.get("team_a_win_prob", 0.5)))
            for _, r in filtered.iterrows()
        ]
        fig = go.Figure(go.Histogram(
            x=max_probs, nbinsx=10,
            marker_color="#ff4655", marker_line_color="#0d0d1a",
            marker_line_width=1, opacity=0.85,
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
        st.plotly_chart(fig, width="stretch")

        # ── raw table ─────────────────────────────────────────────────────────
        with st.expander("Raw predictions table"):
            disp = filtered.copy()
            for col in ["team_a_win_prob", "team_b_win_prob"]:
                if col in disp.columns:
                    disp[col] = disp[col].map("{:.1%}".format)
            drop_cols = [c for c in disp.columns if c.startswith("_")]
            if "key_features" in disp.columns:
                drop_cols.append("key_features")
            if drop_cols:
                disp = disp.drop(columns=drop_cols, errors="ignore")
            st.dataframe(disp, width="stretch", hide_index=True)
