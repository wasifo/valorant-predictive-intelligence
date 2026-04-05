from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, page_header, section_label, status_badge
from src.daily_intel import (
    CARD_CATALOGUE,
    SCOPES,
    delete_old_posts,
    generate_daily_posts,
    get_post_summary,
    load_daily_posts,
)

st.set_page_config(
    page_title="Daily Intel · VAL INTEL",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
page_header("Daily Intel", "Auto-generated willminder-style stat cards refreshed every 6 hours.")


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    render_sidebar_navigation("daily_intel")
    st.markdown(
        '<p style="font-family:\'Rajdhani\',sans-serif; font-size:0.68rem; '
        'letter-spacing:0.16em; text-transform:uppercase; color:#555577; '
        'margin:0.8rem 0 0.2rem;">Post Filters</p>',
        unsafe_allow_html=True,
    )

    scope_options = list(SCOPES.keys())
    scope_sel = st.selectbox(
        "Time scope",
        options=[""] + scope_options,
        format_func=lambda k: "All scopes" if k == "" else SCOPES[k]["label"],
        key="di_scope",
    )

    entity_sel = st.selectbox(
        "Category",
        options=["", "player", "team", "agent"],
        format_func=lambda k: {"": "All categories", "player": "Players", "team": "Teams", "agent": "Agents"}[k],
        key="di_entity",
    )

    all_ctypes = sorted({c["card_type"] for c in CARD_CATALOGUE})
    ctype_label_map = {c["card_type"]: c["title"] for c in CARD_CATALOGUE}
    ctype_sel = st.selectbox(
        "Card type",
        options=[""] + all_ctypes,
        format_func=lambda k: "All card types" if k == "" else ctype_label_map.get(k, k),
        key="di_ctype",
    )

    quality_sel = st.selectbox(
        "Data quality",
        options=["", "ok", "warn", "error"],
        format_func=lambda k: {"": "Any quality", "ok": "OK", "warn": "Warning", "error": "Error"}[k],
        key="di_quality",
    )

    days_back = st.slider("Look-back window (days)", min_value=1, max_value=90, value=14, key="di_days_back")

    st.divider()

    st.markdown(
        '<p style="font-family:\'Rajdhani\',sans-serif; font-size:0.68rem; '
        'letter-spacing:0.16em; text-transform:uppercase; color:#555577; '
        'margin:0.8rem 0 0.2rem;">Generate New Posts</p>',
        unsafe_allow_html=True,
    )
    gen_scope = st.selectbox(
        "Generation scope",
        options=scope_options,
        format_func=lambda k: SCOPES[k]["label"],
        key="di_gen_scope",
    )
    gen_force = st.checkbox("Force regenerate (overwrite today's posts)", value=False, key="di_force")

    if st.button("Generate Now", type="primary", use_container_width=True):
        with st.spinner("Generating stat cards…"):
            ids = generate_daily_posts(scope=gen_scope, force=gen_force)
        if ids:
            st.success(f"Generated {len(ids)} post(s).")
        else:
            st.info("No new posts generated — may already exist today. Use Force to regenerate.")
        st.rerun()

    st.divider()
    st.caption("Old posts auto-pruned after 30 days.")
    if st.button("Prune old posts", use_container_width=True):
        n = delete_old_posts(keep_days=30)
        st.info(f"Deleted {n} old post(s).")
        st.rerun()


# ── Summary strip ──────────────────────────────────────────────────────────────

summary = get_post_summary()
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Posts", summary.get("total", 0))
with col2:
    st.metric("Generated Today", summary.get("today", 0))
with col3:
    latest = summary.get("latest_at", "")
    st.metric("Latest Generated", latest[:10] if latest else "—")
with col4:
    st.metric("Scope Coverage", f"{len(SCOPES)} scopes")


# ── Load posts ─────────────────────────────────────────────────────────────────

posts = load_daily_posts(
    limit=120,
    card_type=ctype_sel,
    scope=scope_sel,
    entity_type=entity_sel,
    quality_filter=quality_sel,
    days_back=days_back,
)

if posts.empty:
    st.divider()
    st.info(
        "No daily intel posts found for the current filters. "
        "Use **Generate Now** in the sidebar to create your first batch of stat cards.",
        icon="📡",
    )
    st.stop()


# ── Group by scope then entity_type ───────────────────────────────────────────

section_label(f"{len(posts)} Card(s) Found")

_QUALITY_COLOR = {"ok": "ok", "warn": "warn", "error": "error"}
_ENTITY_ACCENT = {"player": "#ff4655", "team": "#00d4ff", "agent": "#00ff94"}
_ENTITY_ICON   = {"player": "👤", "team": "🛰️", "agent": "🎭"}


def _render_post_card(row: "pd.Series") -> None:  # type: ignore[name-defined]
    """Render one daily intel post as a styled stat card."""
    rows_data: list[dict] = row.get("rows", [])
    accent = _ENTITY_ACCENT.get(str(row.get("entity_type", "")), "#ff4655")
    quality = str(row.get("data_quality", "ok"))
    quality_note = str(row.get("data_quality_note", "") or "")
    scope_lbl = str(row.get("scope_label", "") or "")
    subtitle = str(row.get("subtitle", "") or "")
    footer = str(row.get("footer", "") or "")
    title = str(row.get("title", "Stat Card"))
    generated_at = str(row.get("generated_at", ""))[:16].replace("T", " ")

    # Build row HTML via concatenation (avoid CommonMark blank-line truncation)
    row_html_parts: list[str] = []
    for item in rows_data[:10]:
        rank = item.get("rank", "")
        label = escape(str(item.get("label", "")))
        value = str(item.get("value") or "—")
        team = escape(str(item.get("team", "") or ""))
        try:
            fval = float(value)
            # Format as percent if value <= 1 and metric suggests percent
            metric_key = str(row.get("metric_key", ""))
            if metric_key.endswith("_pct") or metric_key in ("kast", "win_rate"):
                value = f"{fval:.1%}"
            elif fval == int(fval):
                value = str(int(fval))
            else:
                value = f"{fval:.2f}"
        except (TypeError, ValueError):
            pass
        team_html = f'<div style="font-size:0.72rem; color:#8888aa;">{team}</div>' if team else ""
        row_html_parts.append(
            '<div style="display:flex; justify-content:space-between; gap:0.8rem; padding:0.4rem 0; border-bottom:1px solid rgba(255,255,255,0.05);">'
            '<div>'
            f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.95rem; color:#e8e8f5;">'
            f'<span style="color:{accent}; margin-right:0.35rem;">#{rank}</span>{label}'
            '</div>'
            + team_html +
            '</div>'
            f'<div style="font-family:\'Share Tech Mono\',monospace; font-size:0.98rem; color:{accent};">{escape(value)}</div>'
            '</div>'
        )

    subtitle_html = f'<div style="font-size:0.76rem; color:#8888aa; margin-bottom:0.5rem;">{escape(subtitle)}</div>' if subtitle else ""
    footer_html = f'<div style="font-size:0.7rem; color:#555577; margin-top:0.5rem;">{escape(footer)}</div>' if footer else ""
    quality_html = ""
    if quality != "ok":
        quality_html = (
            f'<div style="font-size:0.72rem; color:#{"ffb347" if quality == "warn" else "ff4655"}; margin-top:0.4rem;">'
            f'{"⚠" if quality == "warn" else "✖"} {escape(quality_note)}</div>'
        )

    badge_color = "#00ff94" if quality == "ok" else ("#ffb347" if quality == "warn" else "#ff4655")
    badge_html = (
        f'<span style="font-size:0.65rem; font-family:\'Rajdhani\',sans-serif; '
        f'letter-spacing:0.1em; text-transform:uppercase; background:rgba(255,255,255,0.06); '
        f'color:{badge_color}; border-radius:3px; padding:0.1em 0.45em; margin-left:0.5rem;">'
        f'{quality.upper()}</span>'
    )

    card_html = (
        f'<div style="background:#12122a; border:1px solid rgba(255,255,255,0.08); '
        f'border-top:3px solid {accent}; border-radius:8px; padding:1rem 1.2rem; '
        f'margin-bottom:0.6rem;">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.1rem;">'
        f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:1.0rem; letter-spacing:0.07em; '
        f'text-transform:uppercase; color:#e8e8f5;">{escape(title)}</div>'
        f'<div style="font-size:0.68rem; color:#555577;">{escape(generated_at)} UTC{badge_html}</div>'
        f'</div>'
        + subtitle_html
        + "".join(row_html_parts)
        + quality_html
        + footer_html
        + "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


# Group by scope
scopes_present = posts["scope"].unique() if "scope" in posts.columns else []
scope_order = list(SCOPES.keys())
scopes_present_sorted = [s for s in scope_order if s in scopes_present] + [s for s in scopes_present if s not in scope_order]

for scope_key in scopes_present_sorted:
    scope_posts = posts[posts["scope"] == scope_key]
    if scope_posts.empty:
        continue
    scope_lbl = SCOPES.get(scope_key, {}).get("label", scope_key)
    st.markdown(
        f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.75rem; '
        f'letter-spacing:0.18em; text-transform:uppercase; color:#555577; '
        f'margin:1.4rem 0 0.5rem;">── {escape(scope_lbl)} ──</div>',
        unsafe_allow_html=True,
    )

    # Sub-group by entity_type
    entity_order = ["player", "team", "agent"]
    entities_present = scope_posts["entity_type"].unique() if "entity_type" in scope_posts.columns else []
    entities_sorted = [e for e in entity_order if e in entities_present] + [e for e in entities_present if e not in entity_order]

    for entity in entities_sorted:
        entity_posts = scope_posts[scope_posts["entity_type"] == entity]
        if entity_posts.empty:
            continue
        icon = _ENTITY_ICON.get(str(entity), "")
        entity_label = {"player": "Players", "team": "Teams", "agent": "Agents"}.get(str(entity), str(entity))
        section_label(f"{icon} {entity_label}")
        cols = st.columns(2)
        for i, (_, post_row) in enumerate(entity_posts.iterrows()):
            with cols[i % 2]:
                _render_post_card(post_row)
