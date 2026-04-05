from __future__ import annotations

from typing import Final
import re

import streamlit as st

from app.prediction_utils import predictions_age_hours
from app.styles import status_badge
from config import PipelineStatus
from src import state
from src.scheduler import is_running as scheduler_is_running
from src.scheduler import status as scheduler_status


_NAV_ITEMS: Final[dict[str, dict[str, str]]] = {
    "home":              {"page": "main.py",                       "label": "Home",              "icon": "🏠"},
    "daily_intel":       {"page": "pages/0_Daily_Intel.py",        "label": "Daily Intel",       "icon": "📡"},
    "match_intelligence":{"page": "pages/1_Match_Intelligence.py", "label": "Match Intelligence","icon": "🎯"},
    "stats_center":      {"page": "pages/4_Stats_Center.py",       "label": "Stats Center",      "icon": "📊"},
    "player_explorer":   {"page": "pages/5_Player_Explorer.py",    "label": "Player Explorer",   "icon": "👤"},
    "team_explorer":     {"page": "pages/6_Team_Analytics.py",     "label": "Team Explorer",     "icon": "🛰️"},
    "map_intelligence":  {"page": "pages/7_Map_Intelligence.py",   "label": "Map Intelligence",  "icon": "🗺️"},
    "event_explorer":    {"page": "pages/8_Event_Explorer.py",     "label": "Event Explorer",    "icon": "🏆"},
    "model_lab":         {"page": "pages/3_Model_Lab.py",          "label": "Model Lab",         "icon": "🤖"},
    "pipeline_control":  {"page": "pages/2_Pipeline_Control.py",   "label": "Pipeline Control",  "icon": "⚙️"},
    "pipeline_status":   {"page": "pages/11_Pipeline_Status.py",   "label": "Pipeline Status",   "icon": "🩺"},
    "scheduler":         {"page": "pages/12_Scheduler.py",         "label": "Scheduler",         "icon": "⏱️"},
    "update_data":       {"page": "pages/13_Update_Data.py",       "label": "Update Data",       "icon": "🔄"},
}

_SECTION_ITEMS: Final[list[tuple[str, list[str]]]] = [
    ("INTELLIGENCE", ["daily_intel", "match_intelligence"]),
    ("ANALYTICS",    ["stats_center", "player_explorer", "team_explorer", "map_intelligence", "event_explorer"]),
    ("AI LAB",       ["model_lab", "pipeline_control"]),
]

_SYSTEM_ITEMS: Final[list[str]] = ["pipeline_status", "scheduler", "update_data"]
_ALIASES: Final[dict[str, str]] = {
    "team_analytics": "team_explorer",
    "map_intel":      "map_intelligence",
}

_PIPELINE_STATUS_MAP: Final[dict[str, tuple[str, str]]] = {
    PipelineStatus.EMPTY:                  ("EMPTY",        "warn"),
    PipelineStatus.BOOTSTRAPPING:          ("BOOTSTRAPPING","info"),
    PipelineStatus.BUILDING_FEATURES:      ("BUILDING",     "info"),
    PipelineStatus.TRAINING:               ("TRAINING",     "info"),
    PipelineStatus.GENERATING_PREDICTIONS: ("PREDICTING",   "info"),
    PipelineStatus.READY:                  ("READY",        "ok"),
    PipelineStatus.UPDATING:               ("UPDATING",     "info"),
    PipelineStatus.ERROR:                  ("ERROR",        "error"),
}


# ── cached status reads (15-second TTL so sidebar doesn't hit disk every rerun) ─

@st.cache_data(show_spinner=False, ttl=15)
def _cached_sidebar_status() -> dict:
    sched = scheduler_status()
    return {
        "pipeline_status": state.get_pipeline_status(),
        "scheduler_running": scheduler_is_running(),
        "interval_hours": sched.get("interval_hours", 6),
        "pred_age": predictions_age_hours(),
        "last_update": state.last_update_str(),
    }


def _section_label(label: str) -> None:
    st.markdown(
        f'<div class="nav-section-label">{label}</div>',
        unsafe_allow_html=True,
    )


def _nav_link(item_key: str) -> None:
    """Render a clean page link — uses st.page_link (real <a> tag, no Python rerun)."""
    item = _NAV_ITEMS[item_key]
    st.page_link(
        item["page"],
        label=item["label"],
        icon=item["icon"],
        use_container_width=True,
    )


def _prediction_freshness_badge(pred_age: float | None) -> str:
    if pred_age is None:
        return status_badge("NO DATA", "warn")
    if pred_age < 1:
        return status_badge("FRESH", "ok")
    if pred_age < 4:
        return status_badge(f"{pred_age:.0f}h OLD", "info")
    return status_badge("STALE", "warn")


def safe_page_link(
    page: str,
    *,
    label: str,
    icon: str | None = None,
    disabled: bool = False,
    use_container_width: bool | None = None,
    query_params: dict[str, str] | None = None,
) -> None:
    """
    Navigate to a page.  When query_params are needed (e.g. player_id drill-down)
    we fall back to st.button + st.switch_page; otherwise use the lighter st.page_link.
    """
    target_page = _normalize_page_path(page)

    if query_params:
        # st.page_link doesn't support query_params — use button+switch_page
        button_label = f"{icon} {label}" if icon else label
        key_bits = [target_page, label]
        key_bits.extend(f"{k}={v}" for k, v in sorted(query_params.items()))
        button_key = "nav_" + re.sub(r"[^a-z0-9_]+", "_", "_".join(key_bits).lower()).strip("_")
        if st.button(
            button_label,
            key=button_key,
            disabled=disabled,
            use_container_width=bool(use_container_width),
        ):
            st.switch_page(target_page, query_params=query_params)
    else:
        st.page_link(
            target_page,
            label=label,
            icon=icon,
            disabled=disabled,
            use_container_width=bool(use_container_width),
        )


def _normalize_page_path(page: str) -> str:
    if page.startswith("app/"):
        return page[4:]
    return page


def _system_snapshot() -> None:
    status = _cached_sidebar_status()
    pipeline_status  = status["pipeline_status"]
    pipeline_label, pipeline_color = _PIPELINE_STATUS_MAP.get(pipeline_status, ("UNKNOWN", "warn"))
    sched_badge = status_badge(
        "RUNNING" if status["scheduler_running"] else "STOPPED",
        "ok" if status["scheduler_running"] else "warn",
    )
    pred_badge = _prediction_freshness_badge(status["pred_age"])

    st.markdown(
        '<div style="margin:0.6rem 0 0.2rem; padding:0.65rem 0.75rem; border-radius:6px;'
        'background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.05);">'
        f'<div style="font-size:0.76rem; color:#8888aa; line-height:2.0;">'
        f'Pipeline &nbsp;{status_badge(pipeline_label, pipeline_color)}<br>'
        f'Scheduler &nbsp;{sched_badge}<br>'
        f'Predictions &nbsp;{pred_badge}'
        f'</div>'
        f'<div style="font-size:0.71rem; color:#555577; margin-top:0.3rem;">'
        f'Interval: every {status["interval_hours"]:.0f}h &nbsp;·&nbsp; {status["last_update"]}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(current_page: str | None = None) -> None:
    current_page = _ALIASES.get(current_page or "", current_page)

    # Logo / wordmark
    st.markdown(
        '<div class="nav-logo">'
        '<span class="nav-logo-mark">◈</span> VAL INTEL'
        '<div class="nav-logo-sub">Valorant Intelligence Platform</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Home
    _nav_link("home")

    # Grouped sections
    for section_title, item_keys in _SECTION_ITEMS:
        _section_label(section_title)
        for item_key in item_keys:
            _nav_link(item_key)

    # System (collapsible, lighter weight)
    _section_label("SYSTEM")
    for item_key in _SYSTEM_ITEMS:
        _nav_link(item_key)
    _system_snapshot()

    st.markdown(
        "<hr style='border-color:rgba(255,255,255,0.05); margin:0.6rem 0 0.2rem;'>",
        unsafe_allow_html=True,
    )
