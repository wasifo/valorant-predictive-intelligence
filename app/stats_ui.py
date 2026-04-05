from __future__ import annotations

from datetime import timedelta
from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.sidebar_nav import render_sidebar_navigation
from app.styles import inject_css, intel_card, page_header, section_label, status_badge
from src.stat_registry import load_metric_definitions, load_stat_taxonomy
from src.stats_center import apply_stats_filters, available_filter_options, format_metric_value, load_stats_facts


@st.cache_data(show_spinner=False, ttl=300)
def load_stats_bundle() -> dict[str, pd.DataFrame]:
    return load_stats_facts()


@st.cache_data(show_spinner=False)
def load_metric_registry() -> dict[str, dict[str, Any]]:
    return load_metric_definitions()


@st.cache_data(show_spinner=False)
def load_taxonomy_registry() -> list[dict[str, Any]]:
    return load_stat_taxonomy()


def bar_chart(df: pd.DataFrame, *, label_col: str, value_col: str, title: str, color: str, top_n: int = 10) -> go.Figure:
    chart_df = df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=chart_df[value_col],
            y=chart_df[label_col],
            orientation="h",
            marker=dict(color=color, line=dict(color="rgba(255,255,255,0.08)", width=1)),
            text=chart_df[value_col].round(3),
            textposition="outside",
            hovertemplate=f"%{{y}}<br>{value_col}: %{{x}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=24, t=48, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e8f5"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zeroline=False),
        yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
        height=360,
    )
    return fig


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    table = df.copy()
    table = table.loc[:, ~table.columns.duplicated()].copy()
    for col in ("acs", "adr", "kills_per_map", "assists_per_map", "deaths_per_map", "avg_round_diff", "avg_rounds"):
        if col in table.columns:
            table[col] = table[col].map(lambda x: round(float(x), 1) if pd.notna(x) else x)
    for col in ("kd", "rating", "first_kills_per_map", "first_deaths_per_map", "top_player_rating"):
        if col in table.columns:
            table[col] = table[col].map(lambda x: round(float(x), 2) if pd.notna(x) else x)

    pct_cols = (
        "map_win_pct",
        "match_win_pct",
        "attack_round_win_pct",
        "defense_round_win_pct",
        "pistol_win_pct",
        "closing_pct",
        "comeback_pct",
        "pick_rate",
        "win_rate",
        "entry_success_pct",
        "attack_win_pct",
        "defense_win_pct",
        "overtime_rate",
        "kill_share",
        "entry_share",
        "top_player_kill_share",
        "top_player_entry_share",
        "top_two_kill_share",
    )
    for col in pct_cols:
        if col in table.columns:
            table[col] = table[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    if "headshot_pct" in table.columns:
        table["headshot_pct"] = table["headshot_pct"].map(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
    if "kast" in table.columns:
        table["kast"] = table["kast"].map(lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
    return table


def select_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.reindex(columns=list(dict.fromkeys(columns)))


def render_empty_state(message: str) -> None:
    st.markdown(
        f"""
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-radius:4px; padding:2.4rem; text-align:center; color:#8888aa;">
            <div style="font-size:2.2rem; margin-bottom:0.45rem;">📊</div>
            <div style="font-family:'Rajdhani',sans-serif; font-size:1.05rem; letter-spacing:0.06em;">
                {escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_family_cards() -> None:
    taxonomy = load_taxonomy_registry()
    cols = st.columns(3)
    for idx, family in enumerate(taxonomy):
        with cols[idx % 3]:
            supported = "LIVE" if family.get("leaderboard_support") else "NEEDS DATA"
            accent = "#00ff94" if family.get("leaderboard_support") else "#ffb347"
            st.markdown(
                intel_card(
                    family["family_name"],
                    supported,
                    family["description"],
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )


def render_stat_post_card(
    title: str,
    rows: pd.DataFrame,
    *,
    label_col: str,
    metric_col: str,
    metrics: dict[str, dict[str, Any]],
    subtitle: str = "",
    accent: str = "#ff4655",
    footer: str = "",
    max_rows: int = 10,
) -> None:
    preview = rows.head(max_rows).copy()
    if preview.empty:
        render_empty_state(f"No rows available for {title}.")
        return

    # Build row HTML via concatenation to avoid CommonMark whitespace issues.
    # Multiline f-strings with blank lines between <div> tags get parsed as
    # paragraph breaks by Streamlit's markdown renderer, causing raw HTML to
    # appear as visible text.  Concatenation keeps everything contiguous.
    row_parts: list[str] = []
    for idx, (_, row) in enumerate(preview.iterrows(), start=1):
        label = escape(str(row.get(label_col, "Unknown")))
        value = escape(format_metric_value(metric_col, metrics, row.get(metric_col)))
        detail = row.get("team") or row.get("scope") or row.get("region") or ""
        detail_html = (
            f'<div style="font-size:0.72rem; color:#8888aa;">{escape(str(detail))}</div>'
            if detail else ""
        )
        row_parts.append(
            '<div style="display:flex; justify-content:space-between; gap:0.8rem; '
            'padding:0.45rem 0; border-bottom:1px solid rgba(255,255,255,0.05);">'
            '<div>'
            f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.98rem; color:#e8e8f5;">'
            f'<span style="color:{accent}; margin-right:0.35rem;">#{idx}</span>{label}'
            '</div>'
            + detail_html +
            '</div>'
            f'<div style="font-family:\'Share Tech Mono\',monospace; font-size:1rem; color:{accent};">'
            f'{value}'
            '</div>'
            '</div>'
        )

    subtitle_html = (
        f'<div style="font-size:0.78rem; color:#8888aa; margin-bottom:0.65rem;">{escape(subtitle)}</div>'
        if subtitle else ""
    )
    footer_html = (
        f'<div style="font-size:0.72rem; color:#8888aa; margin-top:0.5rem;">{escape(footer)}</div>'
        if footer else ""
    )

    card_html = (
        f'<div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06); '
        f'border-left:3px solid {accent}; border-radius:4px; '
        f'padding:1rem 1.2rem; margin-bottom:0.75rem;">'
        f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:1.05rem; '
        f'letter-spacing:0.08em; text-transform:uppercase; color:#e8e8f5;">'
        f'{escape(title)}'
        f'</div>'
        + subtitle_html
        + "".join(row_parts)
        + footer_html
        + '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_metric_note(metric_key: str) -> None:
    meta = load_metric_registry().get(metric_key)
    if not meta:
        return
    support = "Supported" if meta.get("supported") else "Not source-backed yet"
    color = "ok" if meta.get("supported") else "warn"
    st.markdown(
        f"""
        <div style="font-size:0.8rem; color:#8888aa; padding:0.1rem 0 0.6rem;">
            {status_badge(support, color)} {escape(meta.get("formula", ""))}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_shell(title: str, subtitle: str) -> None:
    inject_css()
    page_header(title, subtitle)


def _sidebar_section(label: str) -> None:
    """Render a styled uppercase section divider inside the sidebar."""
    st.markdown(
        f'<p style="font-family:\'Rajdhani\',sans-serif; font-size:0.68rem; '
        f'letter-spacing:0.16em; text-transform:uppercase; color:#555577; '
        f'margin:0.9rem 0 0.3rem; padding-top:0.5rem; '
        f'border-top:1px solid rgba(255,255,255,0.05);">{label}</p>',
        unsafe_allow_html=True,
    )


def _quick_preset_row(
    key: str,
    min_date,
    max_date,
    *,
    include_region_presets: bool = True,
) -> tuple[Any, Any, list[str]]:
    """
    Render quick-select preset chips for date and region.
    Returns (start_date, end_date, region_preset_list).
    """
    from datetime import date as _date

    presets = {
        "Last 7d":  7,
        "Last 30d": 30,
        "Last 90d": 90,
        "All time": None,
    }
    preset_key = f"{key}_date_preset"
    chosen = st.radio(
        "Quick date",
        list(presets.keys()),
        index=1,          # "Last 30d" default
        horizontal=True,
        key=preset_key,
        label_visibility="collapsed",
    )
    days = presets[chosen]
    if days is None or max_date is None:
        start_date = min_date
        end_date   = max_date
    else:
        from datetime import timedelta
        end_date   = max_date
        start_date = max(min_date, max_date - _date.resolution.__class__(days=days)) if min_date else max_date - timedelta(days=days)
        # Use timedelta properly
        import datetime as _dt
        end_date   = max_date
        start_date = max(min_date, max_date - _dt.timedelta(days=days)) if min_date else max_date

    region_presets: list[str] = []
    if include_region_presets:
        region_key = f"{key}_region_preset"
        REGION_CHIPS = ["", "Americas", "EMEA", "Pacific", "China"]
        region_choice = st.radio(
            "Quick region",
            REGION_CHIPS,
            index=0,
            horizontal=True,
            key=region_key,
            format_func=lambda v: "All regions" if v == "" else v,
            label_visibility="collapsed",
        )
        if region_choice:
            region_presets = [region_choice]

    return start_date, end_date, region_presets


def render_stats_sidebar(
    facts: dict[str, pd.DataFrame],
    *,
    key_prefix: str,
    title: str = "Scope & Filters",
    include_agent_filter: bool = True,
    include_player_filter: bool = True,
    include_team_filter: bool = True,
    include_sample_sliders: bool = True,
) -> dict[str, Any]:
    """
    Upgraded filter sidebar with:
    - Quick date/region presets
    - Progressive disclosure (Core Scope always visible, Entity/Threshold in expanders)
    - Result count badge
    - Reset button
    - Better placeholder labels
    - Grouped sections
    """
    player_facts   = facts.get("player_facts",   pd.DataFrame())
    team_map_facts = facts.get("team_map_facts",  pd.DataFrame())
    comp_facts     = facts.get("comp_facts",      pd.DataFrame())
    opts           = available_filter_options(facts)

    has_dates = not team_map_facts.empty and team_map_facts["date"].notna().any()
    min_date  = team_map_facts["date"].dropna().min().date() if has_dates else None
    max_date  = team_map_facts["date"].dropna().max().date() if has_dates else None

    with st.sidebar:
        render_sidebar_navigation(key_prefix)
        st.markdown(
            f'<div style="font-family:\'Rajdhani\',sans-serif; font-size:0.82rem; '
            f'font-weight:700; letter-spacing:0.12em; text-transform:uppercase; '
            f'color:#e8e8f5; margin-bottom:0.5rem;">{title}</div>',
            unsafe_allow_html=True,
        )

        # ── RESET button ──────────────────────────────────────────────────────
        reset_key = f"{key_prefix}_reset"
        if st.button("↺ Reset all filters", key=reset_key, use_container_width=True):
            # Clear all filter-related session_state keys for this prefix
            for k in list(st.session_state.keys()):
                if k.startswith(key_prefix) and k != reset_key:
                    del st.session_state[k]
            st.rerun()

        # ── CORE SCOPE ────────────────────────────────────────────────────────
        _sidebar_section("Date Range")
        if min_date and max_date:
            start_date, end_date, region_presets_from_chip = _quick_preset_row(
                key_prefix, min_date, max_date,
                include_region_presets=True,
            )
            # Allow manual override on top of preset
            custom_range = st.date_input(
                "Custom range (optional)",
                value=(start_date, end_date),
                min_value=min_date,
                max_value=max_date,
                key=f"{key_prefix}_date_range",
                label_visibility="collapsed",
            )
            if isinstance(custom_range, (tuple, list)) and len(custom_range) == 2:
                start_date, end_date = custom_range[0], custom_range[1]
            elif custom_range:
                start_date = end_date = custom_range
        else:
            start_date = end_date = None
            region_presets_from_chip = []

        _sidebar_section("Region & Tier")
        selected_regions = st.multiselect(
            "Region",
            options=opts["regions"],
            default=region_presets_from_chip if "region_presets_from_chip" in dir() else [],
            placeholder="All regions",
            key=f"{key_prefix}_regions",
        )
        selected_tiers = st.multiselect(
            "Tier",
            options=opts["tiers"],
            default=[],
            placeholder="All tiers",
            key=f"{key_prefix}_tiers",
        )

        # ── ENTITY SCOPE (progressive disclosure) ────────────────────────────
        with st.expander("Entity Filters  ·  Event / Map / Stage / Team / Player", expanded=False):
            selected_events = st.multiselect(
                "Event",
                options=opts["events"],
                default=[],
                placeholder="All events",
                key=f"{key_prefix}_events",
            )
            selected_stages = st.multiselect(
                "Stage",
                options=opts["stages"],
                default=[],
                placeholder="All stages",
                key=f"{key_prefix}_stages",
            )
            selected_maps = st.multiselect(
                "Map",
                options=opts["maps"],
                default=[],
                placeholder="All maps",
                key=f"{key_prefix}_maps",
            )
            selected_agents = (
                st.multiselect(
                    "Agent",
                    options=opts["agents"],
                    default=[],
                    placeholder="All agents",
                    key=f"{key_prefix}_agents",
                )
                if include_agent_filter else []
            )
            selected_teams = (
                st.multiselect(
                    "Team",
                    options=opts["teams"],
                    default=[],
                    placeholder="All teams",
                    key=f"{key_prefix}_teams",
                )
                if include_team_filter else []
            )
            selected_players = (
                st.multiselect(
                    "Player",
                    options=opts["players"],
                    default=[],
                    placeholder="All players",
                    key=f"{key_prefix}_players",
                )
                if include_player_filter else []
            )
        # defaults for pages that skip entity expander
        if "selected_events"  not in dir(): selected_events  = []
        if "selected_stages"  not in dir(): selected_stages  = []
        if "selected_maps"    not in dir(): selected_maps    = []
        if "selected_agents"  not in dir(): selected_agents  = []
        if "selected_teams"   not in dir(): selected_teams   = []
        if "selected_players" not in dir(): selected_players = []

        # ── SAMPLE THRESHOLDS (progressive disclosure) ────────────────────────
        min_maps = min_matches = min_rounds = min_agent_picks = 1
        min_rounds = 24
        if include_sample_sliders:
            with st.expander("Sample Thresholds", expanded=False):
                st.caption("Hide rows with too few maps / matches to be meaningful.")
                min_maps = st.slider(
                    "Min maps played", min_value=1, max_value=20, value=5, step=1,
                    key=f"{key_prefix}_min_maps",
                )
                min_matches = st.slider(
                    "Min matches played", min_value=1, max_value=15, value=2, step=1,
                    key=f"{key_prefix}_min_matches",
                )
                min_rounds = st.slider(
                    "Min rounds played", min_value=24, max_value=480, value=120, step=24,
                    key=f"{key_prefix}_min_rounds",
                )
                min_agent_picks = st.slider(
                    "Min agent picks", min_value=1, max_value=60, value=20, step=1,
                    key=f"{key_prefix}_min_agent_picks",
                )

    # ── Apply filters ─────────────────────────────────────────────────────────
    filtered = apply_stats_filters(
        facts,
        start_date=start_date,
        end_date=end_date,
        events=selected_events,
        regions=selected_regions,
        tiers=selected_tiers,
        maps=selected_maps,
        agents=selected_agents,
        teams=selected_teams,
        players=selected_players,
        stages=selected_stages,
    )

    pf  = filtered.get("player_facts",   pd.DataFrame())
    tmf = filtered.get("team_map_facts",  pd.DataFrame())

    # ── Active filter badge list ───────────────────────────────────────────────
    active_bits: list[str] = []
    if start_date and end_date:
        active_bits.append(f"{start_date:%b %d} → {end_date:%b %d}")
    for values in (selected_regions, selected_tiers, selected_events, selected_stages,
                   selected_maps, selected_agents, selected_teams, selected_players):
        active_bits.extend(values[:2])
    if len(selected_events) > 2:
        active_bits.append(f"+{len(selected_events) - 2} events")

    # ── Result count shown back in sidebar ────────────────────────────────────
    n_players = pf["player_id"].nunique() if not pf.empty and "player_id" in pf.columns else 0
    n_maps    = len(tmf)                  if not tmf.empty else 0
    with st.sidebar:
        st.markdown(
            f'<div style="font-size:0.74rem; color:#8888aa; '
            f'font-family:\'Share Tech Mono\',monospace; margin-top:0.5rem;">'
            f'{n_players} players &nbsp;·&nbsp; {n_maps} map rows in scope'
            f'</div>',
            unsafe_allow_html=True,
        )
        if n_players == 0 and n_maps == 0 and (active_bits or start_date):
            st.warning("Filters returned no data — try broadening the date range or removing some filters.", icon="⚠️")

    return {
        "filtered":       filtered,
        "player_facts":   player_facts,
        "team_map_facts": team_map_facts,
        "comp_facts":     comp_facts,
        "player_view":    pf,
        "team_map_view":  tmf,
        "comp_view":      filtered.get("comp_facts", pd.DataFrame()),
        "active_bits":    active_bits,
        "thresholds": {
            "min_maps":         min_maps,
            "min_matches":      min_matches,
            "min_rounds":       min_rounds,
            "min_agent_picks":  min_agent_picks,
        },
    }


def render_active_badges(active_bits: list[str]) -> None:
    if not active_bits:
        return
    badges = " ".join(status_badge(bit, "info") for bit in active_bits)
    st.markdown(f'<div style="padding:0.2rem 0 0.8rem;">{badges}</div>', unsafe_allow_html=True)


def render_top_filters(
    facts: dict[str, pd.DataFrame],
    *,
    key_prefix: str,
    include_agent_filter: bool = True,
    include_player_filter: bool = True,
    include_team_filter: bool = True,
    include_sample_sliders: bool = True,
) -> dict[str, Any]:
    """
    Render page-level filters at the top of the main content area (not sidebar).
    Returns the same dict shape as render_stats_sidebar for drop-in compatibility.

    Layout:
      Row 1  →  date preset chips  |  region  |  tier  |  reset
      Row 2  →  [expander] More Filters: event / map / stage / team / player
      Row 3  →  [expander] Thresholds: min maps / matches / rounds / picks
      Strip  →  active badges + result count
    """
    import datetime as _dt

    player_facts   = facts.get("player_facts",   pd.DataFrame())
    team_map_facts = facts.get("team_map_facts",  pd.DataFrame())
    comp_facts     = facts.get("comp_facts",      pd.DataFrame())
    opts           = available_filter_options(facts)

    has_dates = not team_map_facts.empty and team_map_facts["date"].notna().any()
    min_date  = team_map_facts["date"].dropna().min().date() if has_dates else None
    max_date  = team_map_facts["date"].dropna().max().date() if has_dates else None

    # ── Section marker ────────────────────────────────────────────────────────
    st.markdown('<div class="filter-bar-label">Filters</div>', unsafe_allow_html=True)

    # ── Row 1: date preset / region / tier / reset ────────────────────────────
    c_date, c_region, c_tier, c_reset = st.columns([3.0, 2.2, 2.2, 0.9])

    with c_date:
        _DATE_PRESETS: dict[str, int | None] = {
            "Last 30d": 30, "Last 90d": 90, "Last 365d": 365, "All time": None,
        }
        date_choice = st.radio(
            "Period",
            list(_DATE_PRESETS.keys()),
            index=1,
            horizontal=True,
            key=f"{key_prefix}_date_preset",
            label_visibility="collapsed",
        )
        days = _DATE_PRESETS[date_choice]
        if days is None or max_date is None:
            start_date, end_date = min_date, max_date
        else:
            end_date   = max_date
            start_date = (
                max(min_date, max_date - _dt.timedelta(days=days))
                if min_date else max_date - _dt.timedelta(days=days)
            )

    with c_region:
        selected_regions = st.multiselect(
            "Region",
            options=opts["regions"],
            default=[],
            placeholder="All regions",
            key=f"{key_prefix}_regions",
            label_visibility="collapsed",
        )

    with c_tier:
        selected_tiers = st.multiselect(
            "Tier",
            options=opts["tiers"],
            default=[],
            placeholder="All tiers",
            key=f"{key_prefix}_tiers",
            label_visibility="collapsed",
        )

    with c_reset:
        reset_key = f"{key_prefix}_reset"
        st.markdown("<div style='padding-top:0.05rem;'></div>", unsafe_allow_html=True)
        if st.button("↺ Reset", key=reset_key, use_container_width=True):
            for k in list(st.session_state.keys()):
                if k.startswith(key_prefix) and k != reset_key:
                    del st.session_state[k]
            st.rerun()

    # ── Row 2: entity filters (progressive disclosure) ────────────────────────
    entity_label_parts = ["Event", "Map", "Stage"]
    if include_team_filter:
        entity_label_parts.append("Team")
    if include_player_filter:
        entity_label_parts.append("Player")
    if include_agent_filter:
        entity_label_parts.append("Agent")

    with st.expander(f"More Filters  ·  {' / '.join(entity_label_parts)}", expanded=False):
        x1, x2, x3 = st.columns(3)
        with x1:
            selected_events = st.multiselect(
                "Event", options=opts["events"], default=[],
                placeholder="All events", key=f"{key_prefix}_events",
            )
            selected_maps = st.multiselect(
                "Map", options=opts["maps"], default=[],
                placeholder="All maps", key=f"{key_prefix}_maps",
            )
        with x2:
            selected_stages = st.multiselect(
                "Stage", options=opts["stages"], default=[],
                placeholder="All stages", key=f"{key_prefix}_stages",
            )
            selected_agents = (
                st.multiselect(
                    "Agent", options=opts["agents"], default=[],
                    placeholder="All agents", key=f"{key_prefix}_agents",
                )
                if include_agent_filter else []
            )
        with x3:
            selected_teams = (
                st.multiselect(
                    "Team", options=opts["teams"], default=[],
                    placeholder="All teams", key=f"{key_prefix}_teams",
                )
                if include_team_filter else []
            )
            selected_players = (
                st.multiselect(
                    "Player", options=opts["players"], default=[],
                    placeholder="All players", key=f"{key_prefix}_players",
                )
                if include_player_filter else []
            )

    # ── Row 3: thresholds ─────────────────────────────────────────────────────
    min_maps = min_matches = min_agent_picks = 1
    min_rounds = 24
    if include_sample_sliders:
        with st.expander("Thresholds", expanded=False):
            t1, t2, t3, t4 = st.columns(4)
            with t1:
                min_maps = st.slider("Min maps", 1, 20, 5, 1, key=f"{key_prefix}_min_maps")
            with t2:
                min_matches = st.slider("Min matches", 1, 15, 2, 1, key=f"{key_prefix}_min_matches")
            with t3:
                min_rounds = st.slider("Min rounds", 24, 480, 120, 24, key=f"{key_prefix}_min_rounds")
            with t4:
                min_agent_picks = st.slider("Min agent picks", 1, 60, 20, 1, key=f"{key_prefix}_min_agent_picks")

    # ── Apply filters ─────────────────────────────────────────────────────────
    filtered = apply_stats_filters(
        facts,
        start_date=start_date,
        end_date=end_date,
        events=selected_events,
        regions=selected_regions,
        tiers=selected_tiers,
        maps=selected_maps,
        agents=selected_agents,
        teams=selected_teams,
        players=selected_players,
        stages=selected_stages,
    )

    pf  = filtered.get("player_facts",   pd.DataFrame())
    tmf = filtered.get("team_map_facts",  pd.DataFrame())

    # ── Active badges + result count ──────────────────────────────────────────
    active_bits: list[str] = []
    if start_date and end_date and date_choice != "All time":
        active_bits.append(f"{start_date:%b %d} → {end_date:%b %d}")
    for vals in (selected_regions, selected_tiers):
        active_bits.extend(vals[:2])
    for vals in (selected_events, selected_stages, selected_maps,
                 selected_agents, selected_teams, selected_players):
        active_bits.extend(vals[:1])

    n_players = pf["player_id"].nunique() if not pf.empty and "player_id" in pf.columns else 0
    n_maps    = len(tmf) if not tmf.empty else 0

    strip_parts: list[str] = []
    if active_bits:
        strip_parts.append(" ".join(status_badge(b, "info") for b in active_bits))
    strip_parts.append(
        f'<span style="font-family:\'Share Tech Mono\',monospace; font-size:0.73rem; '
        f'color:#555577;">{n_players:,} players · {n_maps:,} map rows</span>'
    )
    st.markdown(
        '<div class="filter-active-strip">' + " &nbsp;·&nbsp; ".join(strip_parts) + "</div>",
        unsafe_allow_html=True,
    )

    if n_players == 0 and n_maps == 0 and active_bits:
        st.warning("No data for current filters — try broadening the date range or removing some filters.", icon="⚠️")

    st.markdown("<hr class='filter-bar-sep'>", unsafe_allow_html=True)

    return {
        "filtered":       filtered,
        "player_facts":   player_facts,
        "team_map_facts": team_map_facts,
        "comp_facts":     comp_facts,
        "player_view":    pf,
        "team_map_view":  tmf,
        "comp_view":      filtered.get("comp_facts", pd.DataFrame()),
        "active_bits":    active_bits,
        "thresholds": {
            "min_maps":        min_maps,
            "min_matches":     min_matches,
            "min_rounds":      min_rounds,
            "min_agent_picks": min_agent_picks,
        },
    }
