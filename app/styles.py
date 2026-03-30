"""
Shared CSS for the Valorant Predictive Intelligence dashboard.

Call inject_css() at the top of every Streamlit page.
"""
import streamlit as st


# ─── full CSS string ──────────────────────────────────────────────────────────

CSS = """
<style>
/* ── Google Fonts ─────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Inter:wght@300;400;500;600&family=Share+Tech+Mono&display=swap');

/* ── CSS Variables ────────────────────────────────────────────────────── */
:root {
    --bg-primary:    #0d0d1a;
    --bg-secondary:  #14142b;
    --bg-card:       #1a1a35;
    --bg-card-hover: #1f1f40;
    --accent:        #ff4655;
    --accent-dim:    rgba(255, 70, 85, 0.15);
    --accent-glow:   rgba(255, 70, 85, 0.35);
    --secondary:     #00d4ff;
    --secondary-dim: rgba(0, 212, 255, 0.15);
    --purple:        #7e5bef;
    --text-primary:  #e8e8f5;
    --text-muted:    #8888aa;
    --border:        rgba(255, 70, 85, 0.18);
    --border-subtle: rgba(255, 255, 255, 0.06);
    --success:       #00ff94;
    --warning:       #ffb347;
    --win-color:     #00d4ff;
    --lose-color:    #ff4655;
}

/* ── Global ───────────────────────────────────────────────────────────── */
.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', system-ui, sans-serif !important;
}

/* Fix white flash on load */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: var(--text-primary) !important;
}
[data-testid="stSidebarNav"] a {
    color: var(--text-muted) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    font-weight: 600 !important;
    transition: color 0.2s ease !important;
}
[data-testid="stSidebarNav"] a:hover {
    color: var(--accent) !important;
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    color: var(--accent) !important;
    border-left: 2px solid var(--accent) !important;
    padding-left: 8px !important;
}

/* ── Headings ─────────────────────────────────────────────────────────── */
h1, h2, h3 {
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 0.06em !important;
    color: var(--text-primary) !important;
}
h1 { font-size: 2.2rem !important; font-weight: 700 !important; }
h2 { font-size: 1.5rem !important; font-weight: 600 !important; }
h3 { font-size: 1.15rem !important; font-weight: 600 !important; }

/* ── Buttons ──────────────────────────────────────────────────────────── */
.stButton > button {
    background:    transparent !important;
    border:        1px solid var(--accent) !important;
    color:         var(--accent) !important;
    font-family:   'Rajdhani', sans-serif !important;
    font-weight:   700 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    border-radius: 2px !important;
    padding:       0.45rem 1.2rem !important;
    transition:    all 0.2s ease !important;
}
.stButton > button:hover {
    background:  var(--accent-dim) !important;
    box-shadow:  0 0 18px var(--accent-glow) !important;
    transform:   translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
    box-shadow: none !important;
}

/* Secondary button style (use st.markdown with class) */
.btn-secondary > button {
    border-color: var(--secondary) !important;
    color: var(--secondary) !important;
}
.btn-secondary > button:hover {
    background:  var(--secondary-dim) !important;
    box-shadow:  0 0 18px rgba(0,212,255,0.3) !important;
}

/* ── Metrics ──────────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background:    var(--bg-card) !important;
    border:        1px solid var(--border-subtle) !important;
    border-radius: 4px !important;
    padding:       1rem !important;
}
[data-testid="metric-container"] label {
    color:       var(--text-muted) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size:   0.8rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color:       var(--text-primary) !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size:   1.8rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.85rem !important;
}

/* ── Selectbox / input ────────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background:    var(--bg-card) !important;
    border:        1px solid var(--border-subtle) !important;
    border-radius: 2px !important;
    color:         var(--text-primary) !important;
}

/* ── Dataframes / tables ──────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle) !important;
    border-radius: 4px !important;
}

/* ── Expanders ────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background:    var(--bg-card) !important;
    border:        1px solid var(--border-subtle) !important;
    border-radius: 4px !important;
}

/* ── Dividers ─────────────────────────────────────────────────────────── */
hr {
    border-color: var(--border-subtle) !important;
    margin: 1.5rem 0 !important;
}

/* ── Spinner text ─────────────────────────────────────────────────────── */
.stSpinner > div {
    border-color: var(--accent) transparent transparent transparent !important;
}

/* ── Scrollbar ────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── Success/warning/error alerts ────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 2px !important;
}

/* ── Tab components ───────────────────────────────────────────────────── */
[data-testid="stTabs"] button {
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}
</style>
"""


# ─── custom HTML components ───────────────────────────────────────────────────

def inject_css() -> None:
    """Inject the futuristic dark CSS into the current Streamlit page."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    """Render a styled page header with optional subtitle."""
    sub_html = (
        f'<p style="color:#8888aa; font-size:0.95rem; margin:0; '
        f'letter-spacing:0.04em;">{subtitle}</p>'
        if subtitle else ""
    )
    st.markdown(
        f"""
        <div style="padding:1.5rem 0 1rem; border-bottom:1px solid rgba(255,70,85,0.2); margin-bottom:1.5rem;">
            <h1 style="margin:0; font-family:'Rajdhani',sans-serif; font-size:2.2rem;
                       font-weight:700; letter-spacing:0.06em; color:#e8e8f5;">
                {title}
            </h1>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(content_html: str, accent: str = "#ff4655") -> None:
    """Render a styled dark card."""
    st.markdown(
        f"""
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-left:3px solid {accent}; border-radius:4px;
                    padding:1rem 1.2rem; margin-bottom:0.75rem;">
            {content_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def prob_bar(team_a: str, team_b: str, prob_a: float, accent_a: str = "#ff4655", accent_b: str = "#00d4ff") -> None:
    """Render a win-probability bar comparing two teams."""
    prob_b = 1.0 - prob_a
    pct_a = f"{prob_a*100:.1f}%"
    pct_b = f"{prob_b*100:.1f}%"
    winner_a = prob_a >= prob_b

    name_a_style = f"font-weight:700; color:{accent_a};" if winner_a else "color:#8888aa;"
    name_b_style = f"font-weight:700; color:{accent_b};" if not winner_a else "color:#8888aa;"

    st.markdown(
        f"""
        <div style="background:#1a1a35; border:1px solid rgba(255,255,255,0.06);
                    border-radius:4px; padding:1rem 1.2rem; margin-bottom:0.6rem;">
            <!-- team names row -->
            <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem;">
                <span style="font-family:'Rajdhani',sans-serif; font-size:1.05rem;
                             letter-spacing:0.04em; {name_a_style}">{team_a}</span>
                <span style="font-family:'Rajdhani',sans-serif; font-size:1.05rem;
                             letter-spacing:0.04em; {name_b_style}">{team_b}</span>
            </div>
            <!-- probability bar -->
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="font-family:'Share Tech Mono',monospace; font-size:0.9rem;
                             color:{accent_a}; min-width:42px;">{pct_a}</span>
                <div style="flex:1; height:8px; background:#2a2a50; border-radius:4px; overflow:hidden;">
                    <div style="width:{pct_a}; height:100%;
                                background:linear-gradient(90deg,{accent_a},{accent_a}99);
                                border-radius:4px; transition:width 0.4s ease;">
                    </div>
                </div>
                <span style="font-family:'Share Tech Mono',monospace; font-size:0.9rem;
                             color:{accent_b}; min-width:42px; text-align:right;">{pct_b}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(label: str, status: str = "ok") -> str:
    """
    Return an HTML badge.
    status: 'ok' (green), 'warn' (orange), 'error' (red), 'info' (blue)
    """
    colors = {
        "ok":    ("#00ff94", "rgba(0,255,148,0.12)"),
        "warn":  ("#ffb347", "rgba(255,179,71,0.12)"),
        "error": ("#ff4655", "rgba(255,70,85,0.12)"),
        "info":  ("#00d4ff", "rgba(0,212,255,0.12)"),
    }
    fg, bg = colors.get(status, colors["info"])
    return (
        f'<span style="background:{bg}; color:{fg}; border:1px solid {fg}33; '
        f'border-radius:2px; font-family:\'Share Tech Mono\',monospace; '
        f'font-size:0.72rem; padding:2px 8px; letter-spacing:0.08em;">'
        f'{label}</span>'
    )


def section_label(text: str) -> None:
    """Small uppercase section label."""
    st.markdown(
        f'<p style="color:#8888aa; font-family:\'Rajdhani\',sans-serif; '
        f'font-size:0.75rem; letter-spacing:0.14em; text-transform:uppercase; '
        f'margin:0 0 0.4rem;">{text}</p>',
        unsafe_allow_html=True,
    )
