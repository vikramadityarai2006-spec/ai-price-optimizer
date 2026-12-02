"""Shared SaaS UI system: Dark/Light themes, headers, workflow stepper, cards, and Plotly styling."""
import html

import streamlit as st

CATEGORY_COLORS = {"Budget": "#14B8A6", "Mid-Range": "#F59E0B", "Premium": "#EC4899"}
CATEGORY_ORDER = ["Budget", "Mid-Range", "Premium"]
PROVIDER_COLORS = {
    "OpenAI": "#38BDF8",
    "Google Gemini": "#14B8A6",
    "Anthropic Claude": "#A78BFA",
    "xAI Grok": "#94A3B8",
}

_BASE_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}
h1 {
    letter-spacing: -0.03em;
    font-weight: 750;
    font-size: 1.9rem !important;
    margin-bottom: .15rem !important;
}
h2 {font-size: 1.25rem !important; font-weight: 650; letter-spacing: -0.015em;}
h3 {font-size: 1.05rem !important; font-weight: 600;}

/* Page header */
.page-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: .75rem;
    padding-bottom: .9rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid rgba(148, 163, 184, .18);
}
.eyebrow {
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .09em;
    text-transform: uppercase;
    color: #14B8A6;
    margin-bottom: .2rem;
}
.hero-sub {
    font-size: .92rem;
    opacity: .76;
    margin-top: .15rem;
    max-width: 780px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    padding: .3rem .75rem;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 600;
    border: 1px solid rgba(20, 184, 166, .35);
    background: rgba(20, 184, 166, .10);
}

/* Workflow stepper */
.stepper {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .55rem;
    margin-bottom: 1.15rem;
}
.step-item {
    border: 1px solid rgba(148, 163, 184, .20);
    border-radius: 10px;
    padding: .5rem .75rem;
    font-size: .80rem;
    background: rgba(148, 163, 184, .04);
    opacity: .72;
}
.step-item.active {
    border-color: #14B8A6;
    background: rgba(20, 184, 166, .12);
    opacity: 1;
    font-weight: 600;
}
.step-item.done {
    border-color: rgba(20, 184, 166, .45);
    opacity: .92;
}
.step-num {
    font-size: .70rem;
    text-transform: uppercase;
    letter-spacing: .06em;
    color: #14B8A6;
    font-weight: 700;
}

/* KPI cards */
.kpi {
    border: 1px solid rgba(148, 163, 184, .20);
    border-top: 3px solid #14B8A6;
    border-radius: 12px;
    padding: .9rem 1.05rem;
    height: 100%;
    background: rgba(148, 163, 184, .05);
    font-variant-numeric: tabular-nums;
}
.kpi .label {
    font-size: .74rem;
    opacity: .72;
    text-transform: uppercase;
    letter-spacing: .06em;
    font-weight: 600;
}
.kpi .value {
    font-size: 1.4rem;
    overflow-wrap: anywhere;
    font-weight: 750;
    line-height: 1.2;
    margin-top: .28rem;
}
.kpi .sub {
    font-size: .78rem;
    opacity: .72;
    margin-top: .28rem;
}

/* Recommendation spotlight */
.rec-card {
    border: 1px solid rgba(20, 184, 166, .45);
    border-left: 5px solid #14B8A6;
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    background: rgba(20, 184, 166, .08);
}
.chip {
    display: inline-block;
    padding: .16rem .65rem;
    border-radius: 999px;
    color: #fff;
    font-size: .76rem;
    font-weight: 650;
}
.sidebar-card {
    border: 1px solid rgba(148, 163, 184, .22);
    border-radius: 10px;
    padding: .7rem .85rem;
    background: rgba(148, 163, 184, .06);
    font-size: .80rem;
    line-height: 1.45;
}
.note {
    border: 1px dashed rgba(148, 163, 184, .35);
    border-radius: 10px;
    padding: .7rem .95rem;
    font-size: .86rem;
    background: rgba(148, 163, 184, .04);
}
@media (max-width: 768px) {
    .stepper {grid-template-columns: repeat(2, minmax(0, 1fr));}
    .kpi .value {font-size: 1.18rem;}
}
</style>
"""

_LIGHT_OVERRIDE_CSS = """
<style>
[data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"] {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
}
.kpi {
    border-color: rgba(15, 23, 42, .12);
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
}
.step-item {background: #FFFFFF; border-color: rgba(15, 23, 42, .12);}
.step-item.active {background: rgba(20, 184, 166, .10);}
.sidebar-card {background: #FFFFFF; border-color: rgba(15, 23, 42, .12);}
.rec-card {background: rgba(20, 184, 166, .08);}
</style>
"""


def setup_page(title: str, icon: str = "⚡") -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(
        page_title=f"{title} · AI Price Optimizer",
        page_icon=icon,
        layout="wide",
    )
    st.markdown(_BASE_CSS, unsafe_allow_html=True)
    if st.session_state.get("ui_theme", "Dark") == "Light":
        st.markdown(_LIGHT_OVERRIDE_CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a structured SaaS page header with optional right-side status pill."""
    badge_html = (
        f'<div class="status-pill">{html.escape(badge)}</div>'
        if badge
        else ""
    )
    st.markdown(
        f'<div class="page-hero">'
        f'<div>'
        f'<div class="eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1 style="margin:0;">{html.escape(title)}</h1>'
        f'<div class="hero-sub">{html.escape(subtitle)}</div>'
        f'</div>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def workflow_stepper(active_step: int) -> None:
    """Render a 4-step progress strip across the connected workflow pages."""
    steps = [
        (1, "File Analysis", "Tokens & cost"),
        (2, "Recommendation", "Weighted fit"),
        (3, "Comparison", "8-metric radar"),
        (4, "Budget Optimizer", "LP allocation"),
    ]
    items_html = []
    for num, name, desc in steps:
        cls = "step-item active" if num == active_step else ("step-item done" if num < active_step else "step-item")
        items_html.append(
            f'<div class="{cls}">'
            f'<div class="step-num">Step {num}</div>'
            f'<div>{html.escape(name)} · <span style="opacity:.7;">{html.escape(desc)}</span></div>'
            f'</div>'
        )
    st.markdown(f'<div class="stepper">{"".join(items_html)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    sub_html = f'<div class="sub">{html.escape(str(sub))}</div>' if sub else ""
    return f'<div class="kpi"><div class="label">{safe_label}</div><div class="value">{safe_value}</div>{sub_html}</div>'


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def chip(category: str) -> str:
    safe_cat = html.escape(str(category))
    color = CATEGORY_COLORS.get(category, "#64748B")
    return f'<span class="chip" style="background:{color}">{safe_cat}</span>'


def _on_sidebar_theme_change() -> None:
    st.session_state["ui_theme"] = "Light" if st.session_state.get("sidebar_theme_toggle") else "Dark"


def sidebar_status(df) -> None:
    """Render a clean sidebar brand summary, quick theme toggle, and active workload card."""
    origin = st.session_state.get("data_origin", "Bundled CSV")
    ctx = st.session_state.get("analysis_context")

    with st.sidebar:
        st.markdown("### ⚡ AI Price Optimizer")
        st.caption(f"{len(df)} verified models · {df['Provider'].nunique()} providers")

        if ctx:
            budget_line = (
                f"<br>Budget: <b>${float(ctx['monthly_budget']):,.2f}/mo</b> · "
                f"{int(ctx.get('monthly_requests', 1)):,} req"
                if ctx.get("monthly_budget")
                else ""
            )
            st.markdown(
                f'<div class="sidebar-card">'
                f'<div class="eyebrow" style="margin-bottom:.15rem;">Active Workload</div>'
                f'<b>{html.escape(str(ctx.get("source_label", "Custom")))}</b><br>'
                f'Task: {html.escape(str(ctx.get("task", "Summarization")))}<br>'
                f'{int(ctx.get("input_tokens", 0)):,} in / {int(ctx.get("output_tokens", 0)):,} out'
                f'{budget_line}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sidebar-card">'
                '<div class="eyebrow" style="margin-bottom:.15rem;">Active Workload</div>'
                'No workload loaded yet. Upload a file or enter manual tokens in <b>File Analysis</b>.'
                '</div>',
                unsafe_allow_html=True,
            )

        st.write("")
        st.session_state["sidebar_theme_toggle"] = st.session_state.get("ui_theme", "Dark") == "Light"
        st.toggle("Light mode", key="sidebar_theme_toggle", on_change=_on_sidebar_theme_change)

        st.caption(f"Source: {origin}")


def style_plot(fig, height: int = 420):
    """Consistent transparent Plotly layout with clean horizontal legend."""
    is_light = st.session_state.get("ui_theme", "Dark") == "Light"
    font_color = "#0F172A" if is_light else "#E2E8F0"
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=54, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=font_color),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.16)", zerolinecolor="rgba(148,163,184,.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.16)", zerolinecolor="rgba(148,163,184,.25)")
    return fig


def safe_page_link(page: str, label: str, icon: str = "") -> None:
    """Render st.page_link when registered in st.navigation; fall back cleanly in standalone tests."""
    from streamlit.errors import StreamlitPageNotFoundError

    try:
        st.page_link(page, label=label, icon=icon or None)
    except StreamlitPageNotFoundError:
        prefix = f"{icon} " if icon else ""
        st.markdown(f"**{prefix}{label}**")
