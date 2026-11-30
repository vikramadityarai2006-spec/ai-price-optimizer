"""Shared UI styling, Dark/Light theme support, KPI cards, and Plotly helpers."""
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
.block-container {padding-top: 1.8rem; max-width: 1280px;}
h1 {letter-spacing: -0.025em; font-weight: 700; font-size: 1.95rem !important;}
h2 {font-size: 1.35rem !important; font-weight: 600;}
h3 {font-size: 1.1rem !important; font-weight: 600;}
.kpi {border: 1px solid rgba(148, 163, 184, .22); border-left: 4px solid #14B8A6;
      border-radius: 10px; padding: .85rem 1rem; height: 100%;
      background: rgba(148, 163, 184, .05);}
.kpi .label {font-size: .80rem; opacity: .75; text-transform: uppercase; letter-spacing: .03em;}
.kpi .value {font-size: 1.35rem; overflow-wrap: anywhere; font-weight: 700; line-height: 1.25; margin-top: .2rem;}
.kpi .sub {font-size: .78rem; opacity: .70; margin-top: .25rem;}
.rec-card {border: 1px solid rgba(20, 184, 166, .45); border-left: 5px solid #14B8A6;
           border-radius: 12px; padding: 1.1rem 1.25rem; background: rgba(20, 184, 166, .07);}
.chip {display:inline-block; padding: .15rem .65rem; border-radius: 999px; color:#fff;
       font-size:.78rem; font-weight:600;}
.note {border: 1px dashed rgba(148, 163, 184, .35); border-radius: 10px; padding:.7rem .95rem;
       font-size:.88rem; background: rgba(148, 163, 184, .04);}
@media (max-width: 640px) {.kpi .value {font-size: 1.15rem;}}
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
.kpi {border-color: rgba(15, 23, 42, .12); background: #FFFFFF;}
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


def sidebar_status(df) -> None:
    """Compact status block shown in the sidebar of every page."""
    origin = st.session_state.get("data_origin", "Bundled CSV (data/ai_models.csv)")
    ctx = st.session_state.get("analysis_context")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Catalog:** {len(df)} models · {df['Provider'].nunique()} providers")
    st.sidebar.caption(f"**Pricing source:** {origin}")
    if ctx:
        st.sidebar.caption(
            f"**Active workload:** {ctx.get('source_label', 'Custom')}  \n"
            f"Task: {ctx.get('task', 'Summarization')} · "
            f"{int(ctx.get('input_tokens', 0)):,} in / {int(ctx.get('output_tokens', 0)):,} out"
        )
        if ctx.get("monthly_budget"):
            st.sidebar.caption(
                f"Budget: ${float(ctx['monthly_budget']):,.2f}/mo · "
                f"{int(ctx.get('monthly_requests', 1)):,} req/mo"
            )
    else:
        st.sidebar.caption("**Active workload:** Not set yet")


def style_plot(fig, height: int = 420):
    """Consistent transparent Plotly layout following the active Dark/Light theme."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.18)")
    return fig


def safe_page_link(page: str, label: str, icon: str = "") -> None:
    """Render st.page_link when registered in st.navigation; fall back cleanly in standalone tests."""
    from streamlit.errors import StreamlitPageNotFoundError

    try:
        st.page_link(page, label=label, icon=icon or None)
    except StreamlitPageNotFoundError:
        prefix = f"{icon} " if icon else ""
        st.markdown(f"**{prefix}{label}**")
