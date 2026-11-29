"""Shared look-and-feel: page setup, CSS, colours and small HTML helpers.

Designed for a clean light-mode academic UI while keeping neutral translucent
borders so custom theme switches remain readable.
"""
import html

import streamlit as st

CATEGORY_COLORS = {"Budget": "#1B998B", "Mid-Range": "#E0A100", "Premium": "#B83280"}
CATEGORY_ORDER = ["Budget", "Mid-Range", "Premium"]
PROVIDER_COLORS = {
    "OpenAI": "#4C78A8",
    "Google Gemini": "#0F766E",
    "Anthropic Claude": "#6A5ACD",
    "xAI Grok": "#5B6472",
}

_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1240px;}
h1 {letter-spacing: -0.02em; font-weight: 700;}
.kpi {border: 1px solid rgba(15, 23, 42, .12); border-left: 4px solid #0F766E;
      border-radius: 8px; padding: .8rem 1rem; height: 100%;
      background: rgba(15, 118, 110, .02);}
.kpi .label {font-size: .82rem; opacity: .75;}
.kpi .value {font-size: 1.35rem; overflow-wrap: anywhere; font-weight: 700; line-height: 1.25; margin-top: .15rem;}
.kpi .sub {font-size: .78rem; opacity: .7; margin-top: .2rem;}
.chip {display:inline-block; padding: .15rem .65rem; border-radius: 999px; color:#fff;
       font-size:.8rem; font-weight:600;}
.badge {display:inline-block; padding: .12rem .55rem; border-radius: 6px;
        font-size:.78rem; font-weight:600; border: 1px solid rgba(15, 23, 42, .15);}
.note {border: 1px dashed rgba(15, 23, 42, .25); border-radius: 8px; padding:.65rem .9rem;
       font-size:.88rem; background: rgba(15, 23, 42, .02);}
@media (max-width: 640px) {.kpi .value {font-size: 1.15rem;}}
</style>
"""


def setup_page(title: str, icon: str = "📊") -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(
        page_title=f"{title} · AI Model File Analysis & Cost Comparison",
        page_icon=icon,
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    """Return HTML for one metric card (safely escaped)."""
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
    color = CATEGORY_COLORS.get(category, "#666")
    return f'<span class="chip" style="background:{color}">{safe_cat}</span>'


def sidebar_status(df) -> None:
    """Compact dataset & active-workload summary shown in the sidebar of every page."""
    origin = st.session_state.get("data_origin", "Bundled CSV (data/ai_models.csv)")
    ctx = st.session_state.get("analysis_context")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Catalog:** {len(df)} models · {df['Provider'].nunique()} providers")
    st.sidebar.caption(f"**Source:** {origin}")
    if ctx:
        st.sidebar.caption(
            f"**Active workload:** {ctx.get('source_label', 'Custom')} · "
            f"{ctx.get('task', 'General')} · "
            f"{int(ctx.get('input_tokens', 0)):,} in / {int(ctx.get('output_tokens', 0)):,} out"
        )
    else:
        st.sidebar.caption("**Active workload:** None (upload a file or enter tokens)")
    st.sidebar.caption("All prices in USD per 1M tokens.")


def style_plot(fig, height: int = 420):
    """Common Plotly layout with clean light-mode gridlines."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
    return fig


def safe_page_link(page: str, label: str, icon: str = "") -> None:
    """Render st.page_link when registered in st.navigation; fall back cleanly in standalone tests."""
    from streamlit.errors import StreamlitPageNotFoundError

    try:
        st.page_link(page, label=label, icon=icon or None)
    except StreamlitPageNotFoundError:
        prefix = f"{icon} " if icon else ""
        st.markdown(f"**{prefix}{label}**")
