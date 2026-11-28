"""Shared look-and-feel: page setup, CSS, colours and small HTML helpers.

CSS only uses neutral translucent colours and 'inherit', so it works in both
Streamlit's light and dark themes (switch via the app menu > Settings > Theme).
"""
import streamlit as st

CATEGORY_COLORS = {"Budget": "#1B998B", "Mid-Range": "#E0A100", "Premium": "#B83280"}
CATEGORY_ORDER = ["Budget", "Mid-Range", "Premium"]
PROVIDER_COLORS = {
    "OpenAI": "#4C78A8",
    "Google Gemini": "#9C755F",
    "Anthropic Claude": "#6A5ACD",
    "xAI Grok": "#5B6472",
}

_CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
h1 {letter-spacing: -0.02em; font-weight: 700;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-left: 4px solid #0F766E;
      border-radius: 8px; padding: .8rem 1rem; height: 100%;}
.kpi .label {font-size: .82rem; opacity: .7;}
.kpi .value {font-size: 1.4rem; overflow-wrap: anywhere; font-weight: 700; line-height: 1.25; margin-top: .1rem;}
.kpi .sub {font-size: .78rem; opacity: .65; margin-top: .15rem;}
.chip {display:inline-block; padding: .1rem .65rem; border-radius: 999px; color:#fff;
       font-size:.8rem; font-weight:600;}
.note {border: 1px dashed rgba(128,128,128,.45); border-radius: 8px; padding:.6rem .9rem;
       font-size:.88rem; opacity:.9;}
@media (max-width: 640px) {.kpi .value {font-size: 1.2rem;}}
</style>
"""


def setup_page(title: str, icon: str = "📊") -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"{title} · AI Price Optimizer", page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    """Return HTML for one metric card."""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def chip(category: str) -> str:
    return f'<span class="chip" style="background:{CATEGORY_COLORS.get(category, "#666")}">{category}</span>'


def sidebar_status(df) -> None:
    """Small data-status block shown in the sidebar of every page."""
    origin = st.session_state.get("data_origin", "Bundled CSV (data/ai_models.csv)")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Dataset:** {len(df)} models · {df['Provider'].nunique()} providers")
    st.sidebar.caption(f"**Source:** {origin}")
    st.sidebar.caption("All prices in USD per 1M tokens.")


def style_plot(fig, height: int = 420):
    """Common Plotly layout (transparent so it follows the Streamlit theme)."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend_title_text="")
    fig.update_xaxes(gridcolor="rgba(128,128,128,.2)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.2)")
    return fig
