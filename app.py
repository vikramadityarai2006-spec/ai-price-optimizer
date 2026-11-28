"""AI Model Price Comparison & Token Cost Optimization System - home page.

Run with:  streamlit run app.py
"""
import streamlit as st

from utils.data_loader import get_data
from utils.ui import kpi_row, setup_page, sidebar_status


def home() -> None:
    setup_page("Home", "💸")
    df = get_data()
    sidebar_status(df)
    _render_home(df)


def _render_home(df) -> None:
    st.title("AI Model Price Comparison & Token Cost Optimization")
    st.write(
        "Compare API token prices across OpenAI, Google Gemini, Anthropic Claude and xAI Grok, "
        "estimate what a workload will cost, and find the cheapest way to buy the tokens you need."
    )

    kpi_row([
        ("Models in dataset", f"{len(df)}", "from the active CSV"),
        ("Providers", f"{df['Provider'].nunique()}", ", ".join(sorted(df['Provider'].unique()))),
        ("Techniques used", "2", "K-Means clustering · Linear Programming"),
    ])

    st.write("")
    st.subheader("Where to go")
    c1, c2 = st.columns(2)
    with c1:
        st.page_link("pages/1_Dashboard.py", label="Dashboard", icon="📊")
        st.caption("Totals, cheapest models and price charts.")
        st.page_link("pages/2_Model_Comparison.py", label="Model comparison", icon="🔍")
        st.caption("Search, filter and compare models side by side.")
        st.page_link("pages/3_Token_Calculator.py", label="Token cost calculator", icon="🧮")
        st.caption("Input cost + output cost = total cost.")
    with c2:
        st.page_link("pages/4_KMeans_Analysis.py", label="K-Means analysis", icon="🧩")
        st.caption("Groups models into Budget, Mid-Range and Premium.")
        st.page_link("pages/5_Cost_Optimization.py", label="Cost optimization", icon="🎯")
        st.caption("Linear Programming finds the cheapest token allocation.")
        st.page_link("pages/6_Data_Management.py", label="Data management", icon="🗂️")
        st.caption("Upload, validate, edit and download pricing data.")

    st.write("")
    st.markdown(
        '<div class="note"><b>About the prices.</b> Each row has a <code>Price_Status</code>: '
        '<i>Official</i> means read from a provider pricing page; <i>Press-reported</i> means taken from '
        'news coverage of the provider’s announcement. AI prices change often and some are '
        'introductory, so check the provider page in the <code>Pricing_Source</code> column before '
        'making real decisions. The <code>Maximum_*_Tokens</code> columns are <b>demonstration monthly '
        'capacity limits</b> used by the optimizer, not official provider quotas.</div>',
        unsafe_allow_html=True,
    )


# Sidebar navigation: explicit titles so the first entry reads "Home" (not "app").
navigation = st.navigation([
    st.Page(home, title="Home", icon="💸", default=True),
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon="📊"),
    st.Page("pages/2_Model_Comparison.py", title="Model Comparison", icon="🔍"),
    st.Page("pages/3_Token_Calculator.py", title="Token Calculator", icon="🧮"),
    st.Page("pages/4_KMeans_Analysis.py", title="K-Means Analysis", icon="🧩"),
    st.Page("pages/5_Cost_Optimization.py", title="Cost Optimization", icon="🎯"),
    st.Page("pages/6_Data_Management.py", title="Data Management", icon="🗂️"),
])
navigation.run()
