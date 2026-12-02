"""Page 1 - Dashboard: Executive command center, price explorer, and quick workflow launchpad."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.calculations import add_estimated_cost, format_tokens, format_usd
from utils.data_loader import (
    clear_analysis_context,
    get_analysis_context,
    get_benchmarks,
    get_data,
    get_merged_catalog,
)
from utils.ui import (
    CATEGORY_COLORS,
    PROVIDER_COLORS,
    chip,
    kpi_row,
    page_header,
    safe_page_link,
    setup_page,
    sidebar_status,
    style_plot,
)

setup_page("Dashboard", "📊")
df = get_data()
bench_df = get_benchmarks()
catalog = get_merged_catalog(df, bench_df)
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

ctx = get_analysis_context()
badge_text = (
    f"Workload: {ctx.get('source_label', 'Custom')} ({ctx['task']})"
    if ctx
    else "Ready · Select a workflow below"
)
page_header(
    eyebrow="Platform Overview",
    title="AI Price Optimizer",
    subtitle="Analyze uploaded files, estimate token costs, recommend optimal AI models, benchmark performance, and optimize monthly expenditure.",
    badge=badge_text,
)

ref_in = int(ctx["input_tokens"]) if ctx else 1_000_000
ref_out = int(ctx["output_tokens"]) if ctx else 250_000
scored = add_estimated_cost(catalog, ref_in, ref_out).sort_values("Estimated_Cost_USD")

cheapest_row = scored.iloc[0]
priciest_row = scored.iloc[-1]
avg_cost = float(scored["Estimated_Cost_USD"].mean())
max_savings = float(priciest_row["Estimated_Cost_USD"] - cheapest_row["Estimated_Cost_USD"])

kpi_row([
    ("Available AI models", str(len(df)), f"{df['Provider'].nunique()} providers verified"),
    (
        "Cheapest model",
        str(cheapest_row["Model_Name"]),
        f"{format_usd(float(cheapest_row['Estimated_Cost_USD']))} · {format_tokens(ref_in)} in / {format_tokens(ref_out)} out",
    ),
    ("Average workload cost", format_usd(avg_cost), "across active catalog"),
    ("Max potential savings", format_usd(max_savings), f"vs {priciest_row['Model_Name']}"),
])

if ctx:
    b_col1, b_col2 = st.columns([6, 1])
    b_col1.info(
        f"**Active workflow:** {ctx.get('source_label', 'Custom')} · Task: **{ctx['task']}** · "
        f"**{int(ctx['input_tokens']):,}** in / **{int(ctx['output_tokens']):,}** out · "
        f"Budget: **${float(ctx.get('monthly_budget', 100.0)):,.2f}/mo**"
    )
    if b_col2.button("Reset workload", width="stretch"):
        clear_analysis_context()
        st.rerun()

st.write("")
left_col, right_col = st.columns([5, 7], gap="large")

with left_col:
    st.subheader("Workflow launchpad")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        with st.container(border=True):
            safe_page_link("pages/2_File_Analysis.py", label="1. File Analysis", icon="📄")
            st.caption("Upload PDF, DOCX, XLSX, CSV, TXT, JSON, or code to estimate tokens & costs.")
    with r1c2:
        with st.container(border=True):
            safe_page_link("pages/3_Smart_Recommendation.py", label="2. Recommendation", icon="⭐")
            st.caption("Weighted scoring on Quality, Cost Efficiency, Speed & Task Suitability.")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        with st.container(border=True):
            safe_page_link("pages/4_Model_Comparison.py", label="3. Comparison", icon="⚖️")
            st.caption("8-metric benchmark radar, K-Means clusters & optional Live API check.")
    with r2c2:
        with st.container(border=True):
            safe_page_link("pages/5_Budget_Optimizer.py", label="4. Budget Optimizer", icon="🎯")
            st.caption("Monthly spend forecast & Linear Programming task routing.")

    with st.container(border=True):
        st.markdown("**K-Means price tier distribution**")
        tier_counts = catalog["Price_Tier"].value_counts().to_dict()
        chips_html = " &nbsp; ".join(
            f"{chip(t)} <b>{tier_counts.get(t, 0)}</b>"
            for t in ("Budget", "Mid-Range", "Premium")
        )
        st.markdown(chips_html, unsafe_allow_html=True)
        st.caption("Grouped dynamically via StandardScaler + KMeans (n=3) on token pricing.")

with right_col:
    st.subheader("Pricing landscape explorer")
    tab_cost, tab_map, tab_prov = st.tabs([
        "Workload cost ranking",
        "Input vs output price map",
        "Provider averages",
    ])
    with tab_cost:
        fig_w = px.bar(
            scored,
            x="Estimated_Cost_USD",
            y="Model_Name",
            color="Provider",
            orientation="h",
            color_discrete_map=PROVIDER_COLORS,
            title=f"Estimated cost for {format_tokens(ref_in)} input + {format_tokens(ref_out)} output",
            labels={"Estimated_Cost_USD": "Estimated cost (USD)", "Model_Name": ""},
            hover_data={"Display_Tier": True, "Estimated_Cost_USD": ":.6f"},
        )
        fig_w.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(style_plot(fig_w, 390), width="stretch")

    with tab_map:
        fig_sc = px.scatter(
            catalog,
            x=IN,
            y=OUT,
            color="Price_Tier",
            size="Accuracy_Score",
            hover_name="Model_Name",
            color_discrete_map=CATEGORY_COLORS,
            title="Input vs output price (bubble size = accuracy score)",
            labels={IN: "Input $/1M", OUT: "Output $/1M", "Price_Tier": "Tier"},
            hover_data={"Provider": True, "Context_Window_Tokens": True},
        )
        st.plotly_chart(style_plot(fig_sc, 390), width="stretch")

    with tab_prov:
        prov_avg = catalog.groupby("Provider", as_index=False)[[IN, OUT]].mean().melt(
            id_vars="Provider", var_name="Token Type", value_name="Avg Price ($/1M)"
        )
        prov_avg["Token Type"] = prov_avg["Token Type"].map({IN: "Input $/1M", OUT: "Output $/1M"})
        fig_p = px.bar(
            prov_avg,
            x="Provider",
            y="Avg Price ($/1M)",
            color="Token Type",
            barmode="group",
            title="Average price per 1M tokens by provider",
            color_discrete_sequence=["#38BDF8", "#14B8A6"],
        )
        st.plotly_chart(style_plot(fig_p, 390), width="stretch")

st.write("")
tab_cat, tab_hist = st.tabs(["Verified model catalog", "Recent comparisons"])
with tab_cat:
    show_cols = [
        "Provider",
        "Model_Name",
        "Display_Tier",
        IN,
        OUT,
        "Context_Window_Tokens",
        "Supported_Inputs",
        "Last_Updated",
        "Pricing_Source",
    ]
    st.dataframe(
        catalog[show_cols],
        hide_index=True,
        width="stretch",
        column_config={
            "Model_Name": "Model",
            "Display_Tier": "K-Means tier",
            IN: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
            OUT: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
            "Context_Window_Tokens": st.column_config.NumberColumn("Context window", format="%d"),
            "Supported_Inputs": "Inputs",
            "Last_Updated": "Verified date",
            "Pricing_Source": "Official source",
        },
    )

with tab_hist:
    recent = st.session_state.get("recent_comparisons", [])
    if recent:
        st.dataframe(pd.DataFrame(recent), hide_index=True, width="stretch")
    else:
        st.caption("No file comparisons recorded in this session yet. Analyze a file or sample to populate history.")
