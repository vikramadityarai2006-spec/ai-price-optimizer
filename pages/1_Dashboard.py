"""Page 1 - Dashboard: KPI summary, pricing overview, recent activity, and quick access."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.calculations import add_estimated_cost, format_tokens, format_usd
from utils.data_loader import get_analysis_context, get_benchmarks, get_data, get_merged_catalog
from utils.ui import PROVIDER_COLORS, kpi_row, safe_page_link, setup_page, sidebar_status, style_plot

setup_page("Dashboard", "📊")
df = get_data()
bench_df = get_benchmarks()
catalog = get_merged_catalog(df, bench_df)
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

st.title("AI Price Optimizer")
st.caption(
    "Analyze files, estimate token consumption, recommend optimal AI models, "
    "benchmark performance, and optimize monthly expenditure."
)

# Reference 1M input / 250K output workload for headline savings metric when no file is active
ctx = get_analysis_context()
ref_in = int(ctx["input_tokens"]) if ctx else 1_000_000
ref_out = int(ctx["output_tokens"]) if ctx else 250_000
scored = add_estimated_cost(catalog, ref_in, ref_out).sort_values("Estimated_Cost_USD")

cheapest_row = scored.iloc[0]
priciest_row = scored.iloc[-1]
avg_cost = float(scored["Estimated_Cost_USD"].mean())
max_savings = float(priciest_row["Estimated_Cost_USD"] - cheapest_row["Estimated_Cost_USD"])

kpi_row([
    ("Available AI models", str(len(df)), f"{df['Provider'].nunique()} providers"),
    (
        "Cheapest model",
        str(cheapest_row["Model_Name"]),
        f"{format_usd(float(cheapest_row['Estimated_Cost_USD']))} for {format_tokens(ref_in)} in / {format_tokens(ref_out)} out",
    ),
    ("Average model cost", format_usd(avg_cost), "across active catalog"),
    (
        "Potential savings",
        format_usd(max_savings),
        f"vs priciest ({priciest_row['Model_Name']})",
    ),
])

st.write("")
if ctx:
    st.info(
        f"**Active workflow:** {ctx.get('source_label', 'Custom')} · Task: **{ctx['task']}** · "
        f"**{int(ctx['input_tokens']):,}** input / **{int(ctx['output_tokens']):,}** output tokens · "
        f"Budget: **${float(ctx.get('monthly_budget', 100.0)):,.2f}/mo**"
    )

st.subheader("Platform modules")
m1, m2, m3, m4 = st.columns(4)
with m1:
    safe_page_link("pages/2_File_Analysis.py", label="1. File Analysis", icon="📄")
    st.caption("Upload PDF, DOCX, XLSX, CSV, TXT, JSON, or code to estimate tokens & costs.")
with m2:
    safe_page_link("pages/3_Smart_Recommendation.py", label="2. Smart Recommendation", icon="⭐")
    st.caption("Weighted scoring across Quality, Cost Efficiency, Speed & Suitability.")
with m3:
    safe_page_link("pages/4_Model_Comparison.py", label="3. Model Comparison", icon="⚖️")
    st.caption("8-metric benchmark charts, radar plots, K-Means tiers & optional Live API test.")
with m4:
    safe_page_link("pages/5_Budget_Optimizer.py", label="4. Budget Optimizer", icon="🎯")
    st.caption("Monthly spend forecast & Linear Programming request allocation.")

st.write("")
left, right = st.columns(2)
with left:
    fig_in = px.bar(
        catalog.sort_values(IN),
        x=IN,
        y="Model_Name",
        color="Provider",
        orientation="h",
        color_discrete_map=PROVIDER_COLORS,
        title="Input price per 1M tokens (USD)",
        labels={IN: "USD per 1M input tokens", "Model_Name": ""},
        hover_data={"Provider": True, "Display_Tier": True, IN: ":.2f"},
    )
    fig_in.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(style_plot(fig_in, 430), use_container_width=True)

with right:
    fig_out = px.bar(
        catalog.sort_values(OUT),
        x=OUT,
        y="Model_Name",
        color="Provider",
        orientation="h",
        color_discrete_map=PROVIDER_COLORS,
        title="Output price per 1M tokens (USD)",
        labels={OUT: "USD per 1M output tokens", "Model_Name": ""},
        hover_data={"Provider": True, "Display_Tier": True, OUT: ":.2f"},
    )
    fig_out.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(style_plot(fig_out, 430), use_container_width=True)

recent = st.session_state.get("recent_comparisons", [])
if recent:
    st.subheader("Recent comparisons")
    st.dataframe(pd.DataFrame(recent), hide_index=True)

with st.expander("Centralized pricing & K-Means tier summary"):
    show_cols = [
        "Provider",
        "Model_Name",
        "Display_Tier",
        IN,
        OUT,
        "Context_Window_Tokens",
        "Last_Updated",
        "Pricing_Source",
    ]
    st.dataframe(
        catalog[show_cols],
        hide_index=True,
        column_config={
            "Model_Name": "Model",
            "Display_Tier": "K-Means tier",
            IN: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
            OUT: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
            "Context_Window_Tokens": st.column_config.NumberColumn("Context window", format="%d"),
            "Last_Updated": "Verified date",
            "Pricing_Source": "Official source",
        },
    )
