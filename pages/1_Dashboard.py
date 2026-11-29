"""Page 1 - Dashboard: verified model catalog, active workload summary, and price overview."""
import io

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.calculations import format_tokens, format_usd
from utils.data_loader import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    clean_dataframe,
    get_analysis_context,
    get_data,
    reset_data,
    set_data,
)
from utils.ui import PROVIDER_COLORS, kpi_row, safe_page_link, setup_page, sidebar_status, style_plot

setup_page("Dashboard", "📊")
flash = st.session_state.pop("flash", None)
df = get_data()
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

st.title("AI Model File Analysis & Token Cost Comparison")
st.caption(
    "Upload files locally, estimate token consumption, compare verified AI model pricing, "
    "and get transparent model recommendations — with zero external API calls."
)
if flash:
    st.success(flash)


def _cheapest(col: str) -> tuple[str, str]:
    low = df[col].min()
    names = df.loc[df[col] == low, "Model_Name"].tolist()
    tie = f" · tied with {len(names) - 1} more" if len(names) > 1 else ""
    return names[0], format_usd(low) + tie


c_in, p_in = _cheapest(IN)
c_out, p_out = _cheapest(OUT)
kpi_row([
    ("Verified models", str(len(df)), f"{df['Provider'].nunique()} providers"),
    ("Cheapest input", c_in, f"{p_in} per 1M tokens"),
    ("Cheapest output", c_out, f"{p_out} per 1M tokens"),
    ("Avg input / output", f"{format_usd(df[IN].mean())} / {format_usd(df[OUT].mean())}", "per 1M tokens"),
])

st.write("")
ctx = get_analysis_context()
if ctx:
    st.info(
        f"**Active workload:** {ctx.get('source_label', 'Custom')} · Task: **{ctx['task']}** · "
        f"Preferred model: **{ctx['preferred_model']}** · "
        f"**{int(ctx['input_tokens']):,}** input / **{int(ctx['output_tokens']):,}** output tokens."
    )

st.subheader("Workflow")
c1, c2, c3, c4 = st.columns(4)
with c1:
    safe_page_link("pages/2_File_Analysis.py", label="1. File Analysis", icon="📄")
    st.caption("Upload files or enter tokens manually, pick a task and preferred model.")
with c2:
    safe_page_link("pages/3_Model_Comparison.py", label="2. Model Comparison", icon="🔍")
    st.caption("Compare input, output, and total estimated cost across all models.")
with c3:
    safe_page_link("pages/4_Model_Recommendation.py", label="3. Model Recommendation", icon="⭐")
    st.caption("Lowest Cost, Balanced, or Best Capability with context checks.")
with c4:
    safe_page_link("pages/5_Analytics.py", label="4. Analytics", icon="🧩")
    st.caption("K-Means price groups (Practical 2) and LP budget planner (Practical 8).")

st.write("")
left, right = st.columns(2)
for col, price_col, title in (
    (left, IN, "Input token price (USD per 1M)"),
    (right, OUT, "Output token price (USD per 1M)"),
):
    d = df.sort_values(price_col)
    fig = px.bar(
        d,
        x=price_col,
        y="Model_Name",
        color="Provider",
        orientation="h",
        color_discrete_map=PROVIDER_COLORS,
        title=title,
        labels={price_col: "USD per 1M tokens", "Model_Name": ""},
        hover_data={"Provider": True, price_col: ":.2f"},
    )
    fig.update_yaxes(categoryorder="total ascending")
    col.plotly_chart(style_plot(fig, 440), use_container_width=True)

st.subheader("Verified model catalog & pricing sources")
catalog_view = df.copy()
if "Context_Window_Tokens" in catalog_view.columns:
    catalog_view["Context"] = catalog_view["Context_Window_Tokens"].apply(
        lambda v: format_tokens(v) if pd.notna(v) else "Unspecified"
    )
else:
    catalog_view["Context"] = "Unspecified"

st.dataframe(
    catalog_view[[
        "Provider", "Model_Name", IN, OUT, "Context",
        "Supported_Inputs", "Last_Updated", "Price_Status", "Pricing_Source",
    ]],
    hide_index=True,
    column_config={
        "Model_Name": "Model",
        IN: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
        OUT: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
        "Supported_Inputs": "Supported inputs",
        "Last_Updated": "Verified date",
        "Price_Status": "Status",
        "Pricing_Source": "Official source",
    },
)

with st.expander("Manage or export pricing CSV"):
    b1, b2 = st.columns(2)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    b1.download_button(
        "Download active pricing CSV",
        buf.getvalue(),
        "ai_models_verified.csv",
        "text/csv",
    )
    if b2.button("Reset to bundled verified CSV"):
        reset_data()
        st.session_state["flash"] = "Dataset reset to bundled verified CSV."
        st.rerun()

    st.caption(
        f"Upload a custom CSV (required columns: {', '.join(REQUIRED_COLUMNS)}; "
        f"optional: {', '.join(OPTIONAL_COLUMNS)})."
    )
    uploaded_csv = st.file_uploader("Upload custom pricing CSV", type=["csv"], key="dash_csv_up")
    if uploaded_csv is not None:
        try:
            raw_csv = pd.read_csv(uploaded_csv)
            cleaned_csv, notes = clean_dataframe(raw_csv)
            if st.button("Apply uploaded pricing CSV", type="primary"):
                set_data(cleaned_csv, f"Uploaded: {uploaded_csv.name}")
                st.session_state["flash"] = f"Loaded {len(cleaned_csv)} models. " + " ".join(notes)
                st.rerun()
        except Exception as exc:
            st.error(f"Invalid pricing CSV: {exc}")
