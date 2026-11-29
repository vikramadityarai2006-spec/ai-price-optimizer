"""Page 3 - Model Comparison: compare estimated token costs across all verified AI models."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.tasks import TASK_NAMES, estimate_output_tokens, get_task
from utils.calculations import TOKENS_PER_UNIT, format_tokens, format_usd
from utils.data_loader import get_analysis_context, get_data, set_analysis_context
from utils.ui import PROVIDER_COLORS, kpi_row, setup_page, sidebar_status, style_plot

setup_page("Model Comparison", "🔍")
df = get_data()
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

st.title("Model cost comparison")
st.caption(
    "Formula: Input Cost = (Input Tokens / 1M) × Input Price · "
    "Output Cost = (Output Tokens / 1M) × Output Price · Total = Input + Output."
)

ctx = get_analysis_context()
models_list = df["Model_Name"].tolist()

if not ctx:
    st.info(
        "No active file uploaded yet. Upload a file on **File Analysis**, or enter manual tokens below."
    )
    c1, c2, c3, c4 = st.columns(4)
    task_name = c1.selectbox("Task", TASK_NAMES)
    preferred_model = c2.selectbox("Preferred model", models_list)
    m_in = int(c3.number_input("Input tokens", min_value=0, value=100_000, step=10_000))
    m_out = int(
        c4.number_input(
            "Output tokens",
            min_value=0,
            value=estimate_output_tokens(task_name, m_in),
            step=1_000,
        )
    )
    providers = sorted(df["Provider"].unique().tolist())
    active_ctx = {
        "mode": "manual",
        "source_label": "Manual entry (Model Comparison)",
        "task": task_name,
        "preferred_model": preferred_model,
        "input_tokens": m_in,
        "output_tokens": m_out,
        "input_tokens_by_provider": {p: m_in for p in providers},
        "input_methods_by_provider": {p: "Manual entry" for p in providers},
        "has_scanned_pages": False,
    }
    if st.button("Save as active workload"):
        set_analysis_context(active_ctx)
        st.rerun()
else:
    active_ctx = dict(ctx)
    pref_idx = (
        models_list.index(active_ctx["preferred_model"])
        if active_ctx.get("preferred_model") in models_list
        else 0
    )
    c1, c2, c3 = st.columns([2, 1, 1])
    preferred_model = c1.selectbox("Preferred AI model", models_list, index=pref_idx)
    new_out = int(
        c2.number_input(
            "Output tokens (editable)",
            min_value=0,
            value=int(active_ctx["output_tokens"]),
            step=100,
        )
    )
    c3.metric("Active source", active_ctx.get("source_label", "File"), active_ctx["task"])
    if preferred_model != active_ctx.get("preferred_model") or new_out != active_ctx["output_tokens"]:
        pref_prov = str(df.loc[df["Model_Name"] == preferred_model, "Provider"].iloc[0])
        active_ctx["preferred_model"] = preferred_model
        active_ctx["output_tokens"] = new_out
        active_ctx["input_tokens"] = int(
            active_ctx["input_tokens_by_provider"].get(pref_prov, active_ctx["input_tokens"])
        )
        set_analysis_context(active_ctx)

if active_ctx.get("has_scanned_pages") or get_task(active_ctx["task"]).prefers_multimodal:
    st.warning(
        "**Text-only estimate warning:** This workload involves scanned pages or a multimodal document task. "
        "Because per-image/per-page billing rules vary across providers, the table below estimates "
        "text-token costs only."
    )

# Compute per-model estimates and costs
by_prov = active_ctx.get("input_tokens_by_provider", {})
methods_by_prov = active_ctx.get("input_methods_by_provider", {})
out_tokens = int(active_ctx["output_tokens"])

comp = df.copy()
comp["Input_Token_Estimate"] = comp["Provider"].map(
    lambda p: int(by_prov.get(p, active_ctx["input_tokens"]))
)
comp["Estimation_Method"] = comp["Provider"].map(
    lambda p: methods_by_prov.get(p, "Manual / approximate")
)
comp["Output_Token_Estimate"] = out_tokens
comp["Total_Tokens"] = comp["Input_Token_Estimate"] + comp["Output_Token_Estimate"]
comp["Input_Cost_USD"] = (comp["Input_Token_Estimate"] / TOKENS_PER_UNIT) * comp[IN]
comp["Output_Cost_USD"] = (comp["Output_Token_Estimate"] / TOKENS_PER_UNIT) * comp[OUT]
comp["Total_Estimated_Cost_USD"] = comp["Input_Cost_USD"] + comp["Output_Cost_USD"]

if "Context_Window_Tokens" in comp.columns:
    comp["Context_Fit"] = comp.apply(
        lambda r: (
            "Unspecified"
            if pd.isna(r["Context_Window_Tokens"])
            else ("Fits" if r["Total_Tokens"] <= r["Context_Window_Tokens"] else "Exceeds context")
        ),
        axis=1,
    )
else:
    comp["Context_Fit"] = "Unspecified"

comp = comp.sort_values(["Total_Estimated_Cost_USD", "Model_Name"]).reset_index(drop=True)
comp["Cost_Ranking"] = comp.index + 1

pref_row = comp[comp["Model_Name"] == preferred_model].iloc[0]
cheapest_row = comp.iloc[0]
savings = float(pref_row["Total_Estimated_Cost_USD"] - cheapest_row["Total_Estimated_Cost_USD"])

kpi_row([
    (
        "Preferred model",
        preferred_model,
        f"Rank #{int(pref_row['Cost_Ranking'])} · {format_usd(pref_row['Total_Estimated_Cost_USD'])}",
    ),
    (
        "Cheapest option",
        str(cheapest_row["Model_Name"]),
        f"{format_usd(cheapest_row['Total_Estimated_Cost_USD'])} ({cheapest_row['Provider']})",
    ),
    (
        "Potential savings",
        format_usd(max(0.0, savings)),
        "Already cheapest!" if savings <= 1e-9 else f"by switching to {cheapest_row['Model_Name']}",
    ),
    (
        "Context compatibility",
        f"{int((comp['Context_Fit'] == 'Fits').sum())} / {len(comp)} models",
        f"for {format_tokens(int(pref_row['Total_Tokens']))} total tokens",
    ),
])

st.write("")
st.subheader("Cost comparison table")
display_df = comp[[
    "Cost_Ranking",
    "Model_Name",
    "Provider",
    "Input_Token_Estimate",
    "Output_Token_Estimate",
    "Input_Cost_USD",
    "Output_Cost_USD",
    "Total_Estimated_Cost_USD",
    "Estimation_Method",
    "Context_Fit",
]]
st.dataframe(
    display_df,
    hide_index=True,
    column_config={
        "Cost_Ranking": st.column_config.NumberColumn("Cost rank", format="#%d"),
        "Model_Name": "Model name",
        "Input_Token_Estimate": st.column_config.NumberColumn("Input token estimate", format="%d"),
        "Output_Token_Estimate": st.column_config.NumberColumn("Output token estimate", format="%d"),
        "Input_Cost_USD": st.column_config.NumberColumn("Input cost", format="$%.6f"),
        "Output_Cost_USD": st.column_config.NumberColumn("Output cost", format="$%.6f"),
        "Total_Estimated_Cost_USD": st.column_config.NumberColumn("Total estimated cost", format="$%.6f"),
        "Estimation_Method": "Token basis",
        "Context_Fit": "Context check",
    },
)

c_left, c_right = st.columns(2)
with c_left:
    fig_total = px.bar(
        comp,
        x="Total_Estimated_Cost_USD",
        y="Model_Name",
        orientation="h",
        color="Provider",
        color_discrete_map=PROVIDER_COLORS,
        title="Total estimated cost by model",
        labels={"Total_Estimated_Cost_USD": "Total cost (USD)", "Model_Name": ""},
        hover_data={"Cost_Ranking": True, "Total_Estimated_Cost_USD": ":.6f"},
    )
    fig_total.update_yaxes(categoryorder="total descending")
    # Outline the user's preferred model clearly across provider traces
    for trace in fig_total.data:
        trace.marker.line.width = [2.5 if m == preferred_model else 0 for m in trace.y]
        trace.marker.line.color = "#111827"
    st.plotly_chart(style_plot(fig_total, 440), use_container_width=True)

with c_right:
    fig_split = go.Figure()
    fig_split.add_bar(
        x=comp["Model_Name"],
        y=comp["Input_Cost_USD"],
        name="Input cost",
        marker_color="#4C78A8",
    )
    fig_split.add_bar(
        x=comp["Model_Name"],
        y=comp["Output_Cost_USD"],
        name="Output cost",
        marker_color="#B83280",
    )
    fig_split.update_layout(
        barmode="stack",
        title="Input vs output cost breakdown",
        yaxis_title="Estimated cost (USD)",
        xaxis_tickangle=-30,
    )
    st.plotly_chart(style_plot(fig_split, 440), use_container_width=True)
