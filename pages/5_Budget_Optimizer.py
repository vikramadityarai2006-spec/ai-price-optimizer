"""Page 5 - Budget Optimizer: Interactive Monthly Forecast & Linear Programming Routing."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.optimization import optimize_multi_task_budget, optimize_tokens
from utils.calculations import format_usd, monthly_expenditure
from utils.data_loader import get_analysis_context, get_benchmarks, get_data, get_merged_catalog
from utils.ui import (
    PROVIDER_COLORS,
    kpi_row,
    page_header,
    setup_page,
    sidebar_status,
    style_plot,
    workflow_stepper,
)

setup_page("Budget Optimizer", "🎯")
df = get_data()
catalog = get_merged_catalog(df, get_benchmarks())
sidebar_status(df)

M = 1_000_000

ctx = get_analysis_context()
page_header(
    eyebrow="Step 4 · Expenditure Optimization",
    title="AI budget optimizer",
    subtitle="Simulate monthly AI spend and use Linear Programming (SciPy HiGHS) to route multi-task workloads under budget, quality, and capacity constraints.",
    badge=f"Synced: {ctx.get('source_label', 'Custom')}" if ctx else "Interactive LP simulator",
)
workflow_stepper(4)

default_budget = float(ctx.get("monthly_budget", 150.0)) if ctx else 150.0
default_reqs = int(ctx.get("monthly_requests", 5_000)) if ctx else 5_000
default_in = int(ctx["input_tokens"]) if ctx else 3_000
default_out = int(ctx["output_tokens"]) if ctx else 600

# Top bordered control ribbon (instant recalculation)
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    monthly_budget = float(c1.number_input("Monthly AI budget (USD)", min_value=0.0, value=default_budget, step=25.0))
    monthly_reqs = int(c2.number_input("Expected monthly requests", min_value=1, value=default_reqs, step=500))
    avg_in = int(c3.number_input("Avg input tokens / req", min_value=0, value=default_in, step=500))
    avg_out = int(c4.number_input("Avg output tokens / req", min_value=0, value=default_out, step=100))

    f1, f2 = st.columns([1, 2])
    min_quality = float(f1.slider("Minimum quality score (0–100)", min_value=0, max_value=95, value=60, step=5))
    all_models = catalog["Model_Name"].tolist()
    preferred_models = f2.multiselect("Preferred / eligible models", all_models, default=all_models)

pool = catalog[catalog["Model_Name"].isin(preferred_models)].copy()
if pool.empty:
    st.warning("Select at least one model to compute monthly budget projections.")
    st.stop()

pool["Quality_Metric"] = 0.5 * pool["Accuracy_Score"] + 0.5 * pool["Reasoning_Score"]
pool["Cost_Per_Req"] = pool.apply(
    lambda r: monthly_expenditure(1, avg_in, avg_out, r["Input_Price_Per_1M_Tokens"], r["Output_Price_Per_1M_Tokens"]),
    axis=1,
)
pool["Monthly_Spend"] = pool["Cost_Per_Req"] * monthly_reqs
pool["Cost_Per_1K"] = pool["Cost_Per_Req"] * 1_000
pool["Cost_Per_10K"] = pool["Cost_Per_Req"] * 10_000
pool["Remaining_Budget"] = monthly_budget - pool["Monthly_Spend"]
pool["Utilization_Pct"] = (pool["Monthly_Spend"] / monthly_budget * 100.0) if monthly_budget > 0 else 0.0
pool["Meets_Quality"] = pool["Quality_Metric"] >= min_quality

qualified = pool[pool["Meets_Quality"]].sort_values("Monthly_Spend")
best_model_row = qualified.iloc[0] if not qualified.empty else pool.sort_values("Monthly_Spend").iloc[0]
priciest_spend = float(pool["Monthly_Spend"].max())
savings = max(0.0, priciest_spend - float(best_model_row["Monthly_Spend"]))

kpi_row([
    ("Monthly budget", format_usd(monthly_budget), f"{monthly_reqs:,} requests / mo"),
    (
        "Lowest qualifying spend",
        format_usd(float(best_model_row["Monthly_Spend"])),
        f"{best_model_row['Model_Name']} ({best_model_row['Display_Tier']})",
    ),
    (
        "Remaining budget",
        format_usd(float(best_model_row["Remaining_Budget"])),
        f"{best_model_row['Utilization_Pct']:.1f}% utilization",
    ),
    ("Cost-saving opportunity", format_usd(savings), "vs highest-cost eligible model"),
])

st.write("")
tab_multi, tab_forecast, tab_token_lp = st.tabs([
    "Multi-Task LP Allocation",
    "Monthly Expenditure Forecast",
    "Token Capacity LP (Practical 8)",
])

with tab_multi:
    mix_col, res_col = st.columns([4, 8], gap="large")
    with mix_col:
        with st.container(border=True):
            st.subheader("Task distribution")
            st.caption(
                "Routes Simple Questions → Budget, Summarization → Balanced, and Complex Reasoning → Premium."
            )
            pct_simple = st.slider("Simple Questions % (Budget)", 0, 100, 50, 5)
            pct_summary = st.slider("Summarization % (Balanced)", 0, 100, 35, 5)
            pct_complex = st.slider("Complex Reasoning % (Premium)", 0, 100, 15, 5)

    with res_col:
        pct_sum = pct_simple + pct_summary + pct_complex
        if pct_sum == 0:
            st.warning("Set at least one task share above 0%.")
        else:
            r_simple = round(monthly_reqs * pct_simple / pct_sum)
            r_summary = round(monthly_reqs * pct_summary / pct_sum)
            r_complex = max(0, monthly_reqs - r_simple - r_summary)

            demands = [
                {
                    "task": "Simple Questions",
                    "requests": r_simple,
                    "avg_input_tokens": max(200, int(avg_in * 0.4)),
                    "avg_output_tokens": max(100, int(avg_out * 0.5)),
                    "min_quality": min(min_quality, 55.0),
                    "preferred_tier": "Budget Models",
                },
                {
                    "task": "Document Summarization",
                    "requests": r_summary,
                    "avg_input_tokens": avg_in,
                    "avg_output_tokens": avg_out,
                    "min_quality": min_quality,
                    "preferred_tier": "Balanced Models",
                },
                {
                    "task": "Complex Reasoning",
                    "requests": r_complex,
                    "avg_input_tokens": int(avg_in * 1.3),
                    "avg_output_tokens": int(avg_out * 1.5),
                    "min_quality": max(min_quality, 75.0),
                    "preferred_tier": "Premium Models",
                },
            ]

            lp_res = optimize_multi_task_budget(
                catalog_df=pool,
                task_demands=demands,
                monthly_budget=monthly_budget,
                min_quality=min_quality,
            )

            if lp_res.success:
                st.success(
                    f"**Optimal multi-task plan found:** Projected spend **{format_usd(lp_res.total_cost)}/mo** · "
                    f"Remaining **{format_usd(lp_res.remaining_budget)}**."
                )
                alloc = lp_res.allocation
                st.dataframe(
                    alloc,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Model_Name": "Model",
                        "Requests": st.column_config.NumberColumn("Requests/mo", format="%,.0f"),
                        "Input_Tokens": st.column_config.NumberColumn("Input tokens", format="%d"),
                        "Output_Tokens": st.column_config.NumberColumn("Output tokens", format="%d"),
                        "Quality_Score": st.column_config.NumberColumn("Quality", format="%.1f"),
                        "Total_Cost_USD": st.column_config.NumberColumn("Monthly $", format="$%.2f"),
                    },
                )

                c_ch1, c_ch2 = st.columns(2)
                with c_ch1:
                    fig_alloc = px.bar(
                        alloc,
                        x="Task",
                        y="Total_Cost_USD",
                        color="Model_Name",
                        title="Spend by task & model",
                        labels={"Total_Cost_USD": "USD / month"},
                    )
                    st.plotly_chart(style_plot(fig_alloc, 330), width="stretch")
                with c_ch2:
                    used_pct = (lp_res.total_cost / monthly_budget * 100.0) if monthly_budget > 0 else 100.0
                    fig_util = go.Figure(
                        go.Bar(
                            x=["Projected Spend", "Remaining Budget"],
                            y=[lp_res.total_cost, max(0.0, lp_res.remaining_budget)],
                            marker_color=["#14B8A6", "#475569"],
                        )
                    )
                    fig_util.update_layout(
                        title=f"Budget utilization ({used_pct:.1f}%)",
                        yaxis_title="USD / month",
                    )
                    st.plotly_chart(style_plot(fig_util, 330), width="stretch")

                with st.expander("Constraint verification", expanded=False):
                    checks = [dict(c, Result="✅ Passed" if c["Passed"] else "❌ Violated") for c in lp_res.checks]
                    st.dataframe([{k: v for k, v in c.items() if k != "Passed"} for c in checks], hide_index=True)
            else:
                st.error(f"Optimization infeasible ({lp_res.status}): {lp_res.message}")

with tab_forecast:
    st.dataframe(
        pool.sort_values("Monthly_Spend")[[
            "Provider",
            "Model_Name",
            "Display_Tier",
            "Quality_Metric",
            "Meets_Quality",
            "Cost_Per_Req",
            "Cost_Per_1K",
            "Cost_Per_10K",
            "Monthly_Spend",
            "Remaining_Budget",
            "Utilization_Pct",
        ]],
        hide_index=True,
        width="stretch",
        column_config={
            "Model_Name": "Model",
            "Display_Tier": "Tier",
            "Quality_Metric": st.column_config.NumberColumn("Quality", format="%.1f"),
            "Meets_Quality": "Meets quality",
            "Cost_Per_Req": st.column_config.NumberColumn("Cost / req", format="$%.6f"),
            "Cost_Per_1K": st.column_config.NumberColumn("Cost / 1K", format="$%.2f"),
            "Cost_Per_10K": st.column_config.NumberColumn("Cost / 10K", format="$%.2f"),
            "Monthly_Spend": st.column_config.NumberColumn("Monthly $", format="$%.2f"),
            "Remaining_Budget": st.column_config.NumberColumn("Remaining $", format="$%.2f"),
            "Utilization_Pct": st.column_config.NumberColumn("Budget %", format="%.1f%%"),
        },
    )
    fig_fc = px.bar(
        pool.sort_values("Monthly_Spend"),
        x="Monthly_Spend",
        y="Model_Name",
        color="Provider",
        orientation="h",
        color_discrete_map=PROVIDER_COLORS,
        title=f"Projected monthly spend vs ${monthly_budget:,.2f} budget",
        labels={"Monthly_Spend": "Monthly expenditure (USD)", "Model_Name": ""},
    )
    fig_fc.add_vline(x=monthly_budget, line_dash="dash", line_color="#F59E0B", annotation_text="Budget")
    fig_fc.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(style_plot(fig_fc, 400), width="stretch")

with tab_token_lp:
    st.subheader("Practical 8 — Token-capacity Linear Programming")
    st.caption(
        "Solves the pure token-volume LP (`scipy.optimize.linprog`, HiGHS) subject to `Maximum_*_Tokens`."
    )
    with st.form("practical8_lp"):
        p1, p2, p3 = st.columns(3)
        in_m = p1.number_input("Total input tokens (millions)", min_value=0.0, value=50.0, step=5.0)
        out_m = p2.number_input("Total output tokens (millions)", min_value=0.0, value=10.0, step=1.0)
        cap_budget = p3.number_input("Maximum budget (USD)", min_value=0.0, value=float(max(50.0, monthly_budget)), step=25.0)
        run_p8 = st.form_submit_button("Run token-capacity LP", type="primary")

    sig_p8 = (tuple(pool["Model_Name"].tolist()), float(in_m), float(out_m), float(cap_budget))
    if run_p8 or "lp_result" not in st.session_state or st.session_state.get("lp_sig") != sig_p8:
        st.session_state["lp_result"] = optimize_tokens(pool, in_m * M, out_m * M, cap_budget)
        st.session_state["lp_sig"] = sig_p8

    p8_res = st.session_state["lp_result"]
    if p8_res.success:
        st.success(f"Optimal token allocation cost: **{format_usd(p8_res.total_cost)}** (remaining: {format_usd(p8_res.remaining_budget)}).")
        st.dataframe(p8_res.allocation, hide_index=True, width="stretch")
        checks = [dict(c, Result="✅ Passed" if c["Passed"] else "❌ Violated") for c in p8_res.checks]
        st.dataframe([{k: v for k, v in c.items() if k != "Passed"} for c in checks], hide_index=True)
    else:
        st.error(f"LP status ({p8_res.status}): {p8_res.message}")
