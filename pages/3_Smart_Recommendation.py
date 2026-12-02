"""Page 3 - Smart AI Model Recommendation: Left control rail + right decision spotlight."""
import html

import plotly.express as px
import streamlit as st

from models.recommendation import PRIORITY_WEIGHTS, recommend_models
from models.tasks import TASK_NAMES
from utils.calculations import format_usd
from utils.data_loader import get_analysis_context, get_benchmarks, get_data, set_analysis_context
from utils.ui import (
    CATEGORY_COLORS,
    kpi_row,
    page_header,
    safe_page_link,
    setup_page,
    sidebar_status,
    style_plot,
    workflow_stepper,
)

setup_page("Smart Recommendation", "⭐")
df = get_data()
bench_df = get_benchmarks()
sidebar_status(df)

ctx = get_analysis_context()
page_header(
    eyebrow="Step 2 · Multi-Criteria Scoring",
    title="Smart AI model recommendation",
    subtitle="Normalized weighted scoring across Quality, Cost Efficiency, Speed, and Task Suitability, combined with context-window checks and K-Means tiers.",
    badge=f"Synced: {ctx.get('source_label', 'Custom')}" if ctx else "Using default workload",
)
workflow_stepper(2)

default_task_idx = TASK_NAMES.index(ctx["task"]) if ctx and ctx.get("task") in TASK_NAMES else 0
default_budget = float(ctx.get("monthly_budget", 100.0)) if ctx else 100.0
default_reqs = int(ctx.get("monthly_requests", 1_000)) if ctx else 1_000
default_in = int(ctx.get("input_tokens", 4_000)) if ctx else 4_000
default_out = int(ctx.get("output_tokens", 800)) if ctx else 800
by_prov = ctx.get("input_tokens_by_provider", {}) if ctx else {}

# ---- Split Layout: Left Control Rail + Right Decision Spotlight ----
rail_col, main_col = st.columns([4, 8], gap="large")

with rail_col:
    with st.container(border=True):
        st.subheader("Workload & priority")
        task_name = st.selectbox("Task category", TASK_NAMES, index=default_task_idx)
        priority = st.radio("Optimization priority", list(PRIORITY_WEIGHTS.keys()), horizontal=True)
        monthly_budget = float(st.number_input("Monthly budget ($)", min_value=0.0, value=default_budget, step=25.0))
        monthly_reqs = int(st.number_input("Expected monthly requests", min_value=1, value=default_reqs, step=500))
        c_in, c_out = st.columns(2)
        avg_in = int(c_in.number_input("Avg input tokens", min_value=0, value=default_in, step=500))
        avg_out = int(c_out.number_input("Avg output tokens", min_value=0, value=default_out, step=100))

        custom_weights = None
        with st.expander("Customize scoring weights"):
            base_w = PRIORITY_WEIGHTS[priority]
            use_custom = st.checkbox("Override weights manually", value=False)
            wq = st.slider("Quality", 0.0, 1.0, float(base_w["quality"]), 0.05)
            wc = st.slider("Cost efficiency", 0.0, 1.0, float(base_w["cost"]), 0.05)
            ws = st.slider("Speed", 0.0, 1.0, float(base_w["speed"]), 0.05)
            wt = st.slider("Task suitability", 0.0, 1.0, float(base_w["suitability"]), 0.05)
            if use_custom:
                if wq + wc + ws + wt <= 0:
                    st.error("At least one weight must be > 0.")
                else:
                    custom_weights = {"quality": wq, "cost": wc, "speed": ws, "suitability": wt}

# Sync updated parameters back to shared workflow state
if ctx is None or (
    ctx.get("task") != task_name
    or ctx.get("monthly_budget") != monthly_budget
    or ctx.get("monthly_requests") != monthly_reqs
    or ctx.get("input_tokens") != avg_in
    or ctx.get("output_tokens") != avg_out
):
    providers = sorted(df["Provider"].unique().tolist())
    updated_prov = (
        by_prov
        if ctx and avg_in == ctx.get("input_tokens") and by_prov
        else {p: avg_in for p in providers}
    )
    set_analysis_context({
        "mode": ctx.get("mode", "manual") if ctx else "manual",
        "source_label": ctx.get("source_label", "Recommendation inputs") if ctx else "Recommendation inputs",
        "task": task_name,
        "input_tokens": avg_in,
        "output_tokens": avg_out,
        "input_tokens_by_provider": updated_prov,
        "input_methods_by_provider": ctx.get("input_methods_by_provider", {}) if ctx else {},
        "has_scanned_pages": bool(ctx.get("has_scanned_pages", False)) if ctx else False,
        "monthly_budget": monthly_budget,
        "monthly_requests": monthly_reqs,
    })

rec = recommend_models(
    models_df=df,
    benchmarks_df=bench_df,
    task_name=task_name,
    priority=priority,
    monthly_budget=monthly_budget,
    monthly_requests=monthly_reqs,
    avg_input_tokens=avg_in,
    avg_output_tokens=avg_out,
    input_tokens_by_provider=by_prov if ctx and avg_in == ctx.get("input_tokens") else None,
    custom_weights=custom_weights,
)

with main_col:
    if rec.recommended_model is None:
        st.error(rec.explanation)
        if not rec.ineligible_df.empty:
            st.dataframe(
                rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens_Per_Req", "Context_Window_Tokens"]],
                hide_index=True,
                width="stretch",
            )
    else:
        tier_short = rec.recommended_tier.replace(" Models", "").replace("Balanced", "Mid-Range")
        tier_color = CATEGORY_COLORS.get(tier_short, "#14B8A6")
        st.markdown(
            f'<div class="rec-card">'
            f'<div class="eyebrow" style="margin-bottom:.25rem;">Recommended Model · {html.escape(priority)} Priority</div>'
            f'<div style="font-size:1.55rem;font-weight:750;margin-bottom:.35rem;">{html.escape(rec.recommended_model)} '
            f'<span style="font-size:.95rem;font-weight:500;opacity:.85;">({html.escape(rec.recommended_provider or "")})</span> '
            f'<span class="chip" style="background:{tier_color};vertical-align:middle;">{html.escape(rec.recommended_tier or "")}</span></div>'
            f'<div style="font-size:.92rem;line-height:1.5;">{html.escape(rec.explanation.replace("**", ""))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.write("")

        if not rec.fits_budget:
            st.warning(
                f"Budget alert: Even the top recommendation (${rec.estimated_monthly_cost:,.2f}/mo) exceeds your "
                f"${monthly_budget:,.2f}/mo budget at {monthly_reqs:,} requests/month. Open Budget Optimizer to split traffic."
            )

        kpi_row([
            ("Composite score", f"{rec.recommendation_score:.1f} / 100", f"Q {rec.weights['quality']:.0%} · C {rec.weights['cost']:.0%} · S {rec.weights['speed']:.0%} · T {rec.weights['suitability']:.0%}"),
            ("Est. monthly spend", format_usd(rec.estimated_monthly_cost or 0.0), f"for {monthly_reqs:,} requests"),
            ("Quality / Speed", f"{rec.quality_score:.1f} / {rec.speed_score:.1f}", "Normalized 0–100"),
            ("Suitability / Cost eff.", f"{rec.suitability_score:.1f} / {rec.cost_efficiency_score:.1f}", f"Task: {task_name}"),
        ])

        st.write("")
        ranked = rec.ranked_df
        tab_chart, tab_table, tab_excl = st.tabs([
            "Score ranking chart",
            "Full score breakdown",
            f"Context-excluded ({len(rec.ineligible_df)})",
        ])
        with tab_chart:
            fig = px.bar(
                ranked.sort_values("Recommendation_Score"),
                x="Recommendation_Score",
                y="Model_Name",
                color="Display_Tier",
                orientation="h",
                title=f"Composite recommendation score ({task_name} · {priority})",
                labels={"Recommendation_Score": "Composite score (0–100)", "Model_Name": ""},
                color_discrete_map={
                    "Budget Models": "#14B8A6",
                    "Balanced Models": "#F59E0B",
                    "Premium Models": "#EC4899",
                },
            )
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(style_plot(fig, 400), width="stretch")

        with tab_table:
            st.dataframe(
                ranked[[
                    "Rank",
                    "Model_Name",
                    "Provider",
                    "Display_Tier",
                    "Recommendation_Score",
                    "Monthly_Expenditure_USD",
                    "Fits_Budget",
                    "Quality_Score",
                    "Cost_Efficiency",
                    "Speed_Score_Norm",
                    "Suitability_Score",
                ]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
                    "Model_Name": "Model",
                    "Display_Tier": "Tier",
                    "Recommendation_Score": st.column_config.NumberColumn("Score", format="%.1f"),
                    "Monthly_Expenditure_USD": st.column_config.NumberColumn("Monthly $", format="$%.2f"),
                    "Fits_Budget": "Fits budget",
                    "Quality_Score": st.column_config.NumberColumn("Quality", format="%.1f"),
                    "Cost_Efficiency": st.column_config.NumberColumn("Cost eff.", format="%.1f"),
                    "Speed_Score_Norm": st.column_config.NumberColumn("Speed", format="%.1f"),
                    "Suitability_Score": st.column_config.NumberColumn("Suitability", format="%.1f"),
                },
            )

        with tab_excl:
            if rec.ineligible_df.empty:
                st.caption("All models in the catalog fit within their context windows for this request size.")
            else:
                st.dataframe(
                    rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens_Per_Req", "Context_Window_Tokens"]],
                    hide_index=True,
                    width="stretch",
                )

        c_left, c_right = st.columns(2)
        with c_left:
            safe_page_link("pages/4_Model_Comparison.py", label="Next: Model Performance Comparison →", icon="⚖️")
        with c_right:
            safe_page_link("pages/5_Budget_Optimizer.py", label="Next: Budget Optimizer →", icon="🎯")
