"""Page 3 - Smart AI Model Recommendation Engine."""
import html

import plotly.express as px
import streamlit as st

from models.recommendation import PRIORITY_WEIGHTS, recommend_models
from models.tasks import TASK_NAMES, get_task
from utils.calculations import format_usd
from utils.data_loader import get_analysis_context, get_benchmarks, get_data, set_analysis_context
from utils.ui import CATEGORY_COLORS, kpi_row, safe_page_link, setup_page, sidebar_status, style_plot

setup_page("Smart Recommendation", "⭐")
df = get_data()
bench_df = get_benchmarks()
sidebar_status(df)

st.title("Smart AI model recommendation")
st.caption(
    "Weighted multi-criteria ranking combining benchmark quality, cost efficiency, speed, "
    "task suitability, context-window eligibility, and K-Means price tiers."
)

ctx = get_analysis_context()
default_task_idx = TASK_NAMES.index(ctx["task"]) if ctx and ctx.get("task") in TASK_NAMES else 0
default_budget = float(ctx.get("monthly_budget", 100.0)) if ctx else 100.0
default_reqs = int(ctx.get("monthly_requests", 1_000)) if ctx else 1_000
default_in = int(ctx.get("input_tokens", 4_000)) if ctx else 4_000
default_out = int(ctx.get("output_tokens", 800)) if ctx else 800
by_prov = ctx.get("input_tokens_by_provider", {}) if ctx else {}

if ctx:
    st.info(f"Pre-loaded from **{ctx.get('source_label', 'active workload')}** — adjust parameters below anytime.")

c1, c2, c3, c4, c5 = st.columns(5)
task_name = c1.selectbox("Task category", TASK_NAMES, index=default_task_idx)
priority = c2.selectbox("Priority", list(PRIORITY_WEIGHTS.keys()), index=0)
monthly_budget = float(c3.number_input("Monthly budget ($)", min_value=0.0, value=default_budget, step=25.0))
monthly_reqs = int(c4.number_input("Monthly requests", min_value=1, value=default_reqs, step=500))
avg_in = int(c5.number_input("Avg input tokens", min_value=0, value=default_in, step=500))

avg_out_col, _ = st.columns([1, 4])
avg_out = int(avg_out_col.number_input("Avg output tokens", min_value=0, value=default_out, step=100))

# Sync workload back into session_state so Comparison and Budget Optimizer stay aligned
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

custom_weights = None
with st.expander("Customize scoring weights (optional)"):
    base_w = PRIORITY_WEIGHTS[priority]
    use_custom = st.checkbox("Override priority weights manually", value=False)
    w1, w2, w3, w4 = st.columns(4)
    wq = w1.slider("Quality weight", 0.0, 1.0, float(base_w["quality"]), 0.05)
    wc = w2.slider("Cost weight", 0.0, 1.0, float(base_w["cost"]), 0.05)
    ws = w3.slider("Speed weight", 0.0, 1.0, float(base_w["speed"]), 0.05)
    wt = w4.slider("Suitability weight", 0.0, 1.0, float(base_w["suitability"]), 0.05)
    if use_custom:
        if wq + wc + ws + wt <= 0:
            st.error("At least one weight must be > 0.")
        else:
            custom_weights = {"quality": wq, "cost": wc, "speed": ws, "suitability": wt}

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

if rec.recommended_model is None:
    st.error(rec.explanation)
    if not rec.ineligible_df.empty:
        st.dataframe(
            rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens_Per_Req", "Context_Window_Tokens"]],
            hide_index=True,
        )
    st.stop()

# Recommendation card
tier_short = rec.recommended_tier.replace(" Models", "").replace("Balanced", "Mid-Range")
tier_color = CATEGORY_COLORS.get(tier_short, "#14B8A6")
st.markdown(
    f'<div class="rec-card">'
    f'<div style="font-size:.82rem;opacity:.8;text-transform:uppercase;">Recommended Model · {html.escape(priority)} Priority</div>'
    f'<div style="font-size:1.55rem;font-weight:700;margin:.2rem 0;">{html.escape(rec.recommended_model)} '
    f'<span style="font-size:.95rem;font-weight:500;opacity:.85;">({html.escape(rec.recommended_provider or "")})</span> '
    f'<span class="chip" style="background:{tier_color};vertical-align:middle;">{html.escape(rec.recommended_tier or "")}</span></div>'
    f'<div>{html.escape(rec.explanation.replace("**", ""))}</div>'
    f'</div>',
    unsafe_allow_html=True,
)
st.write("")

if not rec.fits_budget:
    st.warning(
        f"Budget alert: Even the top recommendation (${rec.estimated_monthly_cost:,.2f}/mo) exceeds your "
        f"${monthly_budget:,.2f}/mo budget at {monthly_reqs:,} requests/month. Consider Budget Optimizer to split traffic."
    )

kpi_row([
    ("Recommendation score", f"{rec.recommendation_score:.1f} / 100", f"Weights: Q {rec.weights['quality']:.0%} · C {rec.weights['cost']:.0%} · S {rec.weights['speed']:.0%} · T {rec.weights['suitability']:.0%}"),
    ("Est. monthly spend", format_usd(rec.estimated_monthly_cost or 0.0), f"for {monthly_reqs:,} requests"),
    ("Quality / Speed", f"{rec.quality_score:.1f} / {rec.speed_score:.1f}", "Normalized 0-100"),
    ("Suitability / Cost eff.", f"{rec.suitability_score:.1f} / {rec.cost_efficiency_score:.1f}", f"Task: {task_name}"),
])

st.write("")
ranked = rec.ranked_df
st.subheader("Alternative recommended models & full ranking")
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
    column_config={
        "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
        "Model_Name": "Model",
        "Display_Tier": "K-Means tier",
        "Recommendation_Score": st.column_config.NumberColumn("Score (0-100)", format="%.1f"),
        "Monthly_Expenditure_USD": st.column_config.NumberColumn("Monthly spend", format="$%.2f"),
        "Fits_Budget": "Within budget",
        "Quality_Score": st.column_config.NumberColumn("Quality", format="%.1f"),
        "Cost_Efficiency": st.column_config.NumberColumn("Cost eff.", format="%.1f"),
        "Speed_Score_Norm": st.column_config.NumberColumn("Speed", format="%.1f"),
        "Suitability_Score": st.column_config.NumberColumn("Suitability", format="%.1f"),
    },
)

fig = px.bar(
    ranked.sort_values("Recommendation_Score"),
    x="Recommendation_Score",
    y="Model_Name",
    color="Display_Tier",
    orientation="h",
    title=f"Composite recommendation score for {task_name} ({priority})",
    labels={"Recommendation_Score": "Composite score (0–100)", "Model_Name": ""},
    color_discrete_map={
        "Budget Models": "#14B8A6",
        "Balanced Models": "#F59E0B",
        "Premium Models": "#EC4899",
    },
)
fig.update_yaxes(categoryorder="total ascending")
st.plotly_chart(style_plot(fig, 420), use_container_width=True)

if not rec.ineligible_df.empty:
    with st.expander(f"Excluded models ({len(rec.ineligible_df)} exceeded context window)"):
        st.dataframe(
            rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens_Per_Req", "Context_Window_Tokens"]],
            hide_index=True,
        )

c_left, c_right = st.columns(2)
with c_left:
    safe_page_link("pages/4_Model_Comparison.py", label="Next: Model Performance Comparison →", icon="⚖️")
with c_right:
    safe_page_link("pages/5_Budget_Optimizer.py", label="Next: Budget Optimizer →", icon="🎯")
