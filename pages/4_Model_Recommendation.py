"""Page 4 - Model Recommendation: context-checked ranking across 3 transparent modes."""
import pandas as pd
import streamlit as st

from models.recommendation import RECOMMENDATION_MODES, recommend_models
from models.tasks import TASK_NAMES, estimate_output_tokens, get_task
from utils.calculations import format_tokens, format_usd
from utils.data_loader import get_analysis_context, get_data, load_capabilities
from utils.ui import kpi_row, setup_page, sidebar_status

setup_page("Model Recommendation", "⭐")
df = get_data()
caps_df = load_capabilities()
sidebar_status(df)

st.title("Model recommendation")
st.caption(
    "Checks context-window capacity first, then ranks eligible models using transparent cost "
    "and clearly labeled editorial task-fit criteria."
)

ctx = get_analysis_context()
models_list = df["Model_Name"].tolist()

if ctx:
    default_task_idx = TASK_NAMES.index(ctx["task"]) if ctx.get("task") in TASK_NAMES else 0
    default_pref_idx = (
        models_list.index(ctx["preferred_model"])
        if ctx.get("preferred_model") in models_list
        else 0
    )
    default_in = int(ctx["input_tokens"])
    default_out = int(ctx["output_tokens"])
    by_prov = ctx.get("input_tokens_by_provider", {})
    source_note = f"Using active workload: **{ctx.get('source_label', 'Custom')}**"
else:
    default_task_idx = 0
    default_pref_idx = 0
    default_in = 100_000
    default_out = estimate_output_tokens(TASK_NAMES[0], default_in)
    by_prov = {}
    source_note = "No uploaded file active — using manual token defaults below."

st.caption(source_note)

c1, c2, c3 = st.columns(3)
mode = c1.radio("Recommendation mode", RECOMMENDATION_MODES, horizontal=False)
selected_task = c2.selectbox("Task", TASK_NAMES, index=default_task_idx)
preferred_model = c3.selectbox("Preferred model (for comparison)", models_list, index=default_pref_idx)

if not ctx:
    m1, m2 = st.columns(2)
    default_in = int(m1.number_input("Input tokens", min_value=0, value=default_in, step=10_000))
    default_out = int(m2.number_input("Output tokens", min_value=0, value=default_out, step=1_000))

task_spec = get_task(selected_task)
with st.expander("How scoring & editorial ratings work"):
    st.markdown(
        f"**Step 1 — Context check:** Any model whose `Context_Window_Tokens` is smaller than "
        f"`Input + Output` tokens is excluded before ranking.\n\n"
        f"**Step 2 — Editorial task-fit (0–10):** Weighted average for **{selected_task}** using:\n"
        + "\n".join(f"- `{k}`: {int(v * 100)}%" for k, v in task_spec.weights.items())
        + "\n\n**Step 3 — Mode ranking:**\n"
        "- **Lowest Cost:** Purely lowest estimated total USD cost.\n"
        "- **Balanced:** 50% normalized cost efficiency + 50% editorial task-fit.\n"
        "- **Best Capability:** Highest editorial task-fit (lower cost breaks ties).\n\n"
        "**Important:** Capability scores are transparent **editorial academic rubric ratings** "
        "(see *Evidence basis* column below), not official provider benchmarks."
    )

rec = recommend_models(
    models_df=df,
    capabilities_df=caps_df,
    task_name=selected_task,
    mode=mode,
    input_tokens_by_provider=by_prov,
    default_input_tokens=default_in,
    output_tokens=default_out,
)

if rec.recommended_model is None:
    st.error(rec.reason)
    if not rec.ineligible_df.empty:
        st.dataframe(
            rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens", "Context_Window_Tokens"]],
            hide_index=True,
        )
    st.stop()

st.success(f"**Recommended model ({mode}):** {rec.recommended_model} ({rec.recommended_provider})")
st.write(rec.reason)

ranked = rec.ranked_df
pref_match = ranked[ranked["Model_Name"] == preferred_model]
if not pref_match.empty:
    pr = pref_match.iloc[0]
    pref_sub = f"Rank #{int(pr['Rank'])} · {format_usd(float(pr['Total_Cost_USD']))}"
else:
    pref_sub = "Excluded (exceeds context window)"

kpi_row([
    ("Recommended model", rec.recommended_model, rec.recommended_provider or ""),
    ("Estimated cost", format_usd(rec.recommended_cost or 0.0), f"Mode: {mode}"),
    (
        "Cheapest alternative",
        rec.cheapest_alternative or "None",
        format_usd(rec.cheapest_alternative_cost) if rec.cheapest_alternative_cost is not None else "Only 1 eligible model",
    ),
    ("Preferred model", preferred_model, pref_sub),
])

if ctx and ctx.get("has_scanned_pages"):
    st.warning(
        "**Text-only estimate notice:** Your uploaded PDF contains scanned pages. Estimated costs "
        "reflect extracted text tokens only; provider image/vision pricing may differ."
    )

st.write("")
st.subheader("Alternative models & score breakdown")
breakdown_cols = [
    "Rank",
    "Model_Name",
    "Provider",
    "Total_Cost_USD",
    "Context_Window_Tokens",
    "Cost_Efficiency_Score",
    "Task_Fit_Score",
    "Overall_Score",
    "Supported_Inputs",
]
st.dataframe(
    ranked[breakdown_cols],
    hide_index=True,
    column_config={
        "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
        "Model_Name": "Model",
        "Total_Cost_USD": st.column_config.NumberColumn("Est. cost", format="$%.6f"),
        "Context_Window_Tokens": st.column_config.NumberColumn("Context window", format="%d"),
        "Cost_Efficiency_Score": st.column_config.NumberColumn("Cost score (0-10)", format="%.2f"),
        "Task_Fit_Score": st.column_config.NumberColumn("Editorial task-fit (0-10)", format="%.2f"),
        "Overall_Score": st.column_config.NumberColumn("Overall score", format="%.2f"),
        "Supported_Inputs": "Supported inputs",
    },
)

if not rec.ineligible_df.empty:
    with st.expander(f"Excluded models ({len(rec.ineligible_df)} exceeded context window)"):
        st.dataframe(
            rec.ineligible_df[["Provider", "Model_Name", "Total_Tokens", "Context_Window_Tokens"]],
            hide_index=True,
            column_config={
                "Total_Tokens": st.column_config.NumberColumn("Estimated request tokens", format="%d"),
                "Context_Window_Tokens": st.column_config.NumberColumn("Context window", format="%d"),
            },
        )

with st.expander("Editorial capability ratings & evidence basis (non-official)"):
    st.caption(
        "These scores are editorial rubric ratings created for academic comparison, not official "
        "provider benchmark scores."
    )
    if not caps_df.empty:
        st.dataframe(caps_df, hide_index=True)
    else:
        st.info("No editorial capability file loaded; neutral 5.0 baseline scores were used.")
