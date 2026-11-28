"""Page 5 - Token cost optimization with Linear Programming (Practical 8)."""
import plotly.graph_objects as go
import streamlit as st

from models.optimization import optimize_tokens
from utils.calculations import format_tokens, format_usd
from utils.data_loader import get_data
from utils.ui import kpi_row, setup_page, sidebar_status, style_plot

setup_page("Cost Optimization", "🎯")
df = get_data()
sidebar_status(df)

M = 1_000_000

st.title("Token cost optimization")
st.caption("Linear Programming (SciPy `linprog`, HiGHS) chooses how many input and output tokens to buy "
           "from each model so the total bill is as low as possible.")

with st.expander("How this works (for viva)"):
    n = len(df)
    st.markdown(
        f"**Decision variables** (millions of tokens): for each of the {n} models, "
        f"`x_i` = input tokens and `y_i` = output tokens to buy. That is {2 * n} variables.\n\n"
        "**Objective function:** minimise total cost = Σ (input price_i × x_i) + Σ (output price_i × y_i).\n\n"
        "**Constraints:**\n"
        "- Σ x_i ≥ required input tokens\n"
        "- Σ y_i ≥ required output tokens\n"
        "- total cost ≤ monthly budget\n"
        "- 0 ≤ x_i ≤ model's input capacity, and 0 ≤ y_i ≤ model's output capacity "
        "(this is the non-negativity and capacity constraint, written as variable bounds)\n\n"
        "**Why is the answer sensible?** Because we minimise cost, the solver fills the demand using the cheapest "
        "model first until its capacity runs out, then moves to the next cheapest. The budget acts as a "
        "feasibility limit: if even the cheapest mix costs more than the budget, there is no solution.\n\n"
        "**Note:** The capacities come from the `Maximum_Input_Tokens` and `Maximum_Output_Tokens` columns. "
        "They are demonstration monthly limits you can edit on the Data Management page. "
        "The optimizer minimises price only; it does not judge model quality.")

# ---- Inputs ----
with st.form("lp_form"):
    c1, c2, c3 = st.columns(3)
    in_m = c1.number_input("Required monthly input tokens (millions)", min_value=0.0, value=50.0, step=5.0)
    out_m = c2.number_input("Required monthly output tokens (millions)", min_value=0.0, value=10.0, step=1.0)
    budget = c3.number_input("Maximum monthly budget (USD)", min_value=0.0, value=500.0, step=50.0)
    eligible = st.multiselect("Models allowed in the plan (leave all selected to optimise over everything)",
                              df["Model_Name"].tolist(), default=df["Model_Name"].tolist())
    submitted = st.form_submit_button("Run optimization", type="primary")

if not eligible:
    st.warning("Select at least one model.")
    st.stop()

# Run on first load with the defaults, and again whenever the button is pressed.
if submitted or "lp_result" not in st.session_state:
    pool = df[df["Model_Name"].isin(eligible)]
    st.session_state["lp_result"] = optimize_tokens(pool, in_m * M, out_m * M, budget)
    st.session_state["lp_args"] = (in_m, out_m, budget, len(pool))

res = st.session_state["lp_result"]
a_in, a_out, a_budget, a_n = st.session_state["lp_args"]
st.caption(f"Showing result for: {a_in:,.2f}M input tokens, {a_out:,.2f}M output tokens, "
           f"budget ${a_budget:,.2f}, {a_n} models.")

# ---- Status ----
if res.status == "optimal":
    st.success("Optimization status: **Optimal** — the solver found the minimum-cost allocation.")
elif res.status == "infeasible_budget":
    st.error("Optimization status: **Infeasible (budget too low)**")
    st.write(res.message)
elif res.status == "infeasible_capacity":
    st.error("Optimization status: **Infeasible (model capacity too low)**")
    st.write(res.message)
else:
    st.error("Optimization status: **Not solved**")
    st.write(res.message)

if not res.success:
    st.stop()

# ---- Results ----
kpi_row([
    ("Minimum total cost", format_usd(res.total_cost), "optimal solution"),
    ("Remaining budget", format_usd(res.remaining_budget), f"of ${a_budget:,.2f}"),
    ("Models used", str(len(res.allocation)), f"of {a_n} allowed"),
])
st.write("")

alloc = res.allocation
st.subheader("Recommended allocation")
st.dataframe(alloc, hide_index=True, column_config={
    "Model_Name": "Model",
    "Input_Tokens": st.column_config.NumberColumn("Input tokens", format="localized"),
    "Output_Tokens": st.column_config.NumberColumn("Output tokens", format="localized"),
    "Input_Cost_USD": st.column_config.NumberColumn("Input cost", format="$%.4f"),
    "Output_Cost_USD": st.column_config.NumberColumn("Output cost", format="$%.4f"),
    "Total_Cost_USD": st.column_config.NumberColumn("Total cost", format="$%.4f"),
})

fig = go.Figure()
fig.add_bar(x=alloc["Model_Name"], y=alloc["Input_Tokens"] / M, name="Input tokens", marker_color="#4C78A8",
            hovertemplate="%{x}<br>%{y:,.2f}M input tokens<extra></extra>")
fig.add_bar(x=alloc["Model_Name"], y=alloc["Output_Tokens"] / M, name="Output tokens", marker_color="#B83280",
            hovertemplate="%{x}<br>%{y:,.2f}M output tokens<extra></extra>")
fig.update_layout(barmode="group", title="Token allocation per recommended model",
                  yaxis_title="Millions of tokens")
st.plotly_chart(style_plot(fig, 400))

st.subheader("Constraint verification")
st.caption("Each constraint is re-checked on the returned solution, independent of the solver.")
checks = [dict(c, Result="✅ Passed" if c["Passed"] else "❌ Violated") for c in res.checks]
st.dataframe([{k: v for k, v in c.items() if k != "Passed"} for c in checks], hide_index=True)

if len(alloc):
    st.caption(f"Cost check: Σ(tokens/1M × price) = ${res.total_cost:,.4f}. Total tokens bought: "
               f"{format_tokens(alloc['Input_Tokens'].sum())} input, {format_tokens(alloc['Output_Tokens'].sum())} output.")
