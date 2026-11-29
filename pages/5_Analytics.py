"""Page 5 - Analytics: Practical 2 (K-Means) and Practical 8 (Linear Programming)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.clustering import IN_COL, OUT_COL, explain_model, run_kmeans
from models.optimization import optimize_tokens
from utils.calculations import format_tokens, format_usd
from utils.data_loader import get_analysis_context, get_data
from utils.ui import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    chip,
    kpi_row,
    setup_page,
    sidebar_status,
    style_plot,
)

setup_page("Analytics", "🧩")
df = get_data()
sidebar_status(df)

M = 1_000_000

st.title("Academic ML analytics")
st.caption(
    "Implements the two required syllabus techniques separately from the file-analysis workflow: "
    "K-Means Clustering (Practical 2) and Linear Programming (Practical 8)."
)

tab_kmeans, tab_lp = st.tabs([
    "Model Groups (K-Means)",
    "Budget Planner (Linear Programming)",
])

with tab_kmeans:
    st.subheader("Practical 2 — K-Means price clustering")
    st.caption("Groups models by (input price, output price) into Budget, Mid-Range and Premium.")

    try:
        result = run_kmeans(df)
    except ValueError as exc:
        st.error(f"Cannot run K-Means: {exc}")
    else:
        data = result.data

        with st.expander("How K-Means works (for viva)", expanded=False):
            st.markdown(
                "1. **Features:** Each model is a point `(input price, output price)`.\n"
                "2. **StandardScaler:** Rescales both prices to mean 0 and std 1 (`z = (x - mean) / std`) "
                "so larger output prices do not dominate Euclidean distance.\n"
                "3. **KMeans(n_clusters=3, random_state=42, n_init=10):** Finds 3 price groups.\n"
                "4. **Naming clusters:** Raw cluster IDs (`0, 1, 2`) are arbitrary, so centroids are "
                "converted back to USD and ranked by average combined price: lowest = **Budget**, "
                "middle = **Mid-Range**, highest = **Premium**."
            )

        scaled = pd.DataFrame({
            "Model": data["Model_Name"],
            "Input price": data[IN_COL],
            "Output price": data[OUT_COL],
            "Input (scaled)": (data[IN_COL] - result.scaler_mean[0]) / result.scaler_std[0],
            "Output (scaled)": (data[OUT_COL] - result.scaler_mean[1]) / result.scaler_std[1],
        })
        a, b = st.columns([2, 3])
        a.markdown(
            f"**Features:** `{IN_COL}`, `{OUT_COL}`  \n"
            f"**Mean (in / out):** ${result.scaler_mean[0]:,.2f} / ${result.scaler_mean[1]:,.2f}  \n"
            f"**Std (in / out):** ${result.scaler_std[0]:,.2f} / ${result.scaler_std[1]:,.2f}  \n"
            f"**Inertia:** {result.inertia:,.3f}"
        )
        with b.expander("Show scaled feature values"):
            st.dataframe(scaled.round(3), hide_index=True)

        cent = result.centroids
        cols = st.columns(3)
        for col, (_, r) in zip(cols, cent.iterrows()):
            col.markdown(
                f"{chip(r['Category'])}<br>**{int(r['Models'])} models**<br>"
                f"avg input ${r['Avg_Input_Price']:,.2f} · avg output ${r['Avg_Output_Price']:,.2f}<br>"
                f"avg combined **${r['Avg_Combined_Price']:,.2f}**<br>"
                f"<span style='opacity:.6;font-size:.8rem'>raw cluster id: {int(r['Cluster'])}</span>",
                unsafe_allow_html=True,
            )

        st.write("")
        fig = px.scatter(
            data,
            x=IN_COL,
            y=OUT_COL,
            color="Category",
            hover_name="Model_Name",
            hover_data={
                "Provider": True,
                "Combined_Price": ":.2f",
                IN_COL: ":.2f",
                OUT_COL: ":.2f",
                "Category": False,
            },
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"Category": CATEGORY_ORDER},
            labels={IN_COL: "Input price (USD / 1M)", OUT_COL: "Output price (USD / 1M)"},
            title="Models by price, coloured by K-Means cluster",
        )
        fig.update_traces(marker=dict(size=13, line=dict(width=1, color="rgba(0,0,0,.35)")))
        fig.add_trace(
            go.Scatter(
                x=cent["Avg_Input_Price"],
                y=cent["Avg_Output_Price"],
                mode="markers",
                name="Centroid",
                marker=dict(symbol="x", size=16, color="#111827", line=dict(width=2)),
                text=cent["Category"],
                hovertemplate="%{text} centroid<br>in $%{x:.2f} / out $%{y:.2f}<extra></extra>",
            )
        )
        st.plotly_chart(style_plot(fig, 480), use_container_width=True)

        show = data[
            ["Provider", "Model_Name", IN_COL, OUT_COL, "Combined_Price", "Category", "Cluster"]
        ].sort_values(["Combined_Price", "Model_Name"])
        st.dataframe(
            show,
            hide_index=True,
            column_config={
                "Model_Name": "Model",
                "Cluster": "Raw cluster id",
                IN_COL: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
                OUT_COL: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
                "Combined_Price": st.column_config.NumberColumn("Combined $", format="$%.2f"),
            },
        )

        choice = st.selectbox("Inspect cluster assignment for a model", data["Model_Name"].tolist())
        chosen_row = data[data["Model_Name"] == choice].iloc[0]
        st.markdown(f"{chip(chosen_row['Category'])} &nbsp; {explain_model(chosen_row, result)}", unsafe_allow_html=True)
        dist = pd.DataFrame({
            "Category": CATEGORY_ORDER,
            "Distance to centroid (scaled units)": [chosen_row[f"Dist_{c}"] for c in CATEGORY_ORDER],
        })
        st.dataframe(dist.round(3), hide_index=True)


with tab_lp:
    st.subheader("Practical 8 — Linear Programming budget planner")
    st.caption(
        "Uses `scipy.optimize.linprog` (HiGHS) to find the cheapest token allocation across models "
        "within capacity and monthly budget constraints."
    )

    with st.expander("How Linear Programming works (for viva)"):
        n = len(df)
        st.markdown(
            f"- **Decision variables (millions of tokens):** `x_i` (input) and `y_i` (output) for each of the "
            f"{n} models ({2 * n} variables).\n"
            "- **Objective:** Minimise `Σ(in_price_i × x_i) + Σ(out_price_i × y_i)`.\n"
            "- **Constraints:** `Σ x_i ≥ D_in`, `Σ y_i ≥ D_out`, `total cost ≤ budget`, and "
            "`0 ≤ x_i ≤ cap_in_i`, `0 ≤ y_i ≤ cap_out_i`.\n"
            "- **Note:** `Maximum_*_Tokens` are demonstration monthly capacity limits."
        )

    ctx = get_analysis_context()
    default_in_m = 50.0
    default_out_m = 10.0
    use_file_demand = False
    if ctx:
        file_in_m = round(max(0.01, float(ctx["input_tokens"]) / M), 4)
        file_out_m = round(max(0.01, float(ctx["output_tokens"]) / M), 4)
        use_file_demand = st.checkbox(
            f"Use token demand from active workload ({ctx.get('source_label', 'File')}: "
            f"{file_in_m:,.4f}M in / {file_out_m:,.4f}M out)",
            value=False,
        )
        if use_file_demand:
            default_in_m = file_in_m
            default_out_m = file_out_m

    with st.form("lp_form"):
        c1, c2, c3 = st.columns(3)
        in_m = c1.number_input(
            "Required input tokens (millions)",
            min_value=0.0,
            value=float(default_in_m),
            step=1.0 if default_in_m < 10 else 5.0,
            format="%.4f" if use_file_demand else "%.2f",
        )
        out_m = c2.number_input(
            "Required output tokens (millions)",
            min_value=0.0,
            value=float(default_out_m),
            step=0.5 if default_out_m < 10 else 1.0,
            format="%.4f" if use_file_demand else "%.2f",
        )
        budget = c3.number_input("Maximum budget (USD)", min_value=0.0, value=500.0, step=50.0)
        eligible = st.multiselect(
            "Models allowed in the plan",
            df["Model_Name"].tolist(),
            default=df["Model_Name"].tolist(),
        )
        submitted = st.form_submit_button("Run optimization", type="primary")

    if not eligible:
        st.warning("Select at least one model.")
    else:
        pool = df[df["Model_Name"].isin(eligible)]
        lp_sig = (tuple(pool["Model_Name"].tolist()), float(in_m), float(out_m), float(budget), len(df))
        if submitted or "lp_result" not in st.session_state or use_file_demand or st.session_state.get("lp_sig") != lp_sig:
            st.session_state["lp_result"] = optimize_tokens(pool, in_m * M, out_m * M, budget)
            st.session_state["lp_args"] = (in_m, out_m, budget, len(pool))
            st.session_state["lp_sig"] = lp_sig

        res = st.session_state["lp_result"]
        a_in, a_out, a_budget, a_n = st.session_state["lp_args"]
        st.caption(
            f"Showing result for: {a_in:,.4f}M input tokens, {a_out:,.4f}M output tokens, "
            f"budget ${a_budget:,.2f}, {a_n} models."
        )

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

        if res.success:
            kpi_row([
                ("Minimum total cost", format_usd(res.total_cost), "optimal solution"),
                ("Remaining budget", format_usd(res.remaining_budget), f"of ${a_budget:,.2f}"),
                ("Models used", str(len(res.allocation)), f"of {a_n} allowed"),
            ])
            st.write("")

            alloc = res.allocation
            st.dataframe(
                alloc,
                hide_index=True,
                column_config={
                    "Model_Name": "Model",
                    "Input_Tokens": st.column_config.NumberColumn("Input tokens", format="localized"),
                    "Output_Tokens": st.column_config.NumberColumn("Output tokens", format="localized"),
                    "Input_Cost_USD": st.column_config.NumberColumn("Input cost", format="$%.4f"),
                    "Output_Cost_USD": st.column_config.NumberColumn("Output cost", format="$%.4f"),
                    "Total_Cost_USD": st.column_config.NumberColumn("Total cost", format="$%.4f"),
                },
            )

            fig_lp = go.Figure()
            fig_lp.add_bar(
                x=alloc["Model_Name"],
                y=alloc["Input_Tokens"] / M,
                name="Input tokens",
                marker_color="#4C78A8",
            )
            fig_lp.add_bar(
                x=alloc["Model_Name"],
                y=alloc["Output_Tokens"] / M,
                name="Output tokens",
                marker_color="#B83280",
            )
            fig_lp.update_layout(
                barmode="group",
                title="Recommended token allocation per model",
                yaxis_title="Millions of tokens",
            )
            st.plotly_chart(style_plot(fig_lp, 380), use_container_width=True)

            st.subheader("Constraint verification")
            checks = [dict(c, Result="✅ Passed" if c["Passed"] else "❌ Violated") for c in res.checks]
            st.dataframe([{k: v for k, v in c.items() if k != "Passed"} for c in checks], hide_index=True)
            if len(alloc):
                st.caption(
                    f"Verified total: {format_tokens(alloc['Input_Tokens'].sum())} input, "
                    f"{format_tokens(alloc['Output_Tokens'].sum())} output, cost ${res.total_cost:,.4f}."
                )
