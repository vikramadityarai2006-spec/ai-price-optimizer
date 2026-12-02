"""Page 4 - Model Performance Comparison: Dataset Benchmarking, Radar, K-Means & Live API."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.live_benchmark import DEFAULT_API_MODELS, resolve_api_key, run_live_prompt
from models.tasks import TASK_NAMES
from utils.calculations import TOKENS_PER_UNIT, format_tokens, format_usd
from utils.data_loader import get_analysis_context, get_benchmarks, get_data, get_merged_catalog
from utils.ui import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    PROVIDER_COLORS,
    chip,
    kpi_row,
    page_header,
    safe_page_link,
    setup_page,
    sidebar_status,
    style_plot,
    workflow_stepper,
)

setup_page("Model Comparison", "⚖️")
df = get_data()
bench_df = get_benchmarks()
catalog = get_merged_catalog(df, bench_df)
sidebar_status(df)

ctx = get_analysis_context()
page_header(
    eyebrow="Step 3 · Performance Benchmarking",
    title="Model performance comparison",
    subtitle="Evaluate models across 8 parameters: Accuracy, Response Speed, Input Cost, Output Cost, Context Window, Coding, Reasoning, and Cost Efficiency.",
    badge=f"Synced: {ctx.get('source_label', 'Custom')}" if ctx else "Dataset + Optional Live API",
)
workflow_stepper(3)

default_task_idx = TASK_NAMES.index(ctx["task"]) if ctx and ctx.get("task") in TASK_NAMES else 0
default_in = int(ctx["input_tokens"]) if ctx else 10_000
default_out = int(ctx["output_tokens"]) if ctx else 1_000
by_prov = ctx.get("input_tokens_by_provider", {}) if ctx else {}

tab_dataset, tab_live, tab_clusters = st.tabs([
    "Dataset-Based Comparison",
    "Live API Comparison (Optional)",
    "K-Means Price Tiers (Practical 2)",
])

with tab_dataset:
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 1, 1, 3])
        task_name = c1.selectbox("Task context", TASK_NAMES, index=default_task_idx)
        in_tok = int(c2.number_input("Input tokens", min_value=0, value=default_in, step=1_000))
        out_tok = int(c3.number_input("Output tokens", min_value=0, value=default_out, step=200))
        all_models = catalog["Model_Name"].tolist()
        default_picks = [
            m for m in ("GPT-6.2 Sol", "Claude Sonnet 5.5", "Gemini 4 Hydrogen", "Grok 4.3")
            if m in all_models
        ]
        if len(default_picks) < 2:
            default_picks = all_models[:4]
        selected_models = c4.multiselect("Select models to compare", all_models, default=default_picks)

    work = catalog.copy()
    work["Input_Tokens"] = work["Provider"].map(
        lambda p: int(by_prov.get(p, in_tok)) if ctx and in_tok == default_in and by_prov else in_tok
    )
    work["Output_Tokens"] = out_tok
    work["Estimated_Cost_USD"] = (
        (work["Input_Tokens"] * work["Input_Price_Per_1M_Tokens"])
        + (work["Output_Tokens"] * work["Output_Price_Per_1M_Tokens"])
    ) / TOKENS_PER_UNIT

    lo_c, hi_c = float(work["Estimated_Cost_USD"].min()), float(work["Estimated_Cost_USD"].max())
    work["Cost_Efficiency_Score"] = (
        100.0 if hi_c <= lo_c else 100.0 * (hi_c - work["Estimated_Cost_USD"]) / (hi_c - lo_c)
    )
    work["Overall_Scorecard"] = (
        work["Accuracy_Score"]
        + work["Speed_Score"]
        + work["Coding_Score"]
        + work["Reasoning_Score"]
        + work["Cost_Efficiency_Score"]
    ) / 5.0

    best_acc = work.loc[work["Accuracy_Score"].idxmax(), "Model_Name"]
    best_spd = work.loc[work["Speed_Score"].idxmax(), "Model_Name"]
    best_cod = work.loc[work["Coding_Score"].idxmax(), "Model_Name"]
    best_cost = work.loc[work["Estimated_Cost_USD"].idxmin(), "Model_Name"]

    kpi_row([
        ("Accuracy leader", str(best_acc), f"{work['Accuracy_Score'].max():.0f} / 100"),
        ("Speed leader", str(best_spd), f"{work['Speed_Score'].max():.0f} / 100"),
        ("Coding leader", str(best_cod), f"{work['Coding_Score'].max():.0f} / 100"),
        ("Lowest workload cost", str(best_cost), format_usd(float(work["Estimated_Cost_USD"].min()))),
    ])

    view = work[work["Model_Name"].isin(selected_models)] if selected_models else work
    if view.empty:
        st.warning("Select at least one model above to inspect charts and specifications.")
    else:
        st.write("")
        r_col, b_col = st.columns([6, 6], gap="large")
        with r_col:
            radar_metrics = [
                ("Accuracy", "Accuracy_Score"),
                ("Speed", "Speed_Score"),
                ("Coding", "Coding_Score"),
                ("Reasoning", "Reasoning_Score"),
                ("Document", "Document_Score"),
                ("Cost Efficiency", "Cost_Efficiency_Score"),
            ]
            fig_radar = go.Figure()
            for _, row in view.head(6).iterrows():
                vals = [float(row[col]) for _, col in radar_metrics]
                labels = [lbl for lbl, _ in radar_metrics]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=labels + [labels[0]],
                        fill="toself",
                        name=row["Model_Name"],
                        opacity=0.62,
                    )
                )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title="Multi-parameter radar (0–100)",
            )
            st.plotly_chart(style_plot(fig_radar, 420), width="stretch")

        with b_col:
            perf_long = view.melt(
                id_vars="Model_Name",
                value_vars=["Accuracy_Score", "Coding_Score", "Reasoning_Score", "Cost_Efficiency_Score"],
                var_name="Metric",
                value_name="Score",
            )
            perf_long["Metric"] = perf_long["Metric"].map({
                "Accuracy_Score": "Accuracy",
                "Coding_Score": "Coding",
                "Reasoning_Score": "Reasoning",
                "Cost_Efficiency_Score": "Cost Efficiency",
            })
            fig_perf = px.bar(
                perf_long,
                x="Model_Name",
                y="Score",
                color="Metric",
                barmode="group",
                title=f"Benchmark & efficiency scorecard ({task_name})",
                labels={"Score": "Score (0–100)", "Model_Name": ""},
            )
            st.plotly_chart(style_plot(fig_perf, 420), width="stretch")

        c_col, s_col = st.columns([6, 6], gap="large")
        with c_col:
            fig_cost = px.bar(
                view.sort_values("Estimated_Cost_USD"),
                x="Estimated_Cost_USD",
                y="Model_Name",
                color="Provider",
                orientation="h",
                color_discrete_map=PROVIDER_COLORS,
                title=f"Estimated cost ({format_tokens(in_tok)} in / {format_tokens(out_tok)} out)",
                labels={"Estimated_Cost_USD": "Estimated cost (USD)", "Model_Name": ""},
            )
            fig_cost.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(style_plot(fig_cost, 360), width="stretch")

        with s_col:
            fig_spd = px.bar(
                view.sort_values("Speed_Score"),
                x="Speed_Score",
                y="Model_Name",
                color="Provider",
                orientation="h",
                color_discrete_map=PROVIDER_COLORS,
                title="Response speed score (hover for measured tok/s)",
                labels={"Speed_Score": "Speed score (0–100)", "Model_Name": ""},
                hover_data={"Measured_TPS": True},
            )
            fig_spd.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(style_plot(fig_spd, 360), width="stretch")

        with st.expander("Full 8-parameter specification & benchmark table", expanded=True):
            st.dataframe(
                view[[
                    "Provider",
                    "Model_Name",
                    "Display_Tier",
                    "Accuracy_Score",
                    "Speed_Score",
                    "Measured_TPS",
                    "Coding_Score",
                    "Reasoning_Score",
                    "Cost_Efficiency_Score",
                    "Input_Price_Per_1M_Tokens",
                    "Output_Price_Per_1M_Tokens",
                    "Estimated_Cost_USD",
                    "Context_Window_Tokens",
                    "Overall_Scorecard",
                    "Score_Basis",
                ]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Model_Name": "Model",
                    "Display_Tier": "Tier",
                    "Accuracy_Score": st.column_config.NumberColumn("Accuracy", format="%.1f"),
                    "Speed_Score": st.column_config.NumberColumn("Speed", format="%.1f"),
                    "Measured_TPS": st.column_config.NumberColumn("Tok/s", format="%.0f"),
                    "Coding_Score": st.column_config.NumberColumn("Coding", format="%.1f"),
                    "Reasoning_Score": st.column_config.NumberColumn("Reasoning", format="%.1f"),
                    "Cost_Efficiency_Score": st.column_config.NumberColumn("Cost eff.", format="%.1f"),
                    "Input_Price_Per_1M_Tokens": st.column_config.NumberColumn("In $/1M", format="$%.2f"),
                    "Output_Price_Per_1M_Tokens": st.column_config.NumberColumn("Out $/1M", format="$%.2f"),
                    "Estimated_Cost_USD": st.column_config.NumberColumn("Est. $", format="$%.6f"),
                    "Context_Window_Tokens": st.column_config.NumberColumn("Context", format="%d"),
                    "Overall_Scorecard": st.column_config.NumberColumn("Scorecard", format="%.1f"),
                    "Score_Basis": "Basis",
                },
            )

        safe_page_link("pages/5_Budget_Optimizer.py", label="Next: Budget Optimizer →", icon="🎯")

with tab_live:
    with st.container(border=True):
        st.subheader("Live API benchmark (optional)")
        st.caption(
            "Strictly separated from dataset-based benchmarks. Sends your test prompt only to providers "
            "with credentials configured in Settings, environment variables, or Streamlit secrets."
        )
        session_keys = st.session_state.get("api_keys", {})
        avail_providers = {p: bool(resolve_api_key(p, session_keys)) for p in DEFAULT_API_MODELS}
        st.caption(
            "**Credentials:** "
            + " · ".join(f"{p}: {'Ready' if ok else 'Not set'}" for p, ok in avail_providers.items())
        )

        l1, l2 = st.columns([2, 1])
        test_prompt = l1.text_area(
            "Identical test prompt",
            value="In two concise sentences, explain why linear programming helps optimize AI token budgets.",
            height=90,
        )
        kw_raw = l2.text_input("Quality check keywords (comma-separated)", value="cost, constraint")
        keywords = [k.strip() for k in kw_raw.split(",") if k.strip()]

        chosen_provs = st.multiselect(
            "Providers to test live",
            list(DEFAULT_API_MODELS.keys()),
            default=[p for p, ok in avail_providers.items() if ok],
        )
        custom_ids = {}
        if chosen_provs:
            id_cols = st.columns(len(chosen_provs))
            for col, prov in zip(id_cols, chosen_provs):
                custom_ids[prov] = col.text_input(f"{prov} model ID", value=DEFAULT_API_MODELS[prov])

        if st.button("Run live API comparison", type="primary"):
            if not chosen_provs:
                st.warning("Select at least one provider with a configured key (see Settings).")
            else:
                live_rows = []
                with st.spinner("Calling selected provider APIs..."):
                    for prov in chosen_provs:
                        key = resolve_api_key(prov, session_keys)
                        prov_prices = df[df["Provider"] == prov]
                        p_in = float(prov_prices["Input_Price_Per_1M_Tokens"].median()) if not prov_prices.empty else None
                        p_out = float(prov_prices["Output_Price_Per_1M_Tokens"].median()) if not prov_prices.empty else None
                        live_rows.append(
                            run_live_prompt(
                                provider=prov,
                                model_id=custom_ids[prov],
                                prompt=test_prompt,
                                api_key=key,
                                input_price_per_1m=p_in,
                                output_price_per_1m=p_out,
                                expected_keywords=keywords,
                            )
                        )
                out_rows = [
                    {
                        "Provider": r.provider,
                        "API model ID": r.model_id,
                        "Status": "OK" if r.success else f"Error: {r.error}",
                        "Actual input tokens": r.input_tokens if r.input_tokens is not None else "—",
                        "Actual output tokens": r.output_tokens if r.output_tokens is not None else "—",
                        "Latency (s)": r.latency_sec if r.latency_sec is not None else "—",
                        "Est. API cost": format_usd(r.estimated_cost_usd) if r.estimated_cost_usd is not None else "—",
                        "Quality check": r.quality_note or "—",
                    }
                    for r in live_rows
                ]
                st.dataframe(pd.DataFrame(out_rows), hide_index=True, width="stretch")
                for r in live_rows:
                    if r.success and r.response_preview:
                        with st.expander(f"Live output — {r.provider} ({r.model_id})"):
                            st.write(r.response_preview)

with tab_clusters:
    st.subheader("K-Means price categorization (Practical 2)")
    st.caption(
        "`StandardScaler` + `KMeans(n_clusters=3, random_state=42, n_init=10)` groups models into "
        "Budget, Mid-Range (Balanced), and Premium based on input & output token prices."
    )
    try:
        from models.clustering import IN_COL, OUT_COL, run_kmeans

        km = run_kmeans(df)
    except (ValueError, ImportError, OSError) as exc:
        st.error(f"Cannot run K-Means: {exc}")
    else:
        cent = km.centroids
        c_cols = st.columns(3)
        for col, (_, r) in zip(c_cols, cent.iterrows()):
            with col:
                with st.container(border=True):
                    st.markdown(
                        f"{chip(r['Category'])} &nbsp; **{int(r['Models'])} models**<br>"
                        f"Avg input: **${r['Avg_Input_Price']:,.2f}** · Avg output: **${r['Avg_Output_Price']:,.2f}**<br>"
                        f"Avg combined: **${r['Avg_Combined_Price']:,.2f}**",
                        unsafe_allow_html=True,
                    )
        fig_km = px.scatter(
            km.data,
            x=IN_COL,
            y=OUT_COL,
            color="Category",
            hover_name="Model_Name",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"Category": CATEGORY_ORDER},
            labels={IN_COL: "Input price ($ / 1M)", OUT_COL: "Output price ($ / 1M)"},
            title="Model price clusters & centroids",
        )
        fig_km.update_traces(marker=dict(size=12))
        fig_km.add_trace(
            go.Scatter(
                x=cent["Avg_Input_Price"],
                y=cent["Avg_Output_Price"],
                mode="markers",
                name="Centroid",
                marker=dict(symbol="x", size=15, color="#F8FAFC", line=dict(width=2)),
            )
        )
        st.plotly_chart(style_plot(fig_km, 420), width="stretch")
