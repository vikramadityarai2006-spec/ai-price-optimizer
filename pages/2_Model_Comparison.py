"""Page 2 - Model price comparison: search, filter, sort and compare models."""
import plotly.express as px
import streamlit as st

from models.clustering import run_kmeans
from utils.calculations import add_estimated_cost, format_tokens
from utils.data_loader import get_data
from utils.ui import CATEGORY_COLORS, CATEGORY_ORDER, setup_page, sidebar_status, style_plot

setup_page("Model Comparison", "🔍")
df = get_data()
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

st.title("Model price comparison")

# Price category comes from K-Means (page 4), calculated live from the dataset.
try:
    df = run_kmeans(df).data[df.columns.tolist() + ["Category"]]
except ValueError as e:
    df["Category"] = "n/a"
    st.warning(f"Price categories unavailable: {e}")

with st.sidebar:
    st.header("Workload for estimated cost")
    in_tokens = st.number_input("Input tokens", min_value=0, value=1_000_000, step=100_000)
    out_tokens = st.number_input("Output tokens", min_value=0, value=500_000, step=100_000)
    st.caption(f"Estimating {format_tokens(in_tokens)} in / {format_tokens(out_tokens)} out.")

df = add_estimated_cost(df, in_tokens, out_tokens)

# ---- Filters ----
f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
search = f1.text_input("Search model name", placeholder="e.g. Haiku, Flash, Grok")
providers = f2.multiselect("Provider", sorted(df["Provider"].unique()))
cats = f3.multiselect("Price category", [c for c in CATEGORY_ORDER if c in df["Category"].unique()])
sort_by = f4.selectbox("Sort by", ["Estimated cost", "Input price", "Output price", "Model name"])
ascending = st.toggle("Ascending (cheapest first)", value=True)

view = df.copy()
if search.strip():
    view = view[view["Model_Name"].str.contains(search.strip(), case=False, regex=False)]
if providers:
    view = view[view["Provider"].isin(providers)]
if cats:
    view = view[view["Category"].isin(cats)]
sort_col = {"Estimated cost": "Estimated_Cost_USD", "Input price": IN,
            "Output price": OUT, "Model name": "Model_Name"}[sort_by]
view = view.sort_values(sort_col, ascending=ascending).reset_index(drop=True)

st.caption(f"Showing {len(view)} of {len(df)} models.")
if view.empty:
    st.info("No models match these filters. Clear the search or filters to see all models.")
    st.stop()

st.dataframe(
    view[["Provider", "Model_Name", IN, OUT, "Estimated_Cost_USD", "Category", "Price_Status"]],
    hide_index=True,
    column_config={
        "Model_Name": "Model",
        IN: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
        OUT: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
        "Estimated_Cost_USD": st.column_config.NumberColumn("Estimated cost", format="$%.4f",
                                                            help="For the workload in the sidebar"),
        "Price_Status": "Price status",
    },
)

# ---- Cheapest options ----
st.subheader("Cheapest options for this workload")
top = view.nsmallest(5, "Estimated_Cost_USD")
cols = st.columns(len(top))
for col, (_, r) in zip(cols, top.iterrows()):
    col.metric(r["Model_Name"], f"${r['Estimated_Cost_USD']:,.4f}", r["Provider"], delta_color="off")

# ---- Multi-model compare ----
st.subheader("Compare selected models")
picked = st.multiselect("Pick two or more models", df["Model_Name"].tolist(),
                        default=top["Model_Name"].head(3).tolist())
if len(picked) < 2:
    st.info("Select at least two models to compare them.")
else:
    cmp = df[df["Model_Name"].isin(picked)]
    long = cmp.melt(id_vars=["Model_Name", "Provider"], value_vars=[IN, OUT],
                    var_name="Type", value_name="Price")
    long["Type"] = long["Type"].map({IN: "Input", OUT: "Output"})
    fig = px.bar(long, x="Model_Name", y="Price", color="Type", barmode="group",
                 color_discrete_sequence=["#4C78A8", "#B83280"],
                 labels={"Price": "USD per 1M tokens", "Model_Name": ""}, hover_data=["Provider"])
    a, b = st.columns([3, 2])
    a.plotly_chart(style_plot(fig, 380))
    b.dataframe(cmp[["Model_Name", IN, OUT, "Estimated_Cost_USD", "Category"]].sort_values("Estimated_Cost_USD"),
                hide_index=True,
                column_config={IN: st.column_config.NumberColumn("In $", format="$%.2f"),
                               OUT: st.column_config.NumberColumn("Out $", format="$%.2f"),
                               "Estimated_Cost_USD": st.column_config.NumberColumn("Est. cost", format="$%.4f")})
    cheapest = cmp.loc[cmp["Estimated_Cost_USD"].idxmin()]
    priciest = cmp.loc[cmp["Estimated_Cost_USD"].idxmax()]
    if priciest["Estimated_Cost_USD"] > 0:
        st.success(f"For this workload, {cheapest['Model_Name']} is the cheapest of your selection at "
                   f"${cheapest['Estimated_Cost_USD']:,.4f}, "
                   f"{priciest['Estimated_Cost_USD'] / max(cheapest['Estimated_Cost_USD'], 1e-12):,.1f}x "
                   f"less than {priciest['Model_Name']} (${priciest['Estimated_Cost_USD']:,.4f}).")
