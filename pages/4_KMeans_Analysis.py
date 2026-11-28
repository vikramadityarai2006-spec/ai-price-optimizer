"""Page 4 - K-Means clustering analysis (Practical 2)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.clustering import IN_COL, OUT_COL, explain_model, run_kmeans
from utils.data_loader import get_data
from utils.ui import CATEGORY_COLORS, CATEGORY_ORDER, chip, kpi_row, setup_page, sidebar_status, style_plot

setup_page("K-Means Analysis", "🧩")
df = get_data()
sidebar_status(df)

st.title("K-Means clustering analysis")
st.caption("Groups models by price into Budget, Mid-Range and Premium. Nothing is assigned by hand.")

try:
    result = run_kmeans(df)
except ValueError as e:
    st.error(f"Cannot run K-Means: {e}")
    st.stop()

data = result.data

with st.expander("How this works (for viva)", expanded=False):
    st.markdown(
        "1. **Features:** each model is a point (input price, output price).\n"
        "2. **StandardScaler:** rescales each feature to mean 0 and standard deviation 1, so a large "
        "output price doesn't dominate the distance calculation: z = (x − mean) / std.\n"
        "3. **KMeans(n_clusters=3, random_state=42, n_init=10):** picks 3 centroids, assigns every model to "
        "its nearest centroid, moves centroids to the group averages and repeats until stable. "
        "`random_state=42` makes it repeatable; `n_init=10` tries 10 starts and keeps the best.\n"
        "4. **Why 3 clusters?** It matches the three pricing tiers we want to describe: Budget, Mid-Range, Premium.\n"
        "5. **Naming clusters:** cluster numbers (0, 1, 2) are arbitrary. We convert each centroid back to dollars "
        "and rank the centroids by average combined price (input + output): lowest = Budget, middle = Mid-Range, "
        "highest = Premium.")

st.subheader("1. Features and scaling")
scaled = pd.DataFrame({
    "Model": data["Model_Name"],
    "Input price": data[IN_COL], "Output price": data[OUT_COL],
    "Input (scaled)": (data[IN_COL] - result.scaler_mean[0]) / result.scaler_std[0],
    "Output (scaled)": (data[OUT_COL] - result.scaler_mean[1]) / result.scaler_std[1],
})
a, b = st.columns([2, 3])
a.markdown(
    f"**Features:** `{IN_COL}`, `{OUT_COL}`  \n"
    f"**Mean (input / output):** ${result.scaler_mean[0]:,.2f} / ${result.scaler_mean[1]:,.2f}  \n"
    f"**Std (input / output):** ${result.scaler_std[0]:,.2f} / ${result.scaler_std[1]:,.2f}  \n"
    f"**Inertia (sum of squared distances to centroids):** {result.inertia:,.3f}")
with b.expander("Show scaled feature values"):
    st.dataframe(scaled.round(3), hide_index=True)

st.subheader("2. Clusters found")
cent = result.centroids
cols = st.columns(3)
for col, (_, r) in zip(cols, cent.iterrows()):
    col.markdown(
        f"{chip(r['Category'])}<br>**{int(r['Models'])} models**<br>"
        f"avg input ${r['Avg_Input_Price']:,.2f} · avg output ${r['Avg_Output_Price']:,.2f}<br>"
        f"avg combined **${r['Avg_Combined_Price']:,.2f}**<br>"
        f"<span style='opacity:.6;font-size:.8rem'>raw K-Means cluster id: {int(r['Cluster'])}</span>",
        unsafe_allow_html=True)

st.write("")
fig = px.scatter(data, x=IN_COL, y=OUT_COL, color="Category", hover_name="Model_Name",
                 hover_data={"Provider": True, "Combined_Price": ":.2f", IN_COL: ":.2f", OUT_COL: ":.2f",
                             "Category": False},
                 color_discrete_map=CATEGORY_COLORS, category_orders={"Category": CATEGORY_ORDER},
                 labels={IN_COL: "Input price (USD per 1M tokens)", OUT_COL: "Output price (USD per 1M tokens)"},
                 title="Models by price, coloured by K-Means cluster")
fig.update_traces(marker=dict(size=13, line=dict(width=1, color="rgba(0,0,0,.4)")))
fig.add_trace(go.Scatter(
    x=cent["Avg_Input_Price"], y=cent["Avg_Output_Price"], mode="markers", name="Centroid",
    marker=dict(symbol="x", size=16, color="rgba(128,128,128,1)", line=dict(width=2)),
    text=cent["Category"], hovertemplate="%{text} centroid<br>in $%{x:.2f} / out $%{y:.2f}<extra></extra>"))
st.plotly_chart(style_plot(fig, 520))
st.caption("Hover over a point for the model name. Large X marks are the cluster centroids.")

st.subheader("3. Cluster assignments")
show = data[["Provider", "Model_Name", IN_COL, OUT_COL, "Combined_Price", "Category", "Cluster"]]
show = show.sort_values(["Combined_Price", "Model_Name"])
st.dataframe(show, hide_index=True, column_config={
    "Model_Name": "Model", "Cluster": "Raw cluster id",
    IN_COL: st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
    OUT_COL: st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
    "Combined_Price": st.column_config.NumberColumn("Combined $", format="$%.2f")})

st.subheader("4. Why does a model belong to its cluster?")
choice = st.selectbox("Choose a model", data["Model_Name"].tolist())
r = data[data["Model_Name"] == choice].iloc[0]
st.markdown(f"{chip(r['Category'])} &nbsp; {explain_model(r, result)}", unsafe_allow_html=True)
dist = pd.DataFrame({"Category": CATEGORY_ORDER,
                     "Distance to centroid (scaled units)": [r[f"Dist_{c}"] for c in CATEGORY_ORDER]})
st.dataframe(dist.round(3), hide_index=True)
st.caption("K-Means assigns each model to the centroid with the smallest distance.")
