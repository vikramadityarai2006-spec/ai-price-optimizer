"""Page 1 - Dashboard: headline numbers and price charts, all computed from the dataset."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.calculations import format_usd
from utils.data_loader import get_data
from utils.ui import PROVIDER_COLORS, kpi_row, setup_page, sidebar_status, style_plot

setup_page("Dashboard", "📊")
df = get_data()
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"

st.title("Dashboard")
st.caption("Everything on this page is calculated from the active dataset.")


def cheapest(col: str) -> tuple[str, str]:
    """Cheapest model on `col` and a price line that mentions ties."""
    low = df[col].min()
    names = df.loc[df[col] == low, "Model_Name"].tolist()
    tie = f" · tied with {len(names) - 1} more" if len(names) > 1 else ""
    return names[0], format_usd(low) + tie


c_in, p_in = cheapest(IN)
c_out, p_out = cheapest(OUT)
kpi_row([
    ("Total AI models", str(len(df)), ""),
    ("Total providers", str(df["Provider"].nunique()), ""),
    ("Cheapest input", c_in, f"{p_in} per 1M tokens"),
    ("Cheapest output", c_out, f"{p_out} per 1M tokens"),
    ("Average input price", format_usd(df[IN].mean()), "per 1M tokens"),
    ("Average output price", format_usd(df[OUT].mean()), "per 1M tokens"),
])
st.write("")

left, right = st.columns(2)
for col, price_col, title in ((left, IN, "Input token price (USD per 1M)"),
                              (right, OUT, "Output token price (USD per 1M)")):
    d = df.sort_values(price_col)
    fig = px.bar(d, x=price_col, y="Model_Name", color="Provider", orientation="h",
                 color_discrete_map=PROVIDER_COLORS, title=title,
                 labels={price_col: "USD per 1M tokens", "Model_Name": ""},
                 hover_data={"Provider": True, price_col: ":.2f"})
    fig.update_yaxes(categoryorder="total ascending")
    col.plotly_chart(style_plot(fig, 560))

st.subheader("Provider-wise comparison")
prov = df.groupby("Provider").agg(
    Models=("Model_Name", "count"),
    Avg_Input=(IN, "mean"), Avg_Output=(OUT, "mean"),
    Min_Input=(IN, "min"), Min_Output=(OUT, "min"),
).reset_index()
long = prov.melt(id_vars="Provider", value_vars=["Avg_Input", "Avg_Output"],
                 var_name="Type", value_name="Price")
long["Type"] = long["Type"].map({"Avg_Input": "Average input", "Avg_Output": "Average output"})
g1, g2 = st.columns([3, 2])
fig = px.bar(long, x="Provider", y="Price", color="Type", barmode="group",
             color_discrete_sequence=["#4C78A8", "#B83280"],
             labels={"Price": "USD per 1M tokens"}, title="Average price by provider")
g1.plotly_chart(style_plot(fig, 380))
g2.dataframe(
    prov.rename(columns={"Avg_Input": "Avg input $", "Avg_Output": "Avg output $",
                         "Min_Input": "Min input $", "Min_Output": "Min output $"}),
    hide_index=True,
    column_config={c: st.column_config.NumberColumn(format="$%.2f")
                   for c in ["Avg input $", "Avg output $", "Min input $", "Min output $"]})

st.subheader("Model pricing overview")
ov = df.assign(Combined=df[IN] + df[OUT]).sort_values("Combined")
ov_long = ov.melt(id_vars=["Model_Name", "Provider"], value_vars=[IN, OUT],
                  var_name="Type", value_name="Price")
ov_long["Type"] = ov_long["Type"].map({IN: "Input", OUT: "Output"})
fig = px.bar(ov_long, x="Model_Name", y="Price", color="Type", barmode="stack",
             color_discrete_sequence=["#4C78A8", "#B83280"],
             category_orders={"Model_Name": ov["Model_Name"].tolist()},
             labels={"Price": "Input + output USD per 1M", "Model_Name": ""},
             hover_data=["Provider"])
st.plotly_chart(style_plot(fig, 430))
