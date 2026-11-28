"""Page 3 - Token cost calculator.

Input Cost  = (Input Tokens  / 1,000,000) x Input Price
Output Cost = (Output Tokens / 1,000,000) x Output Price
Total Cost  = Input Cost + Output Cost
"""
import plotly.express as px
import streamlit as st

from utils.calculations import add_estimated_cost, format_tokens, format_usd, total_cost
from utils.data_loader import get_data
from utils.ui import PROVIDER_COLORS, kpi_row, setup_page, sidebar_status, style_plot

setup_page("Token Calculator", "🧮")
df = get_data()
sidebar_status(df)

IN, OUT = "Input_Price_Per_1M_Tokens", "Output_Price_Per_1M_Tokens"
PRESETS = {"100K": 100_000, "500K": 500_000, "1M": 1_000_000, "5M": 5_000_000, "10M": 10_000_000}

st.title("Token cost calculator")

model_name = st.selectbox("AI model", df["Model_Name"].tolist(),
                          format_func=lambda m: f"{m}  ({df.loc[df['Model_Name'] == m, 'Provider'].iloc[0]})")
row = df[df["Model_Name"] == model_name].iloc[0]
st.caption(f"Prices: ${row[IN]:,.2f} per 1M input tokens · ${row[OUT]:,.2f} per 1M output tokens · "
           f"status: {row['Price_Status']}")


def token_picker(label: str, key: str, default: str) -> int:
    """Preset buttons plus a custom option; returns the chosen token count."""
    choice = st.radio(label, list(PRESETS) + ["Custom"], index=list(PRESETS).index(default),
                      horizontal=True, key=f"{key}_choice")
    if choice == "Custom":
        return int(st.number_input(f"Custom {label.lower()}", min_value=0, value=250_000,
                                   step=50_000, key=f"{key}_custom"))
    return PRESETS[choice]


c1, c2 = st.columns(2)
with c1:
    input_tokens = token_picker("Input tokens", "in", "1M")
with c2:
    output_tokens = token_picker("Output tokens", "out", "500K")

if input_tokens == 0 and output_tokens == 0:
    st.info("Choose or enter some tokens to see a cost.")
    st.stop()

result = total_cost(input_tokens, output_tokens, row[IN], row[OUT])
st.write("")
kpi_row([
    ("Input cost", format_usd(result["input_cost"]), f"{format_tokens(input_tokens)} tokens"),
    ("Output cost", format_usd(result["output_cost"]), f"{format_tokens(output_tokens)} tokens"),
    ("Total estimated cost", format_usd(result["total_cost"]), "input + output"),
])

with st.expander("Show the calculation", expanded=True):
    st.markdown(
        f"- Input cost = ({input_tokens:,} / 1,000,000) × ${row[IN]:,.2f} = **${result['input_cost']:,.6f}**\n"
        f"- Output cost = ({output_tokens:,} / 1,000,000) × ${row[OUT]:,.2f} = **${result['output_cost']:,.6f}**\n"
        f"- Total cost = ${result['input_cost']:,.6f} + ${result['output_cost']:,.6f} = "
        f"**${result['total_cost']:,.6f}**")

st.subheader("The same workload on every model")
allm = add_estimated_cost(df, input_tokens, output_tokens).sort_values("Estimated_Cost_USD")
fig = px.bar(allm, x="Estimated_Cost_USD", y="Model_Name", orientation="h", color="Provider",
             color_discrete_map=PROVIDER_COLORS,
             labels={"Estimated_Cost_USD": "Total cost (USD)", "Model_Name": ""})
fig.update_yaxes(categoryorder="total descending")
# Highlight the chosen model with an outline
fig.update_traces(marker_line_width=0)
st.plotly_chart(style_plot(fig, 520))
rank = int((allm["Estimated_Cost_USD"] < result["total_cost"]).sum()) + 1
st.caption(f"{model_name} ranks #{rank} of {len(allm)} by cost for this workload (1 = cheapest).")
