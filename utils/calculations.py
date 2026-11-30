"""Token and monthly expenditure cost formulas used across the platform.

Pricing is quoted in USD per 1,000,000 tokens, so every cost is:

    cost = (tokens / 1,000,000) * price_per_1M
"""
import pandas as pd

TOKENS_PER_UNIT = 1_000_000  # prices are quoted "per 1M tokens"


def token_cost(tokens: float, price_per_million: float) -> float:
    """Cost in USD for `tokens` tokens at `price_per_million` USD per 1M tokens."""
    if tokens < 0 or price_per_million < 0:
        raise ValueError("Tokens and price must be non-negative.")
    return (tokens / TOKENS_PER_UNIT) * price_per_million


def total_cost(
    input_tokens: float,
    output_tokens: float,
    input_price: float,
    output_price: float,
) -> dict:
    """Input cost + output cost = total cost (all in USD)."""
    input_cost = token_cost(input_tokens, input_price)
    output_cost = token_cost(output_tokens, output_price)
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def add_estimated_cost(df: pd.DataFrame, input_tokens: float, output_tokens: float) -> pd.DataFrame:
    """Return a copy of df with an Estimated_Cost_USD column for a single request/workload."""
    out = df.copy()
    out["Estimated_Cost_USD"] = (
        input_tokens / TOKENS_PER_UNIT * out["Input_Price_Per_1M_Tokens"]
        + output_tokens / TOKENS_PER_UNIT * out["Output_Price_Per_1M_Tokens"]
    )
    return out


def cost_per_request(
    avg_input_tokens: float,
    avg_output_tokens: float,
    input_price: float,
    output_price: float,
) -> float:
    """Estimated USD cost for one request."""
    return total_cost(avg_input_tokens, avg_output_tokens, input_price, output_price)["total_cost"]


def monthly_expenditure(
    requests: float,
    avg_input_tokens: float,
    avg_output_tokens: float,
    input_price: float,
    output_price: float,
) -> float:
    """Estimated monthly USD expenditure for `requests` requests."""
    if requests < 0:
        raise ValueError("Requests must be non-negative.")
    return float(requests) * cost_per_request(avg_input_tokens, avg_output_tokens, input_price, output_price)


def format_usd(value: float) -> str:
    """Format dollars: 2 decimals normally, up to 6 for tiny amounts ($0.10, $0.000125)."""
    text = f"{value:,.6f}".rstrip("0")
    whole, _, frac = text.partition(".")
    return f"${whole}.{frac.ljust(2, '0')}"


def format_tokens(n: float) -> str:
    """12_500_000 -> '12.5M'."""
    n = float(n)
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= size:
            return f"{n / size:,.2f}".rstrip("0").rstrip(".") + unit
    return f"{n:,.0f}"
