import pytest

from utils.calculations import (
    add_estimated_cost,
    cost_per_request,
    format_tokens,
    monthly_expenditure,
    token_cost,
    total_cost,
)
from utils.data_loader import load_default


def test_token_cost_basic():
    assert token_cost(1_000_000, 2.5) == pytest.approx(2.5)
    assert token_cost(500_000, 2.0) == pytest.approx(1.0)
    assert token_cost(0, 10) == 0


def test_total_cost_different_quantities():
    r = total_cost(1_000_000, 500_000, input_price=2.0, output_price=10.0)
    assert r["input_cost"] == pytest.approx(2.0)
    assert r["output_cost"] == pytest.approx(5.0)
    assert r["total_cost"] == pytest.approx(7.0)
    r = total_cost(10_000_000, 100_000, 0.10, 0.50)
    assert r["total_cost"] == pytest.approx(1.0 + 0.05)


def test_negative_rejected():
    with pytest.raises(ValueError):
        token_cost(-1, 1)


def test_estimated_cost_column_matches_formula():
    df = add_estimated_cost(load_default(), 2_000_000, 1_000_000)
    for _, r in df.iterrows():
        expected = 2 * r["Input_Price_Per_1M_Tokens"] + 1 * r["Output_Price_Per_1M_Tokens"]
        assert r["Estimated_Cost_USD"] == pytest.approx(expected)


def test_provider_comparison_cost_ordering():
    df = add_estimated_cost(load_default(), 1_000_000, 1_000_000).set_index("Model_Name")
    # Claude Haiku 5.5 ($0.10/$0.50) must be cheaper than Claude Opus 5.5 ($4/$20) and GPT-6.2 Astra ($8/$40)
    assert df.loc["Claude Haiku 5.5", "Estimated_Cost_USD"] < df.loc["Claude Opus 5.5", "Estimated_Cost_USD"]
    assert df.loc["Claude Opus 5.5", "Estimated_Cost_USD"] < df.loc["GPT-6.2 Astra", "Estimated_Cost_USD"]


def test_format_tokens():
    assert format_tokens(12_500_000) == "12.5M"
    assert format_tokens(500_000) == "500K"
    assert format_tokens(42) == "42"


def test_format_usd():
    from utils.calculations import format_usd
    assert format_usd(0.10) == "$0.10"
    assert format_usd(2) == "$2.00"
    assert format_usd(1234.5) == "$1,234.50"
    assert format_usd(0.000125) == "$0.000125"


def test_monthly_expenditure_and_per_request():
    per_req = cost_per_request(100_000, 50_000, input_price=2.0, output_price=10.0)
    assert per_req == pytest.approx(0.2 + 0.5)
    monthly = monthly_expenditure(1_000, 100_000, 50_000, input_price=2.0, output_price=10.0)
    assert monthly == pytest.approx(700.0)
