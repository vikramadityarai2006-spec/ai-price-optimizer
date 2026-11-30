import numpy as np
import pandas as pd
import pytest

from models.optimization import optimize_multi_task_budget, optimize_tokens
from utils.data_loader import get_merged_catalog, load_benchmarks, load_default

M = 1_000_000


def two_models():
    # A: cheap but limited (10M in / 5M out). B: pricier, large capacity.
    return pd.DataFrame({
        "Provider": ["P", "P"], "Model_Name": ["A", "B"],
        "Input_Price_Per_1M_Tokens": [1.0, 3.0], "Output_Price_Per_1M_Tokens": [2.0, 4.0],
        "Maximum_Input_Tokens": [10 * M, 100 * M], "Maximum_Output_Tokens": [5 * M, 100 * M]})


def test_known_optimum_by_hand():
    # Need 15M in, 8M out. A: 10M in ($10) + 5M out ($10). B: 5M in ($15) + 3M out ($12). Total = 47.
    r = optimize_tokens(two_models(), 15 * M, 8 * M, budget=100)
    assert r.status == "optimal" and r.success
    assert r.total_cost == pytest.approx(47.0)
    a = r.allocation.set_index("Model_Name")
    assert a.loc["A", "Input_Tokens"] == pytest.approx(10 * M)
    assert a.loc["B", "Input_Tokens"] == pytest.approx(5 * M)
    assert a.loc["A", "Output_Tokens"] == pytest.approx(5 * M)
    assert a.loc["B", "Output_Tokens"] == pytest.approx(3 * M)
    assert r.remaining_budget == pytest.approx(53.0)
    assert all(c["Passed"] for c in r.checks)


def test_matches_independent_greedy_on_real_dataset():
    # Input and output are independent here, so "buy from cheapest model first" is the true optimum.
    df = load_default()
    d_in, d_out = 400 * M, 90 * M

    def greedy(price_col, cap_col, demand):
        left, cost = demand, 0.0
        for _, r in df.sort_values(price_col).iterrows():
            take = min(left, r[cap_col])
            cost += take / M * r[price_col]
            left -= take
            if left <= 0:
                break
        return cost

    expected = greedy("Input_Price_Per_1M_Tokens", "Maximum_Input_Tokens", d_in) + \
        greedy("Output_Price_Per_1M_Tokens", "Maximum_Output_Tokens", d_out)
    r = optimize_tokens(df, d_in, d_out, budget=1e6)
    assert r.status == "optimal"
    assert r.total_cost == pytest.approx(expected, rel=1e-7)
    assert all(c["Passed"] for c in r.checks)


def test_insufficient_budget():
    r = optimize_tokens(two_models(), 15 * M, 8 * M, budget=30)
    assert r.status == "infeasible_budget" and not r.success
    assert r.min_cost_ignoring_budget == pytest.approx(47.0)
    assert "Budget too low" in r.message and r.allocation.empty


def test_budget_exactly_enough():
    assert optimize_tokens(two_models(), 15 * M, 8 * M, budget=47.0).status == "optimal"


def test_insufficient_capacity():
    r = optimize_tokens(two_models(), 500 * M, 8 * M, budget=1e9)
    assert r.status == "infeasible_capacity" and not r.success
    assert "capacity" in r.message.lower()


def test_capacity_reported_even_when_budget_also_low():
    assert optimize_tokens(two_models(), 500 * M, 8 * M, budget=1).status == "infeasible_capacity"


def test_invalid_inputs():
    assert optimize_tokens(two_models(), -1, 5, 10).status == "error"
    assert optimize_tokens(two_models(), 0, 0, 10).status == "error"
    assert optimize_tokens(two_models().iloc[0:0], 5, 5, 10).status == "error"


def test_allocation_never_exceeds_capacity_or_goes_negative():
    df = load_default()
    r = optimize_tokens(df, 1000 * M, 200 * M, budget=1e6)
    assert r.status == "optimal"
    caps = df.set_index("Model_Name")
    for _, a in r.allocation.iterrows():
        assert -1e-6 <= a["Input_Tokens"] <= caps.loc[a["Model_Name"], "Maximum_Input_Tokens"] + 1
        assert -1e-6 <= a["Output_Tokens"] <= caps.loc[a["Model_Name"], "Maximum_Output_Tokens"] + 1


def test_multi_task_budget_optimizer_routes_and_checks_constraints():
    catalog = get_merged_catalog(load_default(), load_benchmarks())
    demands = [
        {"task": "Simple Questions", "requests": 1000, "avg_input_tokens": 500, "avg_output_tokens": 200, "preferred_tier": "Budget Models"},
        {"task": "Document Summarization", "requests": 500, "avg_input_tokens": 2000, "avg_output_tokens": 500, "preferred_tier": "Balanced Models"},
        {"task": "Complex Reasoning", "requests": 100, "avg_input_tokens": 3000, "avg_output_tokens": 1000, "preferred_tier": "Premium Models"},
    ]
    res = optimize_multi_task_budget(catalog, demands, monthly_budget=50.0, min_quality=55.0)
    assert res.status == "optimal" and res.success
    assert res.total_cost <= 50.0 + 1e-6
    assert all(c["Passed"] for c in res.checks)
    assert set(res.allocation["Task"]) == {"Simple Questions", "Document Summarization", "Complex Reasoning"}


def test_multi_task_budget_infeasible_when_budget_too_low():
    catalog = get_merged_catalog(load_default(), load_benchmarks())
    demands = [
        {"task": "Complex Reasoning", "requests": 5000, "avg_input_tokens": 10_000, "avg_output_tokens": 2_000, "preferred_tier": "Premium Models"},
    ]
    res = optimize_multi_task_budget(catalog, demands, monthly_budget=1.0, min_quality=75.0)
    assert res.status == "infeasible_budget" and not res.success
    assert res.min_cost_ignoring_budget > 1.0
