"""METHOD 2 - Linear Programming (Lab Practical 8).

Problem: we need D_in million input tokens and D_out million output tokens per
month. Each model i sells tokens at a price and can only supply a limited amount.
Which mix of models gives the lowest total bill, within the budget?

Decision variables (in MILLIONS of tokens, which keeps the numbers well scaled):
    x_i = input tokens bought from model i
    y_i = output tokens bought from model i

Objective:      minimise  sum(p_in_i * x_i) + sum(p_out_i * y_i)
Constraints:    sum(x_i) >= D_in                 (meet input demand)
                sum(y_i) >= D_out                (meet output demand)
                total cost <= Budget             (stay within budget)
                0 <= x_i <= capacity_in_i        (non-negative, capacity limit)
                0 <= y_i <= capacity_out_i
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

IN_COL = "Input_Price_Per_1M_Tokens"
OUT_COL = "Output_Price_Per_1M_Tokens"
CAP_IN = "Maximum_Input_Tokens"
CAP_OUT = "Maximum_Output_Tokens"
M = 1_000_000
TOL = 1e-6


@dataclass
class OptimizationResult:
    status: str                    # optimal | infeasible_capacity | infeasible_budget | error
    success: bool
    message: str
    total_cost: float = 0.0
    remaining_budget: float = 0.0
    allocation: pd.DataFrame = field(default_factory=pd.DataFrame)
    checks: list = field(default_factory=list)
    min_cost_ignoring_budget: float | None = None


def _solve(df: pd.DataFrame, d_in_m: float, d_out_m: float, budget: float | None):
    """Build and solve the LP. Variables z = [x_1..x_n, y_1..y_n]."""
    n = len(df)
    p_in = df[IN_COL].to_numpy(float)
    p_out = df[OUT_COL].to_numpy(float)
    c = np.concatenate([p_in, p_out])                      # objective: cost per million tokens

    A_ub = [np.concatenate([-np.ones(n), np.zeros(n)]),    # -sum(x) <= -D_in
            np.concatenate([np.zeros(n), -np.ones(n)])]    # -sum(y) <= -D_out
    b_ub = [-d_in_m, -d_out_m]
    if budget is not None:
        A_ub.append(c)                                     # total cost <= budget
        b_ub.append(budget)

    bounds = [(0, cap / M) for cap in df[CAP_IN]] + [(0, cap / M) for cap in df[CAP_OUT]]
    return linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")


def optimize_tokens(df: pd.DataFrame, input_tokens: float, output_tokens: float,
                    budget: float) -> OptimizationResult:
    """Find the cheapest token allocation. Never fakes a result."""
    if df is None or df.empty:
        return OptimizationResult("error", False, "No models are available to optimise over.")
    if input_tokens < 0 or output_tokens < 0 or budget < 0:
        return OptimizationResult("error", False, "Tokens and budget must be non-negative.")
    if input_tokens == 0 and output_tokens == 0:
        return OptimizationResult("error", False, "Enter at least some input or output tokens.")

    df = df.reset_index(drop=True)
    d_in, d_out = input_tokens / M, output_tokens / M

    res = _solve(df, d_in, d_out, budget)
    if res.status == 0:
        return _build_success(df, res, d_in, d_out, budget)

    # Not solved -> work out WHY by re-solving without the budget constraint.
    base = _solve(df, d_in, d_out, None)
    if base.status == 0:
        min_cost = float(base.fun)
        return OptimizationResult(
            "infeasible_budget", False,
            f"Budget too low. Even the cheapest possible allocation costs ${min_cost:,.2f}, "
            f"but your budget is ${budget:,.2f}. Raise the budget by at least "
            f"${min_cost - budget:,.2f} or reduce the token requirement.",
            min_cost_ignoring_budget=min_cost)

    cap_in, cap_out = df[CAP_IN].sum(), df[CAP_OUT].sum()
    parts = []
    if input_tokens > cap_in + TOL:
        parts.append(f"input demand {input_tokens:,.0f} exceeds total model input capacity {cap_in:,.0f}")
    if output_tokens > cap_out + TOL:
        parts.append(f"output demand {output_tokens:,.0f} exceeds total model output capacity {cap_out:,.0f}")
    if parts:
        return OptimizationResult(
            "infeasible_capacity", False,
            "Model capacity too low: " + "; ".join(parts) + ". Add more models or reduce the demand.")
    return OptimizationResult("error", False, f"Solver did not find a solution: {res.message}")


def _build_success(df, res, d_in, d_out, budget) -> OptimizationResult:
    n = len(df)
    x = np.where(np.abs(res.x[:n]) < 1e-9, 0.0, res.x[:n])      # input tokens (millions)
    y = np.where(np.abs(res.x[n:]) < 1e-9, 0.0, res.x[n:])      # output tokens (millions)

    alloc = pd.DataFrame({
        "Provider": df["Provider"], "Model_Name": df["Model_Name"],
        "Input_Tokens": x * M, "Output_Tokens": y * M,
        "Input_Cost_USD": x * df[IN_COL].to_numpy(float),
        "Output_Cost_USD": y * df[OUT_COL].to_numpy(float),
    })
    alloc["Total_Cost_USD"] = alloc["Input_Cost_USD"] + alloc["Output_Cost_USD"]
    total = float(alloc["Total_Cost_USD"].sum())
    used = alloc[(alloc["Input_Tokens"] > 0) | (alloc["Output_Tokens"] > 0)].reset_index(drop=True)

    checks = verify_constraints(df, x * M, y * M, d_in * M, d_out * M, budget)
    return OptimizationResult(
        "optimal", True, "HiGHS returned an optimal solution.",
        total_cost=total, remaining_budget=budget - total, allocation=used, checks=checks,
        min_cost_ignoring_budget=total)


def verify_constraints(df, x_tokens, y_tokens, d_in, d_out, budget) -> list[dict]:
    """Re-check every constraint on the returned solution, independent of the solver."""
    cost = float((x_tokens / M * df[IN_COL].to_numpy(float)).sum()
                 + (y_tokens / M * df[OUT_COL].to_numpy(float)).sum())
    cap_ok = bool(np.all(x_tokens <= df[CAP_IN].to_numpy(float) + 1) and
                  np.all(y_tokens <= df[CAP_OUT].to_numpy(float) + 1))
    nonneg = bool(np.all(x_tokens >= 0) and np.all(y_tokens >= 0))
    return [
        {"Constraint": "Input demand met", "Required": f">= {d_in:,.0f}",
         "Actual": f"{x_tokens.sum():,.0f}", "Passed": bool(x_tokens.sum() >= d_in - 1)},
        {"Constraint": "Output demand met", "Required": f">= {d_out:,.0f}",
         "Actual": f"{y_tokens.sum():,.0f}", "Passed": bool(y_tokens.sum() >= d_out - 1)},
        {"Constraint": "Within monthly budget", "Required": f"<= ${budget:,.2f}",
         "Actual": f"${cost:,.2f}", "Passed": bool(cost <= budget + TOL)},
        {"Constraint": "Within each model's capacity", "Required": "allocation <= capacity",
         "Actual": "all models OK" if cap_ok else "violated", "Passed": cap_ok},
        {"Constraint": "Non-negative allocations", "Required": ">= 0",
         "Actual": "all >= 0" if nonneg else "negative found", "Passed": nonneg},
    ]
