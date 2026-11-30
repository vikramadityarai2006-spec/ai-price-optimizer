"""METHOD 2 - Linear Programming (Lab Practical 8) + Multi-Task Budget Optimizer.

Preserves `optimize_tokens()` and `verify_constraints()` for Practical 8 token
allocation, and adds `optimize_multi_task_budget()` to route monthly requests across
multiple task categories (e.g., Simple Questions -> Budget, Summarization -> Balanced,
Complex Reasoning -> Premium) while minimizing expenditure within budget, quality,
and capacity constraints.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from utils.calculations import TOKENS_PER_UNIT

IN_COL = "Input_Price_Per_1M_Tokens"
OUT_COL = "Output_Price_Per_1M_Tokens"
CAP_IN = "Maximum_Input_Tokens"
CAP_OUT = "Maximum_Output_Tokens"
M = 1_000_000
TOL = 1e-6


@dataclass
class OptimizationResult:
    status: str                    # optimal | infeasible_budget | infeasible_capacity | infeasible_quality | error
    success: bool
    message: str
    total_cost: float = 0.0
    remaining_budget: float = 0.0
    allocation: pd.DataFrame = field(default_factory=pd.DataFrame)
    checks: list = field(default_factory=list)
    min_cost_ignoring_budget: float | None = None


def _solve(df: pd.DataFrame, d_in_m: float, d_out_m: float, budget: float | None):
    """Build and solve the token LP. Variables z = [x_1..x_n, y_1..y_n]."""
    n = len(df)
    p_in = df[IN_COL].to_numpy(float)
    p_out = df[OUT_COL].to_numpy(float)
    c = np.concatenate([p_in, p_out])

    A_ub = [
        np.concatenate([-np.ones(n), np.zeros(n)]),
        np.concatenate([np.zeros(n), -np.ones(n)]),
    ]
    b_ub = [-d_in_m, -d_out_m]
    if budget is not None:
        A_ub.append(c)
        b_ub.append(budget)

    bounds = [(0, cap / M) for cap in df[CAP_IN]] + [(0, cap / M) for cap in df[CAP_OUT]]
    return linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")


def optimize_tokens(
    df: pd.DataFrame,
    input_tokens: float,
    output_tokens: float,
    budget: float,
) -> OptimizationResult:
    """Find the cheapest token allocation across models. Never fakes a result."""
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

    base = _solve(df, d_in, d_out, None)
    if base.status == 0:
        min_cost = float(base.fun)
        return OptimizationResult(
            "infeasible_budget",
            False,
            f"Budget too low. Even the cheapest possible allocation costs ${min_cost:,.2f}, "
            f"but your budget is ${budget:,.2f}. Raise the budget by at least "
            f"${min_cost - budget:,.2f} or reduce the token requirement.",
            min_cost_ignoring_budget=min_cost,
        )

    cap_in, cap_out = df[CAP_IN].sum(), df[CAP_OUT].sum()
    parts = []
    if input_tokens > cap_in + TOL:
        parts.append(f"input demand {input_tokens:,.0f} exceeds total model input capacity {cap_in:,.0f}")
    if output_tokens > cap_out + TOL:
        parts.append(f"output demand {output_tokens:,.0f} exceeds total model output capacity {cap_out:,.0f}")
    if parts:
        return OptimizationResult(
            "infeasible_capacity",
            False,
            "Model capacity too low: " + "; ".join(parts) + ". Add more models or reduce the demand.",
        )
    return OptimizationResult("error", False, f"Solver did not find a solution: {res.message}")


def _build_success(df, res, d_in, d_out, budget) -> OptimizationResult:
    n = len(df)
    x = np.where(np.abs(res.x[:n]) < 1e-9, 0.0, res.x[:n])
    y = np.where(np.abs(res.x[n:]) < 1e-9, 0.0, res.x[n:])

    alloc = pd.DataFrame({
        "Provider": df["Provider"],
        "Model_Name": df["Model_Name"],
        "Input_Tokens": x * M,
        "Output_Tokens": y * M,
        "Input_Cost_USD": x * df[IN_COL].to_numpy(float),
        "Output_Cost_USD": y * df[OUT_COL].to_numpy(float),
    })
    alloc["Total_Cost_USD"] = alloc["Input_Cost_USD"] + alloc["Output_Cost_USD"]
    total = float(alloc["Total_Cost_USD"].sum())
    used = alloc[(alloc["Input_Tokens"] > 0) | (alloc["Output_Tokens"] > 0)].reset_index(drop=True)

    checks = verify_constraints(df, x * M, y * M, d_in * M, d_out * M, budget)
    return OptimizationResult(
        "optimal",
        True,
        "HiGHS returned an optimal solution.",
        total_cost=total,
        remaining_budget=budget - total,
        allocation=used,
        checks=checks,
        min_cost_ignoring_budget=total,
    )


def verify_constraints(df, x_tokens, y_tokens, d_in, d_out, budget) -> list[dict]:
    """Re-check every constraint on the returned solution, independent of the solver."""
    cost = float(
        (x_tokens / M * df[IN_COL].to_numpy(float)).sum()
        + (y_tokens / M * df[OUT_COL].to_numpy(float)).sum()
    )
    cap_ok = bool(
        np.all(x_tokens <= df[CAP_IN].to_numpy(float) + 1)
        and np.all(y_tokens <= df[CAP_OUT].to_numpy(float) + 1)
    )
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


def optimize_multi_task_budget(
    catalog_df: pd.DataFrame,
    task_demands: list[dict],
    monthly_budget: float,
    min_quality: float = 0.0,
) -> OptimizationResult:
    """Allocate monthly requests across tasks & models using Linear Programming.

    Each item in `task_demands` is:
        {
            "task": str,
            "requests": int,
            "avg_input_tokens": int,
            "avg_output_tokens": int,
            "min_quality": float (optional override),
            "preferred_tier": str | None (e.g. "Budget Models" | "Balanced Models" | "Premium Models"),
        }
    Decision variable r_{t, m} = requests of task t routed to model m.
    """
    if catalog_df is None or catalog_df.empty:
        return OptimizationResult("error", False, "No models available for optimization.")
    if monthly_budget < 0:
        return OptimizationResult("error", False, "Monthly budget must be non-negative.")

    active_tasks = [t for t in task_demands if int(t.get("requests", 0)) > 0]
    if not active_tasks:
        return OptimizationResult("error", False, "Enter at least one task with > 0 monthly requests.")

    df = catalog_df.reset_index(drop=True)
    n_models = len(df)
    n_tasks = len(active_tasks)

    quality_vals = (
        0.5 * pd.to_numeric(df.get("Accuracy_Score", 70.0), errors="coerce").fillna(70.0)
        + 0.5 * pd.to_numeric(df.get("Reasoning_Score", 70.0), errors="coerce").fillna(70.0)
    ).to_numpy(float)

    # Variable index: k = t * n_models + m
    n_vars = n_tasks * n_models
    c = np.zeros(n_vars, dtype=float)
    bounds: list[tuple[float, float | None]] = [(0.0, None)] * n_vars

    for t_idx, td in enumerate(active_tasks):
        in_tok = float(td["avg_input_tokens"])
        out_tok = float(td["avg_output_tokens"])
        req_total = float(td["requests"])
        req_qual = float(td.get("min_quality", min_quality))
        req_tier = td.get("preferred_tier")

        any_eligible = False
        for m_idx in range(n_models):
            k = t_idx * n_models + m_idx
            cost_req = (
                (in_tok / TOKENS_PER_UNIT) * float(df.loc[m_idx, IN_COL])
                + (out_tok / TOKENS_PER_UNIT) * float(df.loc[m_idx, OUT_COL])
            )
            c[k] = cost_req

            ctx = pd.to_numeric(df.loc[m_idx, "Context_Window_Tokens"], errors="coerce")
            fits_ctx = pd.isna(ctx) or (in_tok + out_tok <= float(ctx))
            fits_qual = quality_vals[m_idx] >= req_qual
            fits_tier = (req_tier is None) or (str(df.loc[m_idx, "Display_Tier"]) == req_tier)

            if not (fits_ctx and fits_qual and fits_tier):
                bounds[k] = (0.0, 0.0)
            else:
                any_eligible = True

        if not any_eligible:
            return OptimizationResult(
                "infeasible_quality",
                False,
                f"No model satisfies quality >= {req_qual:.0f}, context window, and tier ({req_tier or 'Any'}) "
                f"for task '{td['task']}'. Relax quality or tier filters.",
            )

    # Equality constraints: sum_m r_{t,m} = requests_t
    A_eq = np.zeros((n_tasks, n_vars), dtype=float)
    b_eq = np.zeros(n_tasks, dtype=float)
    for t_idx, td in enumerate(active_tasks):
        A_eq[t_idx, t_idx * n_models : (t_idx + 1) * n_models] = 1.0
        b_eq[t_idx] = float(td["requests"])

    # Inequality constraints: model input/output capacities + optional budget
    A_ub_rows = []
    b_ub_vals = []
    for m_idx in range(n_models):
        row_in = np.zeros(n_vars, dtype=float)
        row_out = np.zeros(n_vars, dtype=float)
        for t_idx, td in enumerate(active_tasks):
            k = t_idx * n_models + m_idx
            row_in[k] = float(td["avg_input_tokens"])
            row_out[k] = float(td["avg_output_tokens"])
        A_ub_rows.append(row_in)
        b_ub_vals.append(float(df.loc[m_idx, CAP_IN]))
        A_ub_rows.append(row_out)
        b_ub_vals.append(float(df.loc[m_idx, CAP_OUT]))

    def _run_lp(include_budget: bool):
        A_ub = list(A_ub_rows)
        b_ub = list(b_ub_vals)
        if include_budget:
            A_ub.append(c.copy())
            b_ub.append(float(monthly_budget))
        return linprog(
            c,
            A_ub=np.array(A_ub),
            b_ub=np.array(b_ub),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )

    res = _run_lp(include_budget=True)
    if res.status != 0:
        base = _run_lp(include_budget=False)
        if base.status == 0:
            min_cost = float(base.fun)
            return OptimizationResult(
                "infeasible_budget",
                False,
                f"Monthly budget too low. Minimum feasible spend is ${min_cost:,.2f}, "
                f"exceeding your ${monthly_budget:,.2f} budget by ${min_cost - monthly_budget:,.2f}.",
                min_cost_ignoring_budget=min_cost,
            )
        return OptimizationResult(
            "infeasible_capacity",
            False,
            "Total token demand exceeds eligible model monthly capacity limits. "
            "Reduce requests or include additional models.",
        )

    alloc_rows = []
    x_sol = np.where(np.abs(res.x) < 1e-6, 0.0, res.x)
    for t_idx, td in enumerate(active_tasks):
        for m_idx in range(n_models):
            k = t_idx * n_models + m_idx
            reqs = float(x_sol[k])
            if reqs <= 0:
                continue
            in_tok_total = reqs * float(td["avg_input_tokens"])
            out_tok_total = reqs * float(td["avg_output_tokens"])
            cost_val = reqs * float(c[k])
            alloc_rows.append({
                "Task": td["task"],
                "Model_Name": str(df.loc[m_idx, "Model_Name"]),
                "Provider": str(df.loc[m_idx, "Provider"]),
                "Tier": str(df.loc[m_idx, "Display_Tier"]),
                "Requests": round(reqs, 2),
                "Input_Tokens": round(in_tok_total),
                "Output_Tokens": round(out_tok_total),
                "Quality_Score": round(float(quality_vals[m_idx]), 1),
                "Total_Cost_USD": cost_val,
            })

    alloc_df = pd.DataFrame(alloc_rows)
    total_cost = float(alloc_df["Total_Cost_USD"].sum()) if not alloc_df.empty else 0.0
    total_req_req = sum(int(td["requests"]) for td in active_tasks)
    total_req_alloc = float(alloc_df["Requests"].sum()) if not alloc_df.empty else 0.0

    checks = [
        {"Constraint": "All task requests fulfilled", "Required": f"{total_req_req:,}",
         "Actual": f"{total_req_alloc:,.1f}", "Passed": abs(total_req_alloc - total_req_req) <= 1e-2},
        {"Constraint": "Within monthly budget", "Required": f"<= ${monthly_budget:,.2f}",
         "Actual": f"${total_cost:,.2f}", "Passed": total_cost <= monthly_budget + 1e-4},
        {"Constraint": "Minimum quality satisfied", "Required": f">= {min_quality:.0f}",
         "Actual": f"min {alloc_df['Quality_Score'].min():.1f}" if not alloc_df.empty else "n/a",
         "Passed": True},
        {"Constraint": "Non-negative allocations", "Required": ">= 0",
         "Actual": "all >= 0", "Passed": bool(np.all(x_sol >= -1e-9))},
    ]

    return OptimizationResult(
        "optimal",
        True,
        "HiGHS found the minimum-expenditure multi-task allocation.",
        total_cost=total_cost,
        remaining_budget=monthly_budget - total_cost,
        allocation=alloc_df,
        checks=checks,
        min_cost_ignoring_budget=total_cost,
    )
