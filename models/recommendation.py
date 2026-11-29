"""Deterministic Model Recommendation Engine.

Evaluates models in three steps (no ML algorithms added):
1. Context-window feasibility check (Total Estimated Tokens <= Context_Window_Tokens).
2. Cost calculation using the standard per-1M-token formula.
3. Transparent ranking in one of three modes:
   - Lowest Cost
   - Balanced (50% normalized cost efficiency + 50% normalized editorial task-fit)
   - Best Capability (editorial task-fit primary, cost tie-breaker)
"""
from dataclasses import dataclass, field

import pandas as pd

from models.tasks import get_task
from utils.calculations import TOKENS_PER_UNIT

RECOMMENDATION_MODES = ["Lowest Cost", "Balanced", "Best Capability"]


@dataclass
class RecommendationResult:
    mode: str
    task_name: str
    recommended_model: str | None
    recommended_provider: str | None
    recommended_cost: float | None
    reason: str
    cheapest_alternative: str | None
    cheapest_alternative_cost: float | None
    ranked_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ineligible_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def _compute_task_fit(row: pd.Series, weights: dict[str, float]) -> float:
    """Weighted average of editorial capability ratings on a 0-10 scale."""
    total = 0.0
    for col, w in weights.items():
        val = pd.to_numeric(row.get(col, 5.0), errors="coerce")
        if pd.isna(val):
            val = 5.0
        total += float(val) * w
    return total


def recommend_models(
    models_df: pd.DataFrame,
    capabilities_df: pd.DataFrame,
    task_name: str,
    mode: str,
    input_tokens_by_provider: dict[str, int] | None = None,
    default_input_tokens: int = 0,
    output_tokens: int = 0,
) -> RecommendationResult:
    """Check context limits and rank models according to the chosen mode."""
    if mode not in RECOMMENDATION_MODES:
        raise ValueError(f"Unsupported recommendation mode: {mode}")

    task = get_task(task_name)
    work = models_df.copy()

    if not capabilities_df.empty:
        work = work.merge(capabilities_df, on="Model_Name", how="left")
    else:
        for col in ("Reasoning_Depth", "Coding_Quality", "Document_Multimodal", "Speed_Latency"):
            work[col] = 5.0
        work["Evidence_Basis"] = "Editorial ratings not provided; neutral baseline used."

    provider_tokens = input_tokens_by_provider or {}
    work["Input_Tokens"] = work["Provider"].map(lambda p: int(provider_tokens.get(p, default_input_tokens)))
    work["Output_Tokens"] = int(output_tokens)
    work["Total_Tokens"] = work["Input_Tokens"] + work["Output_Tokens"]

    work["Input_Cost_USD"] = (work["Input_Tokens"] / TOKENS_PER_UNIT) * work["Input_Price_Per_1M_Tokens"]
    work["Output_Cost_USD"] = (work["Output_Tokens"] / TOKENS_PER_UNIT) * work["Output_Price_Per_1M_Tokens"]
    work["Total_Cost_USD"] = work["Input_Cost_USD"] + work["Output_Cost_USD"]

    ctx_vals = pd.to_numeric(work.get("Context_Window_Tokens"), errors="coerce")
    work["Context_Window_Tokens"] = ctx_vals
    work["Fits_Context"] = work["Context_Window_Tokens"].isna() | (work["Total_Tokens"] <= work["Context_Window_Tokens"])
    work["Task_Fit_Score"] = work.apply(lambda r: _compute_task_fit(r, task.weights), axis=1)

    eligible = work[work["Fits_Context"]].copy()
    ineligible = work[~work["Fits_Context"]].copy()

    if eligible.empty:
        return RecommendationResult(
            mode=mode,
            task_name=task_name,
            recommended_model=None,
            recommended_provider=None,
            recommended_cost=None,
            reason=(
                "No model in the catalog has a context window large enough for "
                f"{int(work['Total_Tokens'].max()):,} total tokens. Reduce input/output size or split the file."
            ),
            cheapest_alternative=None,
            cheapest_alternative_cost=None,
            ranked_df=eligible,
            ineligible_df=ineligible,
        )

    # Normalize cost efficiency (10 = cheapest, 0 = most expensive) for transparent Balanced scoring
    min_cost = float(eligible["Total_Cost_USD"].min())
    max_cost = float(eligible["Total_Cost_USD"].max())
    if max_cost > min_cost:
        eligible["Cost_Efficiency_Score"] = 10.0 * (max_cost - eligible["Total_Cost_USD"]) / (max_cost - min_cost)
    else:
        eligible["Cost_Efficiency_Score"] = 10.0

    if mode == "Lowest Cost":
        eligible["Overall_Score"] = eligible["Cost_Efficiency_Score"]
        eligible = eligible.sort_values(
            ["Total_Cost_USD", "Task_Fit_Score", "Model_Name"],
            ascending=[True, False, True],
        )
    elif mode == "Balanced":
        eligible["Overall_Score"] = 0.5 * eligible["Cost_Efficiency_Score"] + 0.5 * eligible["Task_Fit_Score"]
        eligible = eligible.sort_values(
            ["Overall_Score", "Total_Cost_USD", "Model_Name"],
            ascending=[False, True, True],
        )
    else:  # Best Capability
        eligible["Overall_Score"] = eligible["Task_Fit_Score"]
        eligible = eligible.sort_values(
            ["Task_Fit_Score", "Total_Cost_USD", "Model_Name"],
            ascending=[False, True, True],
        )

    eligible = eligible.reset_index(drop=True)
    eligible["Rank"] = eligible.index + 1

    top = eligible.iloc[0]
    cheapest_row = eligible.sort_values(["Total_Cost_USD", "Model_Name"]).iloc[0]

    # Pick cheapest alternative distinct from the top recommendation if one exists
    others = eligible[eligible["Model_Name"] != top["Model_Name"]]
    if not others.empty:
        alt_cheapest = others.sort_values(["Total_Cost_USD", "Model_Name"]).iloc[0]
        alt_name = str(alt_cheapest["Model_Name"])
        alt_cost = float(alt_cheapest["Total_Cost_USD"])
    else:
        alt_name = None
        alt_cost = None

    reason = _build_reason(mode, task_name, top, cheapest_row)
    return RecommendationResult(
        mode=mode,
        task_name=task_name,
        recommended_model=str(top["Model_Name"]),
        recommended_provider=str(top["Provider"]),
        recommended_cost=float(top["Total_Cost_USD"]),
        reason=reason,
        cheapest_alternative=alt_name,
        cheapest_alternative_cost=alt_cost,
        ranked_df=eligible,
        ineligible_df=ineligible.reset_index(drop=True),
    )


def _build_reason(mode: str, task_name: str, top: pd.Series, cheapest: pd.Series) -> str:
    ctx_str = (
        f"{int(top['Context_Window_Tokens']):,} tokens"
        if pd.notna(top["Context_Window_Tokens"])
        else "unspecified context"
    )
    if mode == "Lowest Cost":
        return (
            f"{top['Model_Name']} ({top['Provider']}) fits the request inside its {ctx_str} context window "
            f"and delivers the lowest estimated total cost at ${top['Total_Cost_USD']:,.6f}."
        )
    if mode == "Balanced":
        return (
            f"{top['Model_Name']} ({top['Provider']}) achieves the highest Balanced score "
            f"({top['Overall_Score']:.2f}/10: 50% cost efficiency {top['Cost_Efficiency_Score']:.2f} + "
            f"50% editorial {task_name} fit {top['Task_Fit_Score']:.2f}) at ${top['Total_Cost_USD']:,.6f}."
        )
    extra = (
        ""
        if top["Model_Name"] == cheapest["Model_Name"]
        else f" (cheapest eligible option is {cheapest['Model_Name']} at ${cheapest['Total_Cost_USD']:,.6f})."
    )
    return (
        f"{top['Model_Name']} ({top['Provider']}) leads on editorial task-fit for {task_name} "
        f"({top['Task_Fit_Score']:.2f}/10) within its {ctx_str} context window, costing "
        f"${top['Total_Cost_USD']:,.6f}{extra}"
    )
