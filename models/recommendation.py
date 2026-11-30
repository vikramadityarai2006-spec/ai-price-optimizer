"""Smart AI Model Recommendation Engine.

Implements the weighted scoring system:
    Score = (Quality Weight * Quality Score)
          + (Cost Weight * Cost Efficiency)
          + (Speed Weight * Speed Score)
          + (Suitability Weight * Task Suitability)

All four sub-scores are normalized to [0, 100] before combining. Models are
first gated by context window capacity, categorized into Budget / Balanced /
Premium via K-Means clustering, and checked against the user's monthly budget.
"""
from dataclasses import dataclass, field

import pandas as pd

from models.tasks import get_task
from utils.calculations import TOKENS_PER_UNIT
from utils.data_loader import get_merged_catalog

PRIORITY_WEIGHTS: dict[str, dict[str, float]] = {
    "Balanced": {"quality": 0.30, "cost": 0.30, "speed": 0.20, "suitability": 0.20},
    "Cost": {"quality": 0.15, "cost": 0.55, "speed": 0.15, "suitability": 0.15},
    "Quality": {"quality": 0.45, "cost": 0.10, "speed": 0.10, "suitability": 0.35},
    "Speed": {"quality": 0.20, "cost": 0.20, "speed": 0.45, "suitability": 0.15},
}


@dataclass
class RecommendationResult:
    task_name: str
    priority: str
    weights: dict[str, float]
    recommended_model: str | None
    recommended_provider: str | None
    recommended_tier: str | None
    recommendation_score: float | None
    estimated_monthly_cost: float | None
    fits_budget: bool
    quality_score: float | None
    speed_score: float | None
    suitability_score: float | None
    cost_efficiency_score: float | None
    explanation: str
    ranked_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ineligible_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def _minmax_100(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    lo, hi = float(series.min()), float(series.max())
    if hi <= lo:
        return pd.Series([100.0] * len(series), index=series.index)
    if higher_is_better:
        return 100.0 * (series - lo) / (hi - lo)
    return 100.0 * (hi - series) / (hi - lo)


def _compute_task_suitability(row: pd.Series, weights: dict[str, float]) -> float:
    score = 0.0
    for col, w in weights.items():
        val = pd.to_numeric(row.get(col, 50.0), errors="coerce")
        score += float(50.0 if pd.isna(val) else val) * w
    return score


def recommend_models(
    models_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    task_name: str,
    priority: str = "Balanced",
    monthly_budget: float = 100.0,
    monthly_requests: int = 1_000,
    avg_input_tokens: int = 2_000,
    avg_output_tokens: int = 500,
    input_tokens_by_provider: dict[str, int] | None = None,
    custom_weights: dict[str, float] | None = None,
) -> RecommendationResult:
    """Evaluate, normalize, and rank models for a user's workload and budget."""
    if priority not in PRIORITY_WEIGHTS and custom_weights is None:
        raise ValueError(f"Unsupported priority: {priority}")

    raw_weights = dict(custom_weights or PRIORITY_WEIGHTS[priority])
    w_sum = sum(raw_weights.values())
    if w_sum <= 0:
        raise ValueError("Recommendation weights must sum to a positive value.")
    weights = {k: v / w_sum for k, v in raw_weights.items()}

    task = get_task(task_name)
    work = get_merged_catalog(models_df, benchmarks_df)

    prov_map = input_tokens_by_provider or {}
    work["Input_Tokens_Per_Req"] = work["Provider"].map(lambda p: int(prov_map.get(p, avg_input_tokens)))
    work["Output_Tokens_Per_Req"] = int(avg_output_tokens)
    work["Total_Tokens_Per_Req"] = work["Input_Tokens_Per_Req"] + work["Output_Tokens_Per_Req"]

    work["Cost_Per_Request_USD"] = (
        (work["Input_Tokens_Per_Req"] / TOKENS_PER_UNIT) * work["Input_Price_Per_1M_Tokens"]
        + (work["Output_Tokens_Per_Req"] / TOKENS_PER_UNIT) * work["Output_Price_Per_1M_Tokens"]
    )
    work["Monthly_Expenditure_USD"] = work["Cost_Per_Request_USD"] * max(0, int(monthly_requests))
    work["Fits_Budget"] = work["Monthly_Expenditure_USD"] <= float(monthly_budget)

    ctx_vals = pd.to_numeric(work.get("Context_Window_Tokens"), errors="coerce")
    work["Context_Window_Tokens"] = ctx_vals
    work["Fits_Context"] = work["Context_Window_Tokens"].isna() | (
        work["Total_Tokens_Per_Req"] <= work["Context_Window_Tokens"]
    )

    work["Raw_Quality"] = 0.5 * work["Accuracy_Score"] + 0.5 * work["Reasoning_Score"]
    work["Raw_Speed"] = work["Speed_Score"]
    work["Raw_Suitability"] = work.apply(
        lambda r: _compute_task_suitability(r, task.suitability_weights), axis=1
    )

    eligible = work[work["Fits_Context"]].copy()
    ineligible = work[~work["Fits_Context"]].copy()

    if eligible.empty:
        return RecommendationResult(
            task_name=task_name,
            priority=priority,
            weights=weights,
            recommended_model=None,
            recommended_provider=None,
            recommended_tier=None,
            recommendation_score=None,
            estimated_monthly_cost=None,
            fits_budget=False,
            quality_score=None,
            speed_score=None,
            suitability_score=None,
            cost_efficiency_score=None,
            explanation=(
                f"No model fits {int(work['Total_Tokens_Per_Req'].max()):,} tokens per request inside its "
                "context window. Reduce input/output tokens or split the document."
            ),
            ranked_df=eligible,
            ineligible_df=ineligible.reset_index(drop=True),
        )

    # Normalize all 4 criteria to [0, 100] across eligible models
    eligible["Quality_Score"] = _minmax_100(eligible["Raw_Quality"], higher_is_better=True)
    eligible["Speed_Score_Norm"] = _minmax_100(eligible["Raw_Speed"], higher_is_better=True)
    eligible["Suitability_Score"] = _minmax_100(eligible["Raw_Suitability"], higher_is_better=True)
    eligible["Cost_Efficiency"] = _minmax_100(eligible["Monthly_Expenditure_USD"], higher_is_better=False)

    eligible["Recommendation_Score"] = (
        weights["quality"] * eligible["Quality_Score"]
        + weights["cost"] * eligible["Cost_Efficiency"]
        + weights["speed"] * eligible["Speed_Score_Norm"]
        + weights["suitability"] * eligible["Suitability_Score"]
    )

    # Prefer budget-fitting models first if any exist; otherwise rank all eligible models with clear warning.
    budget_ok = eligible[eligible["Fits_Budget"]]
    if not budget_ok.empty:
        eligible = eligible.sort_values(
            ["Fits_Budget", "Recommendation_Score", "Monthly_Expenditure_USD"],
            ascending=[False, False, True],
        )
    else:
        eligible = eligible.sort_values(
            ["Recommendation_Score", "Monthly_Expenditure_USD"],
            ascending=[False, True],
        )

    eligible = eligible.reset_index(drop=True)
    eligible["Rank"] = eligible.index + 1

    top = eligible.iloc[0]
    fits_budget = bool(top["Fits_Budget"])
    budget_note = (
        f"fits within your ${monthly_budget:,.2f}/mo budget"
        if fits_budget
        else f"exceeds your ${monthly_budget:,.2f}/mo budget (no eligible model fits this budget at {monthly_requests:,} req/mo)"
    )

    explanation = (
        f"**{top['Model_Name']}** ({top['Provider']}, **{top['Display_Tier']}**) ranks #1 for "
        f"**{task_name}** under **{priority}** priority with a composite score of "
        f"**{top['Recommendation_Score']:.1f}/100** "
        f"(Quality {top['Quality_Score']:.1f}, Cost Efficiency {top['Cost_Efficiency']:.1f}, "
        f"Speed {top['Speed_Score_Norm']:.1f}, Task Suitability {top['Suitability_Score']:.1f}). "
        f"Projected spend is **${top['Monthly_Expenditure_USD']:,.2f}/mo** "
        f"(${top['Cost_Per_Request_USD']:,.6f}/req), which {budget_note}."
    )

    return RecommendationResult(
        task_name=task_name,
        priority=priority,
        weights=weights,
        recommended_model=str(top["Model_Name"]),
        recommended_provider=str(top["Provider"]),
        recommended_tier=str(top["Display_Tier"]),
        recommendation_score=float(top["Recommendation_Score"]),
        estimated_monthly_cost=float(top["Monthly_Expenditure_USD"]),
        fits_budget=fits_budget,
        quality_score=float(top["Quality_Score"]),
        speed_score=float(top["Speed_Score_Norm"]),
        suitability_score=float(top["Suitability_Score"]),
        cost_efficiency_score=float(top["Cost_Efficiency"]),
        explanation=explanation,
        ranked_df=eligible,
        ineligible_df=ineligible.reset_index(drop=True),
    )
