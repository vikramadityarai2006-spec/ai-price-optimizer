import pytest

from models.recommendation import PRIORITY_WEIGHTS, recommend_models
from utils.data_loader import load_benchmarks, load_default


def test_all_four_priorities_produce_valid_rankings():
    models_df = load_default()
    bench_df = load_benchmarks()

    results = {}
    for prio in PRIORITY_WEIGHTS:
        rec = recommend_models(
            models_df,
            bench_df,
            task_name="Code Analysis",
            priority=prio,
            monthly_budget=500.0,
            monthly_requests=1_000,
            avg_input_tokens=5_000,
            avg_output_tokens=1_000,
        )
        assert rec.recommended_model is not None
        assert 0.0 <= rec.recommendation_score <= 100.0
        assert rec.fits_budget
        results[prio] = rec.recommended_model

    # Cost priority should select a low-cost model, while Quality should not blindly pick the cheapest
    assert results["Cost"] in {"GPT-6 Luna", "Claude Haiku 5.5", "Grok 4.1 Fast"}
    assert results["Quality"] in {"Claude Opus 5.5", "GPT-6.2 Astra", "Gemini 4 Neon"}


def test_custom_weights_supported():
    rec = recommend_models(
        load_default(),
        load_benchmarks(),
        task_name="Summarization",
        priority="Balanced",
        custom_weights={"quality": 0.0, "cost": 1.0, "speed": 0.0, "suitability": 0.0},
        monthly_budget=100.0,
        monthly_requests=1_000,
        avg_input_tokens=2_000,
        avg_output_tokens=500,
    )
    assert rec.recommended_model in {"GPT-6 Luna", "Claude Haiku 5.5"}


def test_context_window_and_budget_flags():
    models_df = load_default()
    bench_df = load_benchmarks()

    # 600K tokens exceeds Grok 4.7 (500K context window)
    rec = recommend_models(
        models_df,
        bench_df,
        task_name="Document Understanding",
        priority="Balanced",
        monthly_budget=1.0,  # tiny budget -> fits_budget False
        monthly_requests=1_000,
        avg_input_tokens=550_000,
        avg_output_tokens=50_000,
    )
    assert "Grok 4.7" in rec.ineligible_df["Model_Name"].tolist()
    assert not rec.fits_budget


def test_invalid_priority_raises():
    with pytest.raises(ValueError):
        recommend_models(load_default(), load_benchmarks(), "Summarization", priority="Unknown")
