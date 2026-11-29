import pytest

from models.recommendation import RECOMMENDATION_MODES, recommend_models
from utils.data_loader import load_capabilities, load_default


def test_recommendation_modes_on_standard_request():
    models_df = load_default()
    caps_df = load_capabilities()

    low = recommend_models(
        models_df, caps_df, "Coding and Code Review", "Lowest Cost",
        default_input_tokens=50_000, output_tokens=5_000,
    )
    assert low.recommended_model in {"GPT-6 Luna", "Claude Haiku 5.5"}
    assert low.cheapest_alternative is not None

    bal = recommend_models(
        models_df, caps_df, "Coding and Code Review", "Balanced",
        default_input_tokens=50_000, output_tokens=5_000,
    )
    assert bal.recommended_model is not None
    assert "Cost_Efficiency_Score" in bal.ranked_df.columns
    assert "Task_Fit_Score" in bal.ranked_df.columns

    best = recommend_models(
        models_df, caps_df, "Coding and Code Review", "Best Capability",
        default_input_tokens=50_000, output_tokens=5_000,
    )
    assert best.recommended_model in {"GPT-6.2 Astra", "Claude Opus 5.5"}


def test_context_window_filters_out_small_context_models():
    models_df = load_default()
    caps_df = load_capabilities()

    # 600K total tokens exceeds Grok 4.7's 500K context window, but fits 1M+ models
    rec = recommend_models(
        models_df, caps_df, "PDF Analysis", "Balanced",
        default_input_tokens=550_000, output_tokens=50_000,
    )
    assert "Grok 4.7" in rec.ineligible_df["Model_Name"].tolist()
    assert "Grok 4.7" not in rec.ranked_df["Model_Name"].tolist()


def test_all_models_exceeding_context_returns_clear_message():
    models_df = load_default()
    caps_df = load_capabilities()

    rec = recommend_models(
        models_df, caps_df, "PDF Analysis", "Lowest Cost",
        default_input_tokens=3_000_000, output_tokens=100_000,
    )
    assert rec.recommended_model is None
    assert "context window" in rec.reason.lower()
    assert len(rec.ineligible_df) == len(models_df)


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        recommend_models(load_default(), load_capabilities(), "PDF Analysis", "Magic")
    assert len(RECOMMENDATION_MODES) == 3
