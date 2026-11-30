from models.tasks import TASK_NAMES, estimate_output_tokens
from utils.token_estimator import estimate_input_tokens, estimate_tokens_by_provider


def test_provider_specific_token_estimation():
    text = "Hello world! " * 100
    ests = estimate_tokens_by_provider(text, ["OpenAI", "Google Gemini", "Anthropic Claude", "xAI Grok"])
    assert ests["OpenAI"].tokens > 0
    assert ests["OpenAI"].is_tokenizer_derived
    assert "tiktoken" in ests["OpenAI"].method_label

    # Anthropic uses 3.8 cpt vs Gemini/Grok 4.0 cpt on prose -> distinct non-identical counts
    assert ests["Anthropic Claude"].tokens > ests["Google Gemini"].tokens
    for prov in ("Google Gemini", "Anthropic Claude", "xAI Grok"):
        assert not ests[prov].is_tokenizer_derived
        assert "Approximate" in ests[prov].method_label


def test_code_density_increases_heuristic_token_estimate():
    code = "def f(x):\n    return x * 2\n" * 40
    prose_est = estimate_input_tokens(code, "Google Gemini", is_code=False)
    code_est = estimate_input_tokens(code, "Google Gemini", is_code=True)
    assert code_est.tokens > prose_est.tokens


def test_empty_text_returns_zero_tokens():
    assert estimate_input_tokens("   ", "OpenAI").tokens == 0


def test_tasks_and_output_length_settings():
    assert len(TASK_NAMES) == 7
    for task in TASK_NAMES:
        short_out = estimate_output_tokens(task, 10_000, "Short")
        med_out = estimate_output_tokens(task, 10_000, "Medium")
        long_out = estimate_output_tokens(task, 10_000, "Detailed")
        assert 0 < short_out <= med_out <= long_out
