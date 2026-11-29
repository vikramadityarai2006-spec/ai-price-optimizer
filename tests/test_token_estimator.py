from models.tasks import TASK_NAMES, estimate_output_tokens
from utils.token_estimator import estimate_input_tokens, estimate_tokens_by_provider


def test_openai_uses_tiktoken_and_distinguishes_others():
    text = "Hello world! " * 100
    ests = estimate_tokens_by_provider(text, ["OpenAI", "Google Gemini", "Anthropic Claude", "xAI Grok"])
    assert ests["OpenAI"].tokens > 0
    assert ests["OpenAI"].is_tokenizer_derived
    assert "tiktoken" in ests["OpenAI"].method_label

    for prov in ("Google Gemini", "Anthropic Claude", "xAI Grok"):
        assert ests[prov].tokens > 0
        assert not ests[prov].is_tokenizer_derived
        assert "Approximate" in ests[prov].method_label


def test_empty_text_returns_zero_tokens():
    est = estimate_input_tokens("   ", "OpenAI")
    assert est.tokens == 0


def test_all_eleven_tasks_produce_positive_output_estimates():
    assert len(TASK_NAMES) == 11
    for task in TASK_NAMES:
        out = estimate_output_tokens(task, 10_000)
        assert out > 0
    # Code Generation should generally assume larger output than Document Q&A for the same input
    assert estimate_output_tokens("Code Generation", 10_000) > estimate_output_tokens(
        "Document Question Answering", 10_000
    )
