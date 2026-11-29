"""Offline token estimation using tiktoken (OpenAI) and transparent approximations.

Important honesty rules:
- Never present an approximation as an exact provider token count.
- Clearly distinguish tokenizer-derived counts (tiktoken for OpenAI),
  character-based approximations (for Gemini / Claude / Grok),
  and task-driven output estimates.
"""
from dataclasses import dataclass
from functools import lru_cache
import math


@dataclass(frozen=True)
class TokenEstimate:
    tokens: int
    method_label: str
    is_tokenizer_derived: bool
    note: str


@lru_cache(maxsize=2)
def _get_tiktoken_encoding(encoding_name: str = "o200k_base"):
    import tiktoken

    return tiktoken.get_encoding(encoding_name)


def count_tiktoken_tokens(text: str, encoding_name: str = "o200k_base") -> tuple[int, bool]:
    """Return (token_count, used_tiktoken). Falls back to ~4 chars/token if offline cache fails."""
    if not text:
        return 0, True
    try:
        enc = _get_tiktoken_encoding(encoding_name)
        return len(enc.encode(text, disallowed_special=())), True
    except Exception:
        return max(1, math.ceil(len(text) / 4)), False


def estimate_input_tokens(text: str, provider: str) -> TokenEstimate:
    """Estimate input tokens for a given provider without external API calls."""
    if not text or not text.strip():
        return TokenEstimate(
            tokens=0,
            method_label="No text",
            is_tokenizer_derived=False,
            note="No extractable text available.",
        )

    if provider == "OpenAI":
        count, used_tiktoken = count_tiktoken_tokens(text)
        if used_tiktoken:
            return TokenEstimate(
                tokens=count,
                method_label="Tokenizer-derived (tiktoken o200k_base)",
                is_tokenizer_derived=True,
                note="Computed locally with OpenAI's open-source tiktoken BPE tokenizer.",
            )
        return TokenEstimate(
            tokens=count,
            method_label="Approximate (~4 chars/token fallback)",
            is_tokenizer_derived=False,
            note="tiktoken encoding unavailable offline; used ~4 characters/token fallback.",
        )

    # For Gemini, Claude, and Grok, exact offline tokenizers are not bundled.
    # Use a transparent character-based approximation (~4 chars per token) and label it clearly.
    approx_chars = max(1, math.ceil(len(text) / 4))
    return TokenEstimate(
        tokens=approx_chars,
        method_label="Approximate (~4 chars/token)",
        is_tokenizer_derived=False,
        note=(
            f"{provider} does not provide an exact offline tokenizer here; "
            "this is an approximate estimate (~4 characters per token)."
        ),
    )


def estimate_tokens_by_provider(text: str, providers: list[str]) -> dict[str, TokenEstimate]:
    """Compute per-provider input token estimates once for a given text payload."""
    unique = sorted(set(providers))
    return {p: estimate_input_tokens(text, p) for p in unique}
