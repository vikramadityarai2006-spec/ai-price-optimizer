"""Provider-aware offline token estimation.

Rules:
- Use OpenAI's tiktoken (o200k_base) when estimating OpenAI models.
- Never assume every provider shares the same tokenizer: Gemini, Claude, and Grok
  use transparent provider-specific heuristic estimators when exact offline
  tokenizers are unavailable, adjusted slightly for code vs prose density.
- Never represent heuristic counts as exact API-reported token counts.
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


# Approximate characters-per-token factors for non-OpenAI providers (prose vs code)
_PROVIDER_HEURISTIC_CPT: dict[str, tuple[float, float]] = {
    "Anthropic Claude": (3.8, 3.3),   # Claude BPE tends to produce slightly more tokens on code/JSON
    "Google Gemini": (4.0, 3.5),      # SentencePiece-based tokenization
    "xAI Grok": (4.0, 3.4),           # Byte-level BPE heuristic
}


@lru_cache(maxsize=2)
def _get_tiktoken_encoding(encoding_name: str = "o200k_base"):
    import tiktoken

    return tiktoken.get_encoding(encoding_name)


def count_tiktoken_tokens(text: str, encoding_name: str = "o200k_base") -> tuple[int, bool]:
    """Return (token_count, used_tiktoken). Falls back to ~4 chars/token if cache unavailable."""
    if not text:
        return 0, True
    try:
        enc = _get_tiktoken_encoding(encoding_name)
        return len(enc.encode(text, disallowed_special=())), True
    except Exception:
        return max(1, math.ceil(len(text) / 4)), False


def estimate_input_tokens(text: str, provider: str, is_code: bool = False) -> TokenEstimate:
    """Estimate input tokens using provider-aware logic without external API calls."""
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
                note="Exact local BPE count via OpenAI tiktoken (o200k_base). Not actual API billing.",
            )
        return TokenEstimate(
            tokens=count,
            method_label="Approximate (~4 chars/token fallback)",
            is_tokenizer_derived=False,
            note="tiktoken encoding cache unavailable offline; used ~4 chars/token fallback.",
        )

    prose_cpt, code_cpt = _PROVIDER_HEURISTIC_CPT.get(provider, (4.0, 3.5))
    cpt = code_cpt if is_code else prose_cpt
    tokens = max(1, math.ceil(len(text) / cpt))
    kind = "code/structured text" if is_code else "prose/document text"
    return TokenEstimate(
        tokens=tokens,
        method_label=f"Approximate (~{cpt:.1f} chars/token heuristic)",
        is_tokenizer_derived=False,
        note=(
            f"{provider} uses its own proprietary tokenizer not bundled offline; "
            f"estimated at ~{cpt:.1f} chars/token for {kind}."
        ),
    )


def estimate_tokens_by_provider(
    text: str,
    providers: list[str],
    is_code: bool = False,
) -> dict[str, TokenEstimate]:
    """Compute distinct per-provider input token estimates."""
    return {p: estimate_input_tokens(text, p, is_code=is_code) for p in sorted(set(providers))}
