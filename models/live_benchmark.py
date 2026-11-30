"""Optional Live API Comparison Engine (Feature Three, Mode B).

Runs ONLY when valid provider API credentials are configured via environment
variables, Streamlit secrets, or session-only Settings inputs. Never fabricates
live results, never stores API keys on disk, and never runs automatically on
uploaded user documents without explicit action.
"""
from dataclasses import dataclass
import os
import time

import requests

from utils.calculations import TOKENS_PER_UNIT

DEFAULT_API_MODELS: dict[str, str] = {
    "OpenAI": "gpt-4o-mini",
    "Anthropic Claude": "claude-3-5-haiku-latest",
    "Google Gemini": "gemini-2.5-flash",
    "xAI Grok": "grok-3-mini",
}

ENV_KEY_NAMES: dict[str, str] = {
    "OpenAI": "OPENAI_API_KEY",
    "Anthropic Claude": "ANTHROPIC_API_KEY",
    "Google Gemini": "GEMINI_API_KEY",
    "xAI Grok": "XAI_API_KEY",
}


@dataclass
class LiveResult:
    provider: str
    model_id: str
    success: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_sec: float | None = None
    estimated_cost_usd: float | None = None
    quality_note: str = ""
    response_preview: str = ""
    error: str = ""


def resolve_api_key(provider: str, session_keys: dict[str, str] | None = None) -> str:
    """Resolve API key from session, environment, or st.secrets without raising."""
    if session_keys and session_keys.get(provider):
        return session_keys[provider].strip()
    env_var = ENV_KEY_NAMES.get(provider, "")
    if env_var and os.environ.get(env_var):
        return os.environ[env_var].strip()
    try:
        import streamlit as st

        if env_var and env_var in st.secrets:
            return str(st.secrets[env_var]).strip()
    except Exception:
        pass
    return ""


def evaluate_response_quality(text: str, expected_keywords: list[str] | None = None) -> str:
    """Simple, deterministic quality check on a live response."""
    stripped = text.strip()
    if not stripped:
        return "Empty response"
    word_count = len(stripped.split())
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in stripped.lower())
        return f"{word_count} words · {hits}/{len(expected_keywords)} keyword checks matched"
    return f"Valid completion ({word_count} words)"


def run_live_prompt(
    provider: str,
    model_id: str,
    prompt: str,
    api_key: str,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
    expected_keywords: list[str] | None = None,
    timeout_sec: int = 30,
) -> LiveResult:
    """Send a single test prompt to a configured provider and measure real usage & latency."""
    if not api_key:
        return LiveResult(
            provider=provider,
            model_id=model_id,
            success=False,
            error=f"No API key configured for {provider}. Configure it in Settings or environment.",
        )

    t0 = time.perf_counter()
    try:
        if provider in ("OpenAI", "xAI Grok"):
            url = (
                "https://api.openai.com/v1/chat/completions"
                if provider == "OpenAI"
                else "https://api.x.ai/v1/chat/completions"
            )
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": 300},
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            in_tok = usage.get("prompt_tokens")
            out_tok = usage.get("completion_tokens")

        elif provider == "Anthropic Claude":
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={"model": model_id, "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]},
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            text = "".join(blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text")
            usage = data.get("usage", {})
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")

        elif provider == "Google Gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
            resp = requests.post(
                url,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates", [])
            text = (
                "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
                if cands
                else ""
            )
            usage = data.get("usageMetadata", {})
            in_tok = usage.get("promptTokenCount")
            out_tok = usage.get("candidatesTokenCount")

        else:
            return LiveResult(provider=provider, model_id=model_id, success=False, error="Unsupported provider.")

    except Exception as exc:
        return LiveResult(
            provider=provider,
            model_id=model_id,
            success=False,
            latency_sec=round(time.perf_counter() - t0, 3),
            error=str(exc),
        )

    latency = round(time.perf_counter() - t0, 3)
    cost = None
    if (
        in_tok is not None
        and out_tok is not None
        and input_price_per_1m is not None
        and output_price_per_1m is not None
    ):
        cost = (in_tok / TOKENS_PER_UNIT) * input_price_per_1m + (out_tok / TOKENS_PER_UNIT) * output_price_per_1m

    return LiveResult(
        provider=provider,
        model_id=model_id,
        success=True,
        input_tokens=int(in_tok) if in_tok is not None else None,
        output_tokens=int(out_tok) if out_tok is not None else None,
        latency_sec=latency,
        estimated_cost_usd=cost,
        quality_note=evaluate_response_quality(text, expected_keywords),
        response_preview=text.strip()[:300],
    )
