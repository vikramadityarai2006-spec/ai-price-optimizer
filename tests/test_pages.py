"""Smoke tests: run every Streamlit page headlessly and verify key user flows."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_file_analysis_manual_fallback_sets_context():
    at = AppTest.from_file(str(ROOT / "pages/2_File_Analysis.py"), default_timeout=60).run()
    # Click "Use manual token counts" button
    at.button[0].click().run()
    assert not at.exception
    assert any("Saved manual workload" in s.value for s in at.success)
    assert "analysis_context" in at.session_state


def test_comparison_page_computes_opus_cost():
    at = AppTest.from_file(str(ROOT / "pages/3_Model_Comparison.py"), default_timeout=60)
    at.session_state["analysis_context"] = {
        "mode": "manual",
        "source_label": "Manual entry",
        "task": "General Text Processing",
        "preferred_model": "Claude Opus 5.5",
        "input_tokens": 1_000_000,
        "output_tokens": 500_000,
        "input_tokens_by_provider": {
            "OpenAI": 1_000_000,
            "Google Gemini": 1_000_000,
            "Anthropic Claude": 1_000_000,
            "xAI Grok": 1_000_000,
        },
        "input_methods_by_provider": {
            "OpenAI": "Manual",
            "Google Gemini": "Manual",
            "Anthropic Claude": "Manual",
            "xAI Grok": "Manual",
        },
        "has_scanned_pages": False,
    }
    at.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    # Claude Opus 5.5: $4/1M input * 1M + $20/1M out * 0.5M = $14.00
    assert "$14.00" in html


def test_recommendation_page_outputs_recommendation():
    at = AppTest.from_file(str(ROOT / "pages/4_Model_Recommendation.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Recommended model" in s.value for s in at.success)


def test_analytics_lp_budget_failure_and_success():
    at = AppTest.from_file(str(ROOT / "pages/5_Analytics.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Optimal" in s.value for s in at.success)

    # Set monthly budget to $1 and re-run LP form
    at.number_input[2].set_value(1.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("Infeasible (budget too low)" in e.value for e in at.error)
