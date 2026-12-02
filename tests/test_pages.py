"""End-to-end smoke tests across all 6 pages and cross-page workflow state."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_file_analysis_manual_workload_and_sample_loading():
    at = AppTest.from_file(str(ROOT / "pages/2_File_Analysis.py"), default_timeout=60).run()
    save_btn = next(b for b in at.button if "Save manual workload" in b.label)
    save_btn.click().run()
    assert not at.exception
    assert any("Saved workload" in s.value for s in at.success)
    assert "analysis_context" in at.session_state

    # Also test loading an illustrative sample file
    sample_btn = next(b for b in at.button if "Load sample" in b.label)
    sample_btn.click().run()
    assert not at.exception
    assert at.session_state["analysis_context"]["mode"] == "file"


def test_smart_recommendation_page_renders_card():
    at = AppTest.from_file(str(ROOT / "pages/3_Smart_Recommendation.py"), default_timeout=60).run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Recommended Model" in html


def test_budget_optimizer_live_recalculation_and_p8_lp():
    at = AppTest.from_file(str(ROOT / "pages/5_Budget_Optimizer.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Optimal multi-task plan found" in s.value for s in at.success)

    # Lower monthly budget to $0.01 -> multi-task LP reports infeasible_budget cleanly
    at.number_input[0].set_value(0.01).run()
    assert not at.exception
    assert any("infeasible_budget" in e.value for e in at.error)


def test_settings_theme_toggle():
    at = AppTest.from_file(str(ROOT / "pages/6_Settings.py"), default_timeout=60).run()
    at.radio[0].set_value("Light").run()
    assert not at.exception
    assert at.session_state["ui_theme"] == "Light"
