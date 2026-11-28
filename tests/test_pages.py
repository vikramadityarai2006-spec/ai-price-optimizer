"""Smoke tests: run every Streamlit page headlessly and make sure nothing crashes."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_optimizer_page_budget_failure_message():
    at = AppTest.from_file(str(ROOT / "pages/5_Cost_Optimization.py"), default_timeout=60).run()
    at.number_input[2].set_value(1.0)          # budget $1
    at.button[0].click().run()
    assert not at.exception
    assert any("Infeasible (budget too low)" in e.value for e in at.error)


def test_optimizer_page_success_default():
    at = AppTest.from_file(str(ROOT / "pages/5_Cost_Optimization.py"), default_timeout=60).run()
    assert any("Optimal" in s.value for s in at.success)


def test_calculator_values():
    at = AppTest.from_file(str(ROOT / "pages/3_Token_Calculator.py"), default_timeout=60).run()
    at.selectbox[0].set_value("Claude Opus 5.5").run()       # $4 in / $20 out per 1M
    html = " ".join(m.value for m in at.markdown)
    assert "$4.00" in html          # 1M input tokens x $4
    assert "$10.00" in html         # 500K output tokens x $20
    assert "$14.00" in html         # total


def test_updated_dataset_is_used_by_kmeans_and_optimizer():
    """Edits on the Data Management page live in session_state; every page must use them."""
    from utils.data_loader import load_default
    df = load_default().head(9).copy()
    df.loc[0, "Input_Price_Per_1M_Tokens"] = 0.01   # make model 0 absurdly cheap

    km = AppTest.from_file(str(ROOT / "pages/4_KMeans_Analysis.py"), default_timeout=60)
    km.session_state["models_df"] = df
    km.run()
    assert not km.exception
    assert "9 models" in " ".join(m.value for m in km.sidebar.caption) or "9 models" in " ".join(
        c.value for c in km.sidebar.caption)

    lp = AppTest.from_file(str(ROOT / "pages/5_Cost_Optimization.py"), default_timeout=60)
    lp.session_state["models_df"] = df
    lp.run()
    assert not lp.exception
    assert any("of 9 allowed" in m.value for m in lp.markdown)
