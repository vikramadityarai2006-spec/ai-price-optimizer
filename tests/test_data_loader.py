import pandas as pd
import pytest

from utils.data_loader import REQUIRED_COLUMNS, clean_dataframe, inspect_raw, load_default


def _row(**kw):
    base = dict(Provider="P", Model_Name="M", Input_Price_Per_1M_Tokens=1.0, Output_Price_Per_1M_Tokens=2.0,
                Maximum_Input_Tokens=1_000_000, Maximum_Output_Tokens=500_000,
                Last_Updated="2026-01-01", Pricing_Source="test")
    base.update(kw)
    return base


def test_bundled_csv_is_valid():
    df = load_default()
    assert len(df) == 12
    assert set(df["Provider"]) == {"OpenAI", "Google Gemini", "Anthropic Claude", "xAI Grok"}
    assert (df["Input_Price_Per_1M_Tokens"] > 0).all() and (df["Output_Price_Per_1M_Tokens"] > 0).all()
    assert (df["Context_Window_Tokens"] > 0).all()
    assert all(c in df.columns for c in REQUIRED_COLUMNS)


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing required"):
        clean_dataframe(pd.DataFrame([{"Provider": "x"}]))


def test_missing_price_dropped_and_reported():
    raw = pd.DataFrame([_row(Model_Name="A"), _row(Model_Name="B", Input_Price_Per_1M_Tokens=None)])
    clean, notes = clean_dataframe(raw)
    assert list(clean["Model_Name"]) == ["A"]
    assert any("Dropped 1" in n for n in notes)
    assert inspect_raw(raw)["missing_values"]["Input_Price_Per_1M_Tokens"] == 1


def test_invalid_prices_detected():
    raw = pd.DataFrame([_row(Model_Name="A"), _row(Model_Name="B", Output_Price_Per_1M_Tokens="abc"),
                        _row(Model_Name="C", Input_Price_Per_1M_Tokens=-3)])
    rep = inspect_raw(raw)
    assert rep["invalid_values"]["Output_Price_Per_1M_Tokens"]["not_numeric"] == 1
    assert rep["invalid_values"]["Input_Price_Per_1M_Tokens"]["zero_or_negative"] == 1
    clean, _ = clean_dataframe(raw)
    assert list(clean["Model_Name"]) == ["A"]


def test_all_rows_invalid_raises():
    with pytest.raises(ValueError, match="No valid rows"):
        clean_dataframe(pd.DataFrame([_row(Input_Price_Per_1M_Tokens=0)]))


def test_duplicates_removed():
    clean, notes = clean_dataframe(pd.DataFrame([_row(), _row(Input_Price_Per_1M_Tokens=9.0)]))
    assert len(clean) == 1 and clean.iloc[0]["Input_Price_Per_1M_Tokens"] == 9.0
