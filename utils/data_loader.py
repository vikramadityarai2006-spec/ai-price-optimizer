"""Loading, validating and sharing the pricing dataset.

The dataset lives in st.session_state so that when you upload or edit prices on
the Data Management page, the Dashboard, K-Means and Linear Programming pages
all use the same updated data.
"""
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "ai_models.csv"

REQUIRED_COLUMNS = [
    "Provider",
    "Model_Name",
    "Input_Price_Per_1M_Tokens",
    "Output_Price_Per_1M_Tokens",
    "Maximum_Input_Tokens",
    "Maximum_Output_Tokens",
    "Last_Updated",
    "Pricing_Source",
]
OPTIONAL_COLUMNS = ["Price_Status"]
NUMERIC_COLUMNS = [
    "Input_Price_Per_1M_Tokens",
    "Output_Price_Per_1M_Tokens",
    "Maximum_Input_Tokens",
    "Maximum_Output_Tokens",
]


def inspect_raw(df: pd.DataFrame) -> dict:
    """Report problems in a raw dataframe without changing it."""
    report = {"missing_columns": [c for c in REQUIRED_COLUMNS if c not in df.columns]}
    present = [c for c in REQUIRED_COLUMNS if c in df.columns]
    report["missing_values"] = {c: int(df[c].isna().sum()) for c in present if df[c].isna().any()}
    invalid = {}
    for c in NUMERIC_COLUMNS:
        if c in df.columns:
            nums = pd.to_numeric(df[c], errors="coerce")
            not_numeric = int((nums.isna() & df[c].notna()).sum())
            non_positive = int((nums <= 0).sum())
            if not_numeric or non_positive:
                invalid[c] = {"not_numeric": not_numeric, "zero_or_negative": non_positive}
    report["invalid_values"] = invalid
    if "Model_Name" in df.columns:
        report["duplicate_models"] = int(df["Model_Name"].duplicated().sum())
    else:
        report["duplicate_models"] = 0
    return report


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Turn a raw dataframe into analysis-ready data.

    Returns (clean_df, notes). Raises ValueError if required columns are missing
    or no usable rows remain. Rows with missing / non-numeric / non-positive
    prices or capacities are dropped (and reported in notes) rather than guessed.
    """
    notes: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    if "Price_Status" not in work.columns:
        work["Price_Status"] = "Unspecified"

    for col in NUMERIC_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # Names are required; text columns get a placeholder instead of dropping the row.
    work["Provider"] = work["Provider"].astype("string").str.strip()
    work["Model_Name"] = work["Model_Name"].astype("string").str.strip()
    bad_text = work["Provider"].isna() | work["Model_Name"].isna() | (work["Model_Name"] == "")
    bad_num = work[NUMERIC_COLUMNS].isna().any(axis=1) | (work[NUMERIC_COLUMNS] <= 0).any(axis=1)
    drop = bad_text | bad_num
    if drop.any():
        names = work.loc[drop, "Model_Name"].fillna("(no name)").astype(str).tolist()
        notes.append(f"Dropped {int(drop.sum())} row(s) with missing or invalid values: {', '.join(names)}")
    work = work.loc[~drop].copy()

    dup = work["Model_Name"].duplicated(keep="last")
    if dup.any():
        notes.append(f"Removed {int(dup.sum())} duplicate model name(s), keeping the last entry.")
        work = work.loc[~dup].copy()

    for col in ("Last_Updated", "Pricing_Source", "Price_Status"):
        work[col] = work[col].astype("string").fillna("Not provided").astype(str)
    work["Provider"] = work["Provider"].astype(str)
    work["Model_Name"] = work["Model_Name"].astype(str)

    if work.empty:
        raise ValueError("No valid rows remain after cleaning. Check prices and token limits.")

    cols = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    return work[cols].reset_index(drop=True), notes


def load_default() -> pd.DataFrame:
    """Load the bundled CSV (works offline)."""
    clean, _ = clean_dataframe(pd.read_csv(DEFAULT_CSV))
    return clean


# ---- Streamlit session helpers (imported lazily so tests don't need Streamlit) ----
def get_data() -> pd.DataFrame:
    """Return the dataset every page should use."""
    import streamlit as st

    if "models_df" not in st.session_state:
        st.session_state["models_df"] = load_default()
        st.session_state["data_origin"] = "Bundled CSV (data/ai_models.csv)"
    return st.session_state["models_df"].copy()


def set_data(df: pd.DataFrame, origin: str) -> None:
    import streamlit as st

    st.session_state["models_df"] = df.reset_index(drop=True)
    st.session_state["data_origin"] = origin


def reset_data() -> None:
    set_data(load_default(), "Bundled CSV (data/ai_models.csv)")
