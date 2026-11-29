"""Loading, validating and sharing the pricing & capability datasets.

The active dataset lives in st.session_state so that all pages share consistent
pricing, context window, and capability information.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV = DATA_DIR / "ai_models.csv"
CAPABILITIES_CSV = DATA_DIR / "model_capabilities.csv"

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
OPTIONAL_COLUMNS = ["Context_Window_Tokens", "Supported_Inputs", "Price_Status"]
NUMERIC_COLUMNS = [
    "Input_Price_Per_1M_Tokens",
    "Output_Price_Per_1M_Tokens",
    "Maximum_Input_Tokens",
    "Maximum_Output_Tokens",
]


def inspect_raw(df: pd.DataFrame) -> dict:
    """Report problems in a raw dataframe without changing it."""
    cols = [str(c).strip() for c in df.columns]
    work = df.copy()
    work.columns = cols

    report = {"missing_columns": [c for c in REQUIRED_COLUMNS if c not in work.columns]}
    present = [c for c in REQUIRED_COLUMNS if c in work.columns]
    report["missing_values"] = {c: int(work[c].isna().sum()) for c in present if work[c].isna().any()}

    num_cols = list(NUMERIC_COLUMNS)
    if "Context_Window_Tokens" in work.columns:
        num_cols.append("Context_Window_Tokens")

    invalid = {}
    for c in num_cols:
        if c in work.columns:
            nums = pd.to_numeric(work[c], errors="coerce")
            not_numeric = int((nums.isna() & work[c].notna()).sum())
            non_positive = int((nums <= 0).sum())
            if not_numeric or non_positive:
                invalid[c] = {"not_numeric": not_numeric, "zero_or_negative": non_positive}
    report["invalid_values"] = invalid
    report["duplicate_models"] = int(work["Model_Name"].duplicated().sum()) if "Model_Name" in work.columns else 0
    return report


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Turn a raw dataframe into analysis-ready data.

    Returns (clean_df, notes). Raises ValueError if required columns are missing
    or no usable rows remain. Rows with missing / non-numeric / non-positive
    prices, capacities, or context windows (when present) are dropped and noted.
    """
    notes: list[str] = []
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in work.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    has_context = "Context_Window_Tokens" in work.columns
    if not has_context:
        work["Context_Window_Tokens"] = pd.NA
    if "Supported_Inputs" not in work.columns:
        work["Supported_Inputs"] = "Unspecified"
    if "Price_Status" not in work.columns:
        work["Price_Status"] = "Unspecified"

    num_cols = list(NUMERIC_COLUMNS) + (["Context_Window_Tokens"] if has_context else [])
    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work["Provider"] = work["Provider"].astype("string").str.strip()
    work["Model_Name"] = work["Model_Name"].astype("string").str.strip()
    bad_text = (
        work["Provider"].isna()
        | (work["Provider"] == "")
        | work["Model_Name"].isna()
        | (work["Model_Name"] == "")
    )
    bad_num = work[num_cols].isna().any(axis=1) | (work[num_cols] <= 0).any(axis=1)
    drop = bad_text | bad_num
    if drop.any():
        names = work.loc[drop, "Model_Name"].fillna("(no name)").astype(str).tolist()
        notes.append(f"Dropped {int(drop.sum())} row(s) with missing or invalid values: {', '.join(names)}")
    work = work.loc[~drop].copy()

    dup = work["Model_Name"].duplicated(keep="last")
    if dup.any():
        notes.append(f"Removed {int(dup.sum())} duplicate model name(s), keeping the last entry.")
        work = work.loc[~dup].copy()

    for col in ("Last_Updated", "Pricing_Source", "Supported_Inputs", "Price_Status"):
        work[col] = work[col].astype("string").fillna("Not provided").astype(str)
    work["Provider"] = work["Provider"].astype(str)
    work["Model_Name"] = work["Model_Name"].astype(str)

    if work.empty:
        raise ValueError("No valid rows remain after cleaning. Check prices and token limits.")

    cols = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    return work[cols].reset_index(drop=True), notes


def load_default() -> pd.DataFrame:
    """Load the bundled pricing CSV (works offline)."""
    clean, _ = clean_dataframe(pd.read_csv(DEFAULT_CSV))
    return clean


def load_capabilities() -> pd.DataFrame:
    """Load the editorial task-capability ratings CSV."""
    if not CAPABILITIES_CSV.exists():
        return pd.DataFrame(
            columns=["Model_Name", "Reasoning_Depth", "Coding_Quality",
                     "Document_Multimodal", "Speed_Latency", "Evidence_Basis"]
        )
    return pd.read_csv(CAPABILITIES_CSV)


# ---- Streamlit session helpers (imported lazily so tests don't need Streamlit) ----
def get_data() -> pd.DataFrame:
    """Return the active pricing dataset."""
    import streamlit as st

    if "models_df" not in st.session_state:
        st.session_state["models_df"] = load_default()
        st.session_state["data_origin"] = "Bundled CSV (data/ai_models.csv)"
    return st.session_state["models_df"].copy()


def set_data(df: pd.DataFrame, origin: str) -> None:
    import streamlit as st

    st.session_state["models_df"] = df.reset_index(drop=True)
    st.session_state["data_origin"] = origin
    # Invalidate cached LP solution so Analytics reflects dataset edits immediately.
    st.session_state.pop("lp_result", None)
    st.session_state.pop("lp_args", None)


def reset_data() -> None:
    set_data(load_default(), "Bundled CSV (data/ai_models.csv)")


def get_analysis_context() -> dict | None:
    """Return the active file-analysis or manual workload context, if set."""
    import streamlit as st

    return st.session_state.get("analysis_context")


def set_analysis_context(context: dict) -> None:
    """Store the active file-analysis or manual workload context in session_state."""
    import streamlit as st

    st.session_state["analysis_context"] = context


def clear_analysis_context() -> None:
    """Clear the active file-analysis workload from session_state."""
    import streamlit as st

    st.session_state.pop("analysis_context", None)
