"""Centralized loading, validation and session-state sharing for pricing & benchmarks.

All four core modules (File Analysis, Smart Recommendation, Model Comparison,
Budget Optimizer) read from this shared pricing + benchmark catalog and unified
session context so users never have to re-enter their workload across pages.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CSV = DATA_DIR / "ai_models.csv"
BENCHMARKS_CSV = DATA_DIR / "model_benchmarks.csv"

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

BENCHMARK_SCORE_COLUMNS = [
    "Accuracy_Score",
    "Speed_Score",
    "Coding_Score",
    "Reasoning_Score",
    "Document_Score",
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
    """Turn a raw dataframe into analysis-ready pricing data."""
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


def load_benchmarks() -> pd.DataFrame:
    """Load the centralized model benchmark & capability dataset."""
    if not BENCHMARKS_CSV.exists():
        return pd.DataFrame(
            columns=["Model_Name", *BENCHMARK_SCORE_COLUMNS, "Measured_TPS",
                     "Intelligence_Index", "Benchmark_Source", "Score_Basis"]
        )
    df = pd.read_csv(BENCHMARKS_CSV)
    for col in [*BENCHMARK_SCORE_COLUMNS, "Measured_TPS", "Intelligence_Index"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_capabilities() -> pd.DataFrame:
    """Alias for load_benchmarks() to preserve compatibility."""
    return load_benchmarks()


def get_merged_catalog(models_df: pd.DataFrame, benchmarks_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combine pricing, benchmark scores, and live K-Means tier labels."""
    bench = load_benchmarks() if benchmarks_df is None else benchmarks_df
    merged = models_df.copy()
    if not bench.empty:
        merged = merged.merge(bench, on="Model_Name", how="left")
    for col in BENCHMARK_SCORE_COLUMNS:
        if col not in merged.columns:
            merged[col] = 50.0
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(50.0)
    if "Benchmark_Source" not in merged.columns:
        merged["Benchmark_Source"] = "Not provided"
    if "Score_Basis" not in merged.columns:
        merged["Score_Basis"] = "Neutral baseline (no benchmark entry)"
    merged["Benchmark_Source"] = merged["Benchmark_Source"].fillna("Not provided")
    merged["Score_Basis"] = merged["Score_Basis"].fillna("Neutral baseline (no benchmark entry)")

    try:
        from models.clustering import run_kmeans

        km = run_kmeans(models_df)
        tier_map = km.data.set_index("Model_Name")["Category"].to_dict()
        merged["Price_Tier"] = merged["Model_Name"].map(tier_map).fillna("Mid-Range")
    except (ValueError, ImportError, OSError):
        # Fallback if < 3 distinct price points or sklearn DLL blocked in restricted local environment
        combined = merged["Input_Price_Per_1M_Tokens"] + merged["Output_Price_Per_1M_Tokens"]
        if combined.nunique() >= 3:
            merged["Price_Tier"] = pd.qcut(combined.rank(method="first"), q=3, labels=["Budget", "Mid-Range", "Premium"]).astype(str)
        else:
            merged["Price_Tier"] = "Mid-Range"

    merged["Display_Tier"] = merged["Price_Tier"].replace({
        "Budget": "Budget Models",
        "Mid-Range": "Balanced Models",
        "Premium": "Premium Models",
    })
    return merged


# ---- Streamlit session helpers (imported lazily so tests don't need Streamlit) ----
def get_data() -> pd.DataFrame:
    import streamlit as st

    if "models_df" not in st.session_state:
        st.session_state["models_df"] = load_default()
        st.session_state["data_origin"] = "Bundled CSV (data/ai_models.csv)"
    return st.session_state["models_df"].copy()


def set_data(df: pd.DataFrame, origin: str) -> None:
    import streamlit as st

    st.session_state["models_df"] = df.reset_index(drop=True)
    st.session_state["data_origin"] = origin
    st.session_state.pop("lp_result", None)
    st.session_state.pop("lp_args", None)
    st.session_state.pop("lp_sig", None)


def reset_data() -> None:
    set_data(load_default(), "Bundled CSV (data/ai_models.csv)")


def get_benchmarks() -> pd.DataFrame:
    import streamlit as st

    if "benchmarks_df" not in st.session_state:
        st.session_state["benchmarks_df"] = load_benchmarks()
    return st.session_state["benchmarks_df"].copy()


def set_benchmarks(df: pd.DataFrame) -> None:
    import streamlit as st

    st.session_state["benchmarks_df"] = df.reset_index(drop=True)


def reset_benchmarks() -> None:
    set_benchmarks(load_benchmarks())


def get_analysis_context() -> dict | None:
    import streamlit as st

    return st.session_state.get("analysis_context")


def set_analysis_context(context: dict) -> None:
    import streamlit as st

    st.session_state["analysis_context"] = context


def clear_analysis_context() -> None:
    import streamlit as st

    st.session_state.pop("analysis_context", None)


def record_comparison_history(entry: dict) -> None:
    """Keep up to 5 recent comparisons in session_state for the Dashboard."""
    import streamlit as st

    hist = st.session_state.setdefault("recent_comparisons", [])
    hist.insert(0, entry)
    st.session_state["recent_comparisons"] = hist[:5]
