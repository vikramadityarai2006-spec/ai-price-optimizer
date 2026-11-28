"""Page 6 - Data management: view, edit, upload, validate and download pricing data."""
import io

import pandas as pd
import streamlit as st

from utils.data_loader import (OPTIONAL_COLUMNS, REQUIRED_COLUMNS, clean_dataframe, get_data,
                               inspect_raw, reset_data, set_data)
from utils.ui import setup_page, sidebar_status

setup_page("Data Management", "🗂️")

# Show one-off messages left by the previous run (set before st.rerun()).
flash = st.session_state.pop("flash", None)
df = get_data()
sidebar_status(df)

st.title("Data management")
st.caption("Changes made here are used by the Dashboard, K-Means and Linear Programming pages immediately.")
if flash:
    st.success(flash)

tab_view, tab_edit, tab_upload, tab_download = st.tabs(["Current data", "Edit prices", "Upload CSV", "Download"])


def report_problems(raw: pd.DataFrame) -> None:
    """Show missing columns / values / invalid prices found in a raw dataframe."""
    rep = inspect_raw(raw)
    if rep["missing_columns"]:
        st.error("Missing required column(s): " + ", ".join(rep["missing_columns"]))
    if rep["missing_values"]:
        st.warning("Missing values: " + ", ".join(f"{k} ({v})" for k, v in rep["missing_values"].items()))
    for col, info in rep["invalid_values"].items():
        st.warning(f"Invalid values in {col}: {info['not_numeric']} not numeric, "
                   f"{info['zero_or_negative']} zero or negative")
    if rep["duplicate_models"]:
        st.warning(f"{rep['duplicate_models']} duplicate model name(s).")
    if not (rep["missing_columns"] or rep["missing_values"] or rep["invalid_values"] or rep["duplicate_models"]):
        st.success("No problems found.")


with tab_view:
    st.markdown(f"**{len(df)} models** · source: {st.session_state.get('data_origin')}")
    st.dataframe(df, hide_index=True)
    with st.expander("Data quality report"):
        report_problems(df)
    if st.button("Reset to bundled dataset"):
        reset_data()
        st.session_state["flash"] = "Dataset reset to the bundled CSV."
        st.rerun()

with tab_edit:
    st.write("Edit any cell, add rows at the bottom, or delete rows, then apply. "
             "Invalid rows (missing name, price or capacity ≤ 0) are dropped and listed.")
    edited = st.data_editor(
        df, num_rows="dynamic", hide_index=True, key="editor",
        column_config={
            "Input_Price_Per_1M_Tokens": st.column_config.NumberColumn("Input $/1M", min_value=0.0, format="%.4f"),
            "Output_Price_Per_1M_Tokens": st.column_config.NumberColumn("Output $/1M", min_value=0.0, format="%.4f"),
            "Maximum_Input_Tokens": st.column_config.NumberColumn("Max input tokens", min_value=0, format="%d"),
            "Maximum_Output_Tokens": st.column_config.NumberColumn("Max output tokens", min_value=0, format="%d"),
        })
    if st.button("Apply changes", type="primary"):
        try:
            cleaned, notes = clean_dataframe(pd.DataFrame(edited))
            set_data(cleaned, "Edited in app")
            st.session_state["flash"] = "Pricing updated. " + " ".join(notes)
            st.rerun()
        except ValueError as e:
            st.error(str(e))

with tab_upload:
    st.markdown("Required columns: `" + "`, `".join(REQUIRED_COLUMNS) + "`  \n"
                "Optional: `" + "`, `".join(OPTIONAL_COLUMNS) + "`. Prices are USD per 1M tokens.")
    template = pd.DataFrame([{
        "Provider": "Example", "Model_Name": "Demo Model", "Input_Price_Per_1M_Tokens": 1.0,
        "Output_Price_Per_1M_Tokens": 4.0, "Maximum_Input_Tokens": 100_000_000,
        "Maximum_Output_Tokens": 20_000_000, "Last_Updated": "2026-01-01",
        "Pricing_Source": "Demonstration value", "Price_Status": "Demonstration"}])
    st.download_button("Download CSV template", template.to_csv(index=False), "template.csv", "text/csv")

    up = st.file_uploader("Upload a pricing CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as e:  # unreadable / not a CSV
            st.error(f"Could not read this file as CSV: {e}")
            raw = None
        if raw is not None:
            if raw.empty:
                st.error("The file has no rows.")
            else:
                st.write(f"Read {len(raw)} rows and {len(raw.columns)} columns.")
                report_problems(raw)
                try:
                    cleaned, notes = clean_dataframe(raw)
                except ValueError as e:
                    st.error(f"Cannot use this file: {e}")
                else:
                    for n in notes:
                        st.info(n)
                    st.write(f"**{len(cleaned)} valid models** ready to use:")
                    st.dataframe(cleaned, hide_index=True)
                    if st.button("Use this dataset", type="primary"):
                        set_data(cleaned, f"Uploaded: {up.name}")
                        st.session_state["flash"] = f"Now using {len(cleaned)} models from {up.name}."
                        st.rerun()

with tab_download:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button("Download current dataset (CSV)", buf.getvalue(), "ai_models_updated.csv",
                       "text/csv", type="primary")
    st.caption("On Streamlit Community Cloud, changes live only in your browser session. "
               "Download the CSV and replace data/ai_models.csv in GitHub to make them permanent.")
