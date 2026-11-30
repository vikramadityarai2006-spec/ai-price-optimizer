"""Page 6 - Settings: Theme, Upload Limits, Session API Keys, and Pricing/Benchmark Data."""
import io

import pandas as pd
import streamlit as st

from models.live_benchmark import ENV_KEY_NAMES
from utils.data_loader import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    clean_dataframe,
    get_benchmarks,
    get_data,
    inspect_raw,
    reset_benchmarks,
    reset_data,
    set_data,
)
from utils.file_processor import DEFAULT_MAX_FILE_MB
from utils.ui import setup_page, sidebar_status

setup_page("Settings", "⚙️")
df = get_data()
bench_df = get_benchmarks()
sidebar_status(df)

flash = st.session_state.pop("settings_flash", None)
st.title("Settings & data management")
st.caption("Configure theme, upload safety limits, optional session API credentials, and pricing datasets.")
if flash:
    st.success(flash)

# ---- Appearance & Upload Safety ----
c1, c2 = st.columns(2)
with c1:
    st.subheader("Appearance")
    current_theme = st.session_state.get("ui_theme", "Dark")
    chosen_theme = st.radio(
        "Theme mode",
        ["Dark", "Light"],
        index=0 if current_theme == "Dark" else 1,
        horizontal=True,
        help="Dark theme is enabled by default via .streamlit/config.toml.",
    )
    if chosen_theme != current_theme:
        st.session_state["ui_theme"] = chosen_theme
        st.rerun()

with c2:
    st.subheader("File upload guardrails")
    max_mb = int(
        st.number_input(
            "Maximum file size per upload (MB)",
            min_value=1,
            max_value=100,
            value=int(st.session_state.get("max_upload_mb", DEFAULT_MAX_FILE_MB)),
            step=5,
        )
    )
    st.session_state["max_upload_mb"] = max_mb
    st.caption("Uploaded files are processed in memory only and never executed or permanently stored.")

st.markdown("---")
st.subheader("Live API credentials (optional · session-only)")
st.caption(
    "Leave blank for dataset-based estimation. Keys entered here stay only in your browser's "
    "Streamlit session memory and are never written to disk."
)
api_keys = dict(st.session_state.get("api_keys", {}))
k_cols = st.columns(2)
for idx, (prov, env_name) in enumerate(ENV_KEY_NAMES.items()):
    col = k_cols[idx % 2]
    val = col.text_input(
        f"{prov} API key ({env_name})",
        value=api_keys.get(prov, ""),
        type="password",
        key=f"key_input_{prov}",
    )
    api_keys[prov] = val
st.session_state["api_keys"] = api_keys

st.markdown("---")
st.subheader("Centralized pricing & benchmark datasets")
tab_price, tab_bench, tab_upload = st.tabs(["Pricing CSV", "Benchmarks CSV", "Upload / Reset"])

with tab_price:
    st.dataframe(df, hide_index=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button("Download pricing CSV", buf.getvalue(), "ai_models_pricing.csv", "text/csv")

with tab_bench:
    st.dataframe(bench_df, hide_index=True)
    buf_b = io.StringIO()
    bench_df.to_csv(buf_b, index=False)
    st.download_button("Download benchmarks CSV", buf_b.getvalue(), "model_benchmarks.csv", "text/csv")

with tab_upload:
    st.caption(
        f"Required pricing columns: `{', '.join(REQUIRED_COLUMNS)}`  \n"
        f"Optional: `{', '.join(OPTIONAL_COLUMNS)}`"
    )
    up = st.file_uploader("Upload replacement pricing CSV", type=["csv"], key="settings_csv_up")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            rep = inspect_raw(raw)
            if rep["missing_columns"]:
                st.error("Missing required columns: " + ", ".join(rep["missing_columns"]))
            else:
                cleaned, notes = clean_dataframe(raw)
                for n in notes:
                    st.info(n)
                st.dataframe(cleaned, hide_index=True)
                if st.button("Apply uploaded pricing dataset", type="primary"):
                    set_data(cleaned, f"Uploaded: {up.name}")
                    st.session_state["settings_flash"] = f"Loaded {len(cleaned)} models from {up.name}."
                    st.rerun()
        except Exception as exc:
            st.error(f"Could not load CSV: {exc}")

    if st.button("Reset pricing & benchmarks to bundled defaults"):
        reset_data()
        reset_benchmarks()
        st.session_state["settings_flash"] = "Reset pricing and benchmark datasets to bundled defaults."
        st.rerun()
