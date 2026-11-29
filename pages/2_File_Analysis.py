"""Page 2 - File Analysis: upload files locally, select task & model, and estimate tokens."""
import pandas as pd
import streamlit as st

from models.tasks import TASK_NAMES, estimate_output_tokens, get_task
from utils.data_loader import get_analysis_context, get_data, set_analysis_context
from utils.file_processor import (
    SUPPORTED_EXTENSIONS,
    format_file_size,
    is_ocr_available,
    process_file,
)
from utils.token_estimator import estimate_input_tokens, estimate_tokens_by_provider
from utils.ui import kpi_row, safe_page_link, setup_page, sidebar_status

setup_page("File Analysis", "📄")
df = get_data()
sidebar_status(df)

st.title("File analysis & token estimation")
st.caption(
    "All files are processed locally in memory. Nothing is saved permanently or sent to external AI APIs."
)

existing_ctx = get_analysis_context()
models_list = df["Model_Name"].tolist()
default_model_idx = (
    models_list.index(existing_ctx["preferred_model"])
    if existing_ctx and existing_ctx.get("preferred_model") in models_list
    else 0
)
default_task_idx = (
    TASK_NAMES.index(existing_ctx["task"])
    if existing_ctx and existing_ctx.get("task") in TASK_NAMES
    else 0
)

c_task, c_model = st.columns(2)
selected_task = c_task.selectbox("1. Select task", TASK_NAMES, index=default_task_idx)
task_spec = get_task(selected_task)
c_task.caption(task_spec.description)

preferred_model = c_model.selectbox(
    "2. Select preferred AI model",
    models_list,
    index=default_model_idx,
    format_func=lambda m: f"{m} ({df.loc[df['Model_Name'] == m, 'Provider'].iloc[0]})",
)
pref_row = df[df["Model_Name"] == preferred_model].iloc[0]
pref_provider = str(pref_row["Provider"])
c_model.caption(
    f"Pricing: ${pref_row['Input_Price_Per_1M_Tokens']:,.2f} in / "
    f"${pref_row['Output_Price_Per_1M_Tokens']:,.2f} out per 1M · "
    f"Inputs: {pref_row['Supported_Inputs']}"
)

st.subheader("3. Upload files")
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT, CSV, Python, Java, JavaScript, or other text/code files",
    accept_multiple_files=True,
    help=f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}",
)

ocr_ready = is_ocr_available()
use_ocr = st.checkbox(
    "Attempt optional Tesseract OCR on scanned PDF pages (without extractable text)",
    value=False,
    help=(
        "Tesseract OCR is available on this host."
        if ocr_ready
        else "Tesseract binary not detected on this host; normal PDF extraction still works."
    ),
)
if not ocr_ready:
    st.caption(
        "OCR note: Tesseract is not installed on this environment, so normal PDF text extraction is used "
        "and scanned pages are flagged automatically."
    )

if uploaded_files:
    results = []
    with st.spinner("Extracting text locally and estimating input tokens..."):
        for up in uploaded_files:
            res = process_file(up.name, up.getvalue(), use_ocr=use_ocr)
            results.append(res)

    summary_rows = []
    combined_texts = []
    any_scanned = False

    for res in results:
        est = estimate_input_tokens(res.text, pref_provider)
        if res.is_scanned_pdf:
            any_scanned = True
        if res.text:
            combined_texts.append(res.text)
        summary_rows.append({
            "Filename": res.filename,
            "File type": res.file_type,
            "File size": format_file_size(res.size_bytes),
            "Pages": str(res.pages) if res.pages is not None else "—",
            "Scanned pages": str(len(res.scanned_pages)) if res.pages is not None else "—",
            "Processing status": res.status,
            f"Est. input tokens ({pref_provider})": est.tokens,
        })

    st.subheader("4. Extracted file details")
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

    for res in results:
        for w in res.warnings:
            st.warning(f"**{res.filename}:** {w}")
        if res.status in ("Unsupported", "Empty", "Error"):
            st.error(f"**{res.filename}** ({res.status}): no text available for token estimation.")

    with st.expander("Extracted text previews", expanded=len(results) == 1):
        for res in results:
            st.markdown(f"**{res.filename}** — *{res.status}*")
            if res.preview:
                st.code(res.preview, language=None)
            else:
                st.caption("No extractable text preview.")

    combined_text = "\n\n".join(combined_texts)
    if not combined_text.strip():
        st.warning(
            "No extractable text was found across the uploaded files. "
            "Use the Manual Token Entry section below if you want to estimate costs anyway."
        )
    else:
        providers = sorted(df["Provider"].unique().tolist())
        provider_ests = estimate_tokens_by_provider(combined_text, providers)
        pref_in_tokens = provider_ests[pref_provider].tokens
        default_out = estimate_output_tokens(selected_task, pref_in_tokens)

        # Refresh default output token field only when file payload or task changes.
        sig = (tuple((r.filename, r.size_bytes, len(r.text)) for r in results), selected_task, use_ocr)
        if st.session_state.get("_file_out_sig") != sig:
            st.session_state["_file_out_sig"] = sig
            st.session_state["file_output_tokens"] = int(default_out)

        st.subheader("5. Token estimation")
        out_tokens = int(
            st.number_input(
                f"Estimated output tokens (task assumption for {selected_task}, editable)",
                min_value=0,
                step=100,
                key="file_output_tokens",
            )
        )
        total_tokens = pref_in_tokens + out_tokens
        pref_est = provider_ests[pref_provider]

        kpi_row([
            ("Preferred model input", f"{pref_in_tokens:,}", pref_est.method_label),
            ("Estimated output", f"{out_tokens:,}", f"Task-based ({selected_task})"),
            ("Estimated total", f"{total_tokens:,}", "Input + output"),
            ("Actual API usage", "Not measured", "Offline mode — no API calls"),
        ])

        st.write("")
        est_rows = [
            {
                "Provider": p,
                "Input tokens": est.tokens,
                "Estimation method": est.method_label,
                "Basis": est.note,
            }
            for p, est in provider_ests.items()
        ]
        st.dataframe(est_rows, hide_index=True)

        if any_scanned or task_spec.prefers_multimodal:
            st.info(
                "**Estimate notice:** Image/scanned-page token billing rules vary by provider and are not "
                "all standardized offline. Costs shown on the next pages reflect extracted text tokens only."
            )

        label = (
            results[0].filename
            if len(results) == 1
            else f"{len(results)} files ({results[0].filename}, ...)"
        )
        set_analysis_context({
            "mode": "file",
            "source_label": label,
            "task": selected_task,
            "preferred_model": preferred_model,
            "input_tokens": int(pref_in_tokens),
            "output_tokens": int(out_tokens),
            "input_tokens_by_provider": {p: e.tokens for p, e in provider_ests.items()},
            "input_methods_by_provider": {p: e.method_label for p, e in provider_ests.items()},
            "has_scanned_pages": bool(any_scanned),
        })

        n1, n2 = st.columns(2)
        with n1:
            safe_page_link("pages/3_Model_Comparison.py", label="Proceed to Model Comparison →", icon="🔍")
        with n2:
            safe_page_link("pages/4_Model_Recommendation.py", label="Proceed to Model Recommendation →", icon="⭐")

st.write("")
with st.expander("No file? Enter tokens manually", expanded=not bool(uploaded_files)):
    st.caption(
        "Fallback option when you don't have a file handy. Values entered here are clearly marked "
        "as manual estimates."
    )
    default_manual_in = (
        int(existing_ctx["input_tokens"])
        if existing_ctx and existing_ctx.get("mode") == "manual"
        else 10_000
    )
    default_manual_out = estimate_output_tokens(selected_task, default_manual_in)
    m1, m2 = st.columns(2)
    manual_in = int(
        m1.number_input("Manual input tokens", min_value=0, value=default_manual_in, step=1_000)
    )
    manual_out = int(
        m2.number_input("Manual output tokens", min_value=0, value=default_manual_out, step=500)
    )
    if st.button("Use manual token counts", type="primary"):
        if manual_in == 0 and manual_out == 0:
            st.error("Enter at least some input or output tokens.")
        else:
            providers = sorted(df["Provider"].unique().tolist())
            set_analysis_context({
                "mode": "manual",
                "source_label": "Manual entry",
                "task": selected_task,
                "preferred_model": preferred_model,
                "input_tokens": manual_in,
                "output_tokens": manual_out,
                "input_tokens_by_provider": {p: manual_in for p in providers},
                "input_methods_by_provider": {p: "Manual user input" for p in providers},
                "has_scanned_pages": False,
            })
            st.success(
                f"Saved manual workload ({manual_in:,} input / {manual_out:,} output tokens). "
                "Open Model Comparison or Model Recommendation to view results."
            )
