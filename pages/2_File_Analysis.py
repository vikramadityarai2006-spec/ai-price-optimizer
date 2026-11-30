"""Page 2 - File Analysis & Cost Estimator."""
import pandas as pd
import plotly.express as px
import streamlit as st

from models.tasks import OUTPUT_LENGTH_MULTIPLIERS, TASK_NAMES, estimate_output_tokens, get_task
from utils.calculations import TOKENS_PER_UNIT, format_tokens, format_usd
from utils.data_loader import (
    clear_analysis_context,
    get_analysis_context,
    get_benchmarks,
    get_data,
    get_merged_catalog,
    record_comparison_history,
    set_analysis_context,
)
from utils.file_processor import (
    DEFAULT_MAX_FILE_MB,
    SUPPORTED_EXTENSIONS,
    format_file_size,
    is_ocr_available,
    process_file,
)
from utils.token_estimator import estimate_input_tokens, estimate_tokens_by_provider
from utils.ui import PROVIDER_COLORS, kpi_row, safe_page_link, setup_page, sidebar_status, style_plot

setup_page("File Analysis", "📄")
df = get_data()
catalog = get_merged_catalog(df, get_benchmarks())
sidebar_status(df)

st.title("File analysis & cost estimator")
st.caption(
    "Upload documents, spreadsheets, or code files locally in memory to inspect complexity, "
    "estimate provider-specific tokens, and compare processing costs."
)

if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0

max_mb = int(st.session_state.get("max_upload_mb", DEFAULT_MAX_FILE_MB))
existing_ctx = get_analysis_context()

# ---- Step A: Task, output length & upload controls ----
c_task, c_len, c_ocr = st.columns([2, 1, 1])
default_task_idx = (
    TASK_NAMES.index(existing_ctx["task"])
    if existing_ctx and existing_ctx.get("task") in TASK_NAMES
    else 0
)
selected_task = c_task.selectbox("Task category", TASK_NAMES, index=default_task_idx)
task_spec = get_task(selected_task)
c_task.caption(task_spec.description)

length_options = list(OUTPUT_LENGTH_MULTIPLIERS.keys())
length_setting = c_len.selectbox("Expected output length", length_options, index=1)

ocr_ready = is_ocr_available()
use_ocr = c_ocr.checkbox(
    "OCR scanned PDFs",
    value=False,
    help="Uses Tesseract OCR when installed; normal PDFs work without OCR.",
)
c_ocr.caption("OCR ready" if ocr_ready else "OCR binary not installed")

up_col, clr_col = st.columns([5, 1])
uploaded_files = up_col.file_uploader(
    f"Drag and drop files (max {max_mb} MB each)",
    accept_multiple_files=True,
    key=f"file_uploader_{st.session_state['uploader_nonce']}",
    help=f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
)
if clr_col.button("Clear all", help="Remove all uploaded files and reset active file workload"):
    st.session_state["uploader_nonce"] += 1
    clear_analysis_context()
    st.rerun()

if uploaded_files:
    results = []
    with st.spinner("Analyzing uploaded files locally..."):
        for up in uploaded_files:
            results.append(process_file(up.name, up.getvalue(), use_ocr=use_ocr, max_file_mb=max_mb))

    # Build complexity summary table
    summary_rows = []
    combined_texts = []
    any_scanned = False
    any_code = False

    for res in results:
        est_ref = estimate_input_tokens(res.text, "OpenAI", is_code=res.is_code_file)
        if res.is_scanned_pdf:
            any_scanned = True
        if res.is_code_file:
            any_code = True
        if res.text:
            combined_texts.append(res.text)

        summary_rows.append({
            "File name": res.filename,
            "Format": res.file_type,
            "File size": format_file_size(res.size_bytes),
            "Status": res.status,
            "Pages": str(res.pages) if res.pages is not None else "—",
            "Words": f"{res.word_count:,}",
            "Characters": f"{res.char_count:,}",
            "Rows × Cols": f"{res.rows:,} × {res.columns}" if res.rows is not None and res.columns is not None else "—",
            "Sheets": str(res.sheets) if res.sheets is not None else "—",
            "Lines of code": f"{res.lines_of_code:,}" if res.lines_of_code is not None else "—",
            "Est. tokens (tiktoken ref)": f"{est_ref.tokens:,}",
        })

    st.subheader("Uploaded files & complexity summary")
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

    for res in results:
        for w in res.warnings:
            st.warning(f"**{res.filename}:** {w}")
        if res.status in ("Unsupported", "Empty", "Error"):
            st.error(f"**{res.filename}** ({res.status}): cannot estimate tokens from this file.")

    with st.expander("Extracted text previews", expanded=len(results) == 1):
        for res in results:
            st.markdown(f"**{res.filename}** — *{res.status}*")
            if res.preview:
                st.code(res.preview, language=None)
            else:
                st.caption("No extractable text preview.")

    combined_text = "\n\n".join(combined_texts)
    if combined_text.strip():
        providers = sorted(df["Provider"].unique().tolist())
        provider_ests = estimate_tokens_by_provider(combined_text, providers, is_code=any_code)
        ref_tokens = provider_ests.get("OpenAI", next(iter(provider_ests.values()))).tokens
        auto_out = estimate_output_tokens(selected_task, ref_tokens, length_setting=length_setting)

        sig = (
            tuple((r.filename, r.size_bytes, len(r.text)) for r in results),
            selected_task,
            length_setting,
            use_ocr,
        )
        if st.session_state.get("_file_sig") != sig:
            st.session_state["_file_sig"] = sig
            st.session_state["fa_expected_out"] = int(auto_out)

        st.subheader("Provider-aware token estimation")
        out_tokens = int(
            st.number_input(
                f"Expected output tokens ({selected_task}, {length_setting} — editable)",
                min_value=0,
                step=100,
                key="fa_expected_out",
            )
        )

        total_words = sum(r.word_count for r in results)
        total_chars = sum(r.char_count for r in results)
        kpi_row([
            ("OpenAI tokens (tiktoken)", f"{ref_tokens:,}", "Tokenizer-derived (o200k_base)"),
            ("Expected output tokens", f"{out_tokens:,}", f"{selected_task} ({length_setting})"),
            ("Total estimated tokens", f"{ref_tokens + out_tokens:,}", "Input + expected output"),
            ("Content volume", f"{total_words:,} words", f"{total_chars:,} characters (file size ≠ tokens)"),
        ])

        st.write("")
        est_table = [
            {
                "Provider": p,
                "Estimated input tokens": est.tokens,
                "Total estimated tokens": est.tokens + out_tokens,
                "Token estimation methodology": est.method_label,
                "Details": est.note,
            }
            for p, est in provider_ests.items()
        ]
        st.dataframe(est_table, hide_index=True)

        if any_scanned or task_spec.prefers_multimodal:
            st.warning(
                "**Text-only vs Multimodal notice:** Uploaded PDF(s) contain scanned pages or a multimodal "
                "document task is selected. Costs below reflect **extracted text tokens only** and are "
                "estimates, not actual API billing."
            )
        else:
            st.caption(
                "Note: Estimates are for planning only (not actual API billing). File byte size does not "
                "determine token count—tokens depend on text density and provider tokenization."
            )

        # ---- Cost Calculation across all supported models ----
        cost_df = catalog.copy()
        cost_df["Input_Tokens"] = cost_df["Provider"].map(lambda p: provider_ests[p].tokens)
        cost_df["Output_Tokens"] = out_tokens
        cost_df["Input_Cost_USD"] = (
            cost_df["Input_Tokens"] * cost_df["Input_Price_Per_1M_Tokens"]
        ) / TOKENS_PER_UNIT
        cost_df["Output_Cost_USD"] = (
            cost_df["Output_Tokens"] * cost_df["Output_Price_Per_1M_Tokens"]
        ) / TOKENS_PER_UNIT
        cost_df["Total_Cost_USD"] = cost_df["Input_Cost_USD"] + cost_df["Output_Cost_USD"]
        cost_df["Fits_Context"] = cost_df["Context_Window_Tokens"].isna() | (
            (cost_df["Input_Tokens"] + cost_df["Output_Tokens"]) <= cost_df["Context_Window_Tokens"]
        )
        cost_df = cost_df.sort_values(["Fits_Context", "Total_Cost_USD"], ascending=[False, True]).reset_index(drop=True)

        suitable = cost_df[cost_df["Fits_Context"]]
        cheapest = suitable.iloc[0] if not suitable.empty else cost_df.iloc[0]
        priciest = cost_df.sort_values("Total_Cost_USD", ascending=False).iloc[0]
        savings = float(priciest["Total_Cost_USD"] - cheapest["Total_Cost_USD"])

        st.subheader("Estimated processing cost across models")
        kpi_row([
            ("Cheapest suitable model", str(cheapest["Model_Name"]), format_usd(float(cheapest["Total_Cost_USD"]))),
            ("Most expensive model", str(priciest["Model_Name"]), format_usd(float(priciest["Total_Cost_USD"]))),
            ("Estimated savings", format_usd(max(0.0, savings)), "cheapest suitable vs priciest"),
        ])

        st.write("")
        st.dataframe(
            cost_df[[
                "Provider",
                "Model_Name",
                "Display_Tier",
                "Input_Price_Per_1M_Tokens",
                "Output_Price_Per_1M_Tokens",
                "Input_Cost_USD",
                "Output_Cost_USD",
                "Total_Cost_USD",
                "Fits_Context",
            ]],
            hide_index=True,
            column_config={
                "Model_Name": "Model name",
                "Display_Tier": "Tier",
                "Input_Price_Per_1M_Tokens": st.column_config.NumberColumn("Input $/1M", format="$%.2f"),
                "Output_Price_Per_1M_Tokens": st.column_config.NumberColumn("Output $/1M", format="$%.2f"),
                "Input_Cost_USD": st.column_config.NumberColumn("Est. input cost", format="$%.6f"),
                "Output_Cost_USD": st.column_config.NumberColumn("Est. output cost", format="$%.6f"),
                "Total_Cost_USD": st.column_config.NumberColumn("Total est. cost", format="$%.6f"),
                "Fits_Context": "Fits context",
            },
        )

        fig = px.bar(
            cost_df.sort_values("Total_Cost_USD"),
            x="Total_Cost_USD",
            y="Model_Name",
            color="Provider",
            orientation="h",
            color_discrete_map=PROVIDER_COLORS,
            title="Estimated cost per request across all models (USD)",
            labels={"Total_Cost_USD": "Estimated cost (USD)", "Model_Name": ""},
            hover_data={"Input_Cost_USD": ":.6f", "Output_Cost_USD": ":.6f"},
        )
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(style_plot(fig, 440), use_container_width=True)

        source_label = (
            results[0].filename if len(results) == 1 else f"{len(results)} files ({results[0].filename}, ...)"
        )
        set_analysis_context({
            "mode": "file",
            "source_label": source_label,
            "task": selected_task,
            "output_length": length_setting,
            "input_tokens": int(ref_tokens),
            "output_tokens": int(out_tokens),
            "input_tokens_by_provider": {p: e.tokens for p, e in provider_ests.items()},
            "input_methods_by_provider": {p: e.method_label for p, e in provider_ests.items()},
            "has_scanned_pages": bool(any_scanned),
            "monthly_budget": float(existing_ctx.get("monthly_budget", 100.0)) if existing_ctx else 100.0,
            "monthly_requests": int(existing_ctx.get("monthly_requests", 1_000)) if existing_ctx else 1_000,
        })
        record_comparison_history({
            "Source": source_label,
            "Task": selected_task,
            "Input tokens": f"{ref_tokens:,}",
            "Output tokens": f"{out_tokens:,}",
            "Cheapest model": str(cheapest["Model_Name"]),
            "Cheapest cost": format_usd(float(cheapest["Total_Cost_USD"])),
        })

        n1, n2, n3 = st.columns(3)
        with n1:
            safe_page_link("pages/3_Smart_Recommendation.py", label="Next: Smart Recommendation →", icon="⭐")
        with n2:
            safe_page_link("pages/4_Model_Comparison.py", label="Compare Performance →", icon="⚖️")
        with n3:
            safe_page_link("pages/5_Budget_Optimizer.py", label="Optimize Monthly Budget →", icon="🎯")

st.write("")
with st.expander("No file? Enter token counts manually", expanded=not bool(uploaded_files)):
    st.caption("Use manual inputs if you want to run Recommendations, Comparison, or Budget Optimization without uploading a file.")
    m1, m2, m3, m4 = st.columns(4)
    manual_in = int(
        m1.number_input(
            "Average input tokens",
            min_value=0,
            value=int(existing_ctx["input_tokens"]) if existing_ctx else 5_000,
            step=500,
        )
    )
    manual_out = int(
        m2.number_input(
            "Expected output tokens",
            min_value=0,
            value=estimate_output_tokens(selected_task, manual_in, length_setting),
            step=100,
        )
    )
    manual_reqs = int(
        m3.number_input(
            "Expected monthly requests",
            min_value=1,
            value=int(existing_ctx.get("monthly_requests", 1_000)) if existing_ctx else 1_000,
            step=500,
        )
    )
    manual_budget = float(
        m4.number_input(
            "Monthly budget (USD)",
            min_value=0.0,
            value=float(existing_ctx.get("monthly_budget", 100.0)) if existing_ctx else 100.0,
            step=25.0,
        )
    )
    if st.button("Save manual workload", type="primary"):
        if manual_in == 0 and manual_out == 0:
            st.error("Enter at least some input or output tokens.")
        else:
            providers = sorted(df["Provider"].unique().tolist())
            set_analysis_context({
                "mode": "manual",
                "source_label": "Manual entry",
                "task": selected_task,
                "output_length": length_setting,
                "input_tokens": manual_in,
                "output_tokens": manual_out,
                "input_tokens_by_provider": {p: manual_in for p in providers},
                "input_methods_by_provider": {p: "Manual user input" for p in providers},
                "has_scanned_pages": False,
                "monthly_budget": manual_budget,
                "monthly_requests": manual_reqs,
            })
            st.success(
                f"Saved workload ({manual_in:,} in / {manual_out:,} out, {manual_reqs:,} req/mo, "
                f"${manual_budget:,.2f}/mo budget). Continue to Smart Recommendation or Budget Optimizer."
            )
