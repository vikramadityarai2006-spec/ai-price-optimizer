"""Page 2 - File Analysis & Cost Estimator: Split intake workspace and tabbed results."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from models.tasks import OUTPUT_LENGTH_MULTIPLIERS, TASK_NAMES, estimate_output_tokens, get_task
from utils.calculations import TOKENS_PER_UNIT, format_usd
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
from utils.ui import (
    PROVIDER_COLORS,
    kpi_row,
    page_header,
    safe_page_link,
    setup_page,
    sidebar_status,
    style_plot,
    workflow_stepper,
)

setup_page("File Analysis", "📄")
df = get_data()
catalog = get_merged_catalog(df, get_benchmarks())
sidebar_status(df)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"
SAMPLE_FILES = sorted(p.name for p in SAMPLES_DIR.glob("*")) if SAMPLES_DIR.exists() else []

page_header(
    eyebrow="Step 1 · Intake & Estimation",
    title="File analysis & cost estimator",
    subtitle="Upload documents, spreadsheets, or code locally in memory to inspect complexity, estimate provider-specific tokens, and compare model costs.",
    badge="Offline · Zero data leaves session",
)
workflow_stepper(1)

if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0

max_mb = int(st.session_state.get("max_upload_mb", DEFAULT_MAX_FILE_MB))
existing_ctx = get_analysis_context()
default_task_idx = (
    TASK_NAMES.index(existing_ctx["task"])
    if existing_ctx and existing_ctx.get("task") in TASK_NAMES
    else 0
)

# ---- Split Intake Workspace: Left = File/Sample Intake, Right = Task & Manual Fallback ----
left_intake, right_config = st.columns([7, 5], gap="large")

with left_intake:
    with st.container(border=True):
        tab_up, tab_sample = st.tabs(["Upload files", "Load illustrative sample"])

        with tab_up:
            u_col, clr_col = st.columns([5, 1])
            uploaded_files = u_col.file_uploader(
                f"Drag & drop PDF, DOCX, XLSX, CSV, TXT, JSON, Python, Java, JS (max {max_mb} MB)",
                accept_multiple_files=True,
                key=f"file_uploader_{st.session_state['uploader_nonce']}",
                help=f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}",
            )
            if clr_col.button("Clear all", help="Remove uploaded files and reset active workload", width="stretch"):
                st.session_state["uploader_nonce"] += 1
                st.session_state.pop("active_sample_file", None)
                clear_analysis_context()
                st.rerun()

        with tab_sample:
            if SAMPLE_FILES:
                s1, s2 = st.columns([3, 1])
                picked_sample = s1.selectbox("Choose illustrative sample", SAMPLE_FILES)
                if s2.button("Load sample", width="stretch"):
                    st.session_state["active_sample_file"] = picked_sample
                st.caption("Illustrative sample files in `assets/samples/` for quick testing.")
            else:
                st.caption("No sample files present.")

        ocr_ready = is_ocr_available()
        o1, o2 = st.columns([3, 2])
        use_ocr = o1.checkbox(
            "Enable optional Tesseract OCR for scanned PDF pages",
            value=False,
        )
        o2.caption("Tesseract ready" if ocr_ready else "OCR binary absent (normal PDFs OK)")

with right_config:
    with st.container(border=True):
        tab_task_cfg, tab_manual = st.tabs(["Task & output length", "Manual token entry"])

        with tab_task_cfg:
            selected_task = st.selectbox("Task category", TASK_NAMES, index=default_task_idx)
            task_spec = get_task(selected_task)
            st.caption(task_spec.description)
            length_setting = st.segmented_control(
                "Expected output length",
                list(OUTPUT_LENGTH_MULTIPLIERS.keys()),
                default="Medium",
            ) or "Medium"

        with tab_manual:
            st.caption("No file handy? Enter average token counts directly.")
            m1, m2 = st.columns(2)
            manual_in = int(
                m1.number_input(
                    "Avg input tokens",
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
            m3, m4 = st.columns(2)
            manual_reqs = int(
                m3.number_input(
                    "Monthly requests",
                    min_value=1,
                    value=int(existing_ctx.get("monthly_requests", 1_000)) if existing_ctx else 1_000,
                    step=500,
                )
            )
            manual_budget = float(
                m4.number_input(
                    "Monthly budget ($)",
                    min_value=0.0,
                    value=float(existing_ctx.get("monthly_budget", 100.0)) if existing_ctx else 100.0,
                    step=25.0,
                )
            )
            if st.button("Save manual workload", type="primary", width="stretch"):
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
                    st.success(f"Saved workload ({manual_in:,} in / {manual_out:,} out, {manual_reqs:,} req/mo).")

# ---- Resolve inputs from uploaded files or loaded sample ----
file_payloads: list[tuple[str, bytes]] = []
if uploaded_files:
    file_payloads = [(up.name, up.getvalue()) for up in uploaded_files]
elif st.session_state.get("active_sample_file"):
    sample_path = SAMPLES_DIR / st.session_state["active_sample_file"]
    if sample_path.exists():
        file_payloads = [(sample_path.name, sample_path.read_bytes())]

if file_payloads:
    results = []
    with st.spinner("Extracting content and computing complexity metrics..."):
        for fname, fbytes in file_payloads:
            results.append(process_file(fname, fbytes, use_ocr=use_ocr, max_file_mb=max_mb))

    summary_rows = []
    combined_texts = []
    any_scanned = False
    any_code = False

    for res in results:
        est_ref = estimate_input_tokens(res.text, "OpenAI", is_code=res.is_code_file)
        any_scanned = any_scanned or res.is_scanned_pdf
        any_code = any_code or res.is_code_file
        if res.text:
            combined_texts.append(res.text)

        summary_rows.append({
            "File name": res.filename,
            "Format": res.file_type,
            "Size": format_file_size(res.size_bytes),
            "Status": res.status,
            "Pages": str(res.pages) if res.pages is not None else "—",
            "Words": f"{res.word_count:,}",
            "Chars": f"{res.char_count:,}",
            "Rows × Cols": f"{res.rows:,} × {res.columns}" if res.rows is not None and res.columns is not None else "—",
            "Sheets": str(res.sheets) if res.sheets is not None else "—",
            "LOC": f"{res.lines_of_code:,}" if res.lines_of_code is not None else "—",
            "Est. tokens (tiktoken)": f"{est_ref.tokens:,}",
        })

    for res in results:
        for w in res.warnings:
            st.warning(f"**{res.filename}:** {w}")
        if res.status in ("Unsupported", "Empty", "Error"):
            st.error(f"**{res.filename}** ({res.status}): cannot estimate tokens from this file.")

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

        out_edit_col, spacer_col = st.columns([4, 8])
        out_tokens = int(
            out_edit_col.number_input(
                f"Expected output tokens ({selected_task}, {length_setting} — editable)",
                min_value=0,
                step=100,
                key="fa_expected_out",
            )
        )

        # Compute costs
        cost_df = catalog.copy()
        cost_df["Input_Tokens"] = cost_df["Provider"].map(lambda p: provider_ests[p].tokens)
        cost_df["Output_Tokens"] = out_tokens
        cost_df["Input_Cost_USD"] = (cost_df["Input_Tokens"] * cost_df["Input_Price_Per_1M_Tokens"]) / TOKENS_PER_UNIT
        cost_df["Output_Cost_USD"] = (cost_df["Output_Tokens"] * cost_df["Output_Price_Per_1M_Tokens"]) / TOKENS_PER_UNIT
        cost_df["Total_Cost_USD"] = cost_df["Input_Cost_USD"] + cost_df["Output_Cost_USD"]
        cost_df["Fits_Context"] = cost_df["Context_Window_Tokens"].isna() | (
            (cost_df["Input_Tokens"] + cost_df["Output_Tokens"]) <= cost_df["Context_Window_Tokens"]
        )
        cost_df = cost_df.sort_values(["Fits_Context", "Total_Cost_USD"], ascending=[False, True]).reset_index(drop=True)

        suitable = cost_df[cost_df["Fits_Context"]]
        cheapest = suitable.iloc[0] if not suitable.empty else cost_df.iloc[0]
        priciest = cost_df.sort_values("Total_Cost_USD", ascending=False).iloc[0]
        savings = float(priciest["Total_Cost_USD"] - cheapest["Total_Cost_USD"])

        kpi_row([
            ("OpenAI tokens (tiktoken)", f"{ref_tokens:,}", "o200k_base · not actual API billing"),
            ("Total estimated tokens", f"{ref_tokens + out_tokens:,}", f"{out_tokens:,} expected output"),
            ("Cheapest suitable model", str(cheapest["Model_Name"]), format_usd(float(cheapest["Total_Cost_USD"]))),
            ("Potential savings", format_usd(max(0.0, savings)), f"vs {priciest['Model_Name']}"),
        ])

        if any_scanned or task_spec.prefers_multimodal:
            st.warning(
                "**Text-only vs Multimodal notice:** Uploaded PDF(s) contain scanned pages or a multimodal task "
                "is selected. Estimates reflect **extracted text tokens only**."
            )

        st.write("")
        tab_costs, tab_complex, tab_tokens = st.tabs([
            "Cost comparison & chart",
            "File complexity & previews",
            "Token estimation methodology",
        ])

        with tab_costs:
            c_tbl, c_cht = st.columns([6, 6], gap="medium")
            with c_tbl:
                st.dataframe(
                    cost_df[[
                        "Provider",
                        "Model_Name",
                        "Input_Price_Per_1M_Tokens",
                        "Output_Price_Per_1M_Tokens",
                        "Input_Cost_USD",
                        "Output_Cost_USD",
                        "Total_Cost_USD",
                        "Fits_Context",
                    ]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Model_Name": "Model",
                        "Input_Price_Per_1M_Tokens": st.column_config.NumberColumn("In $/1M", format="$%.2f"),
                        "Output_Price_Per_1M_Tokens": st.column_config.NumberColumn("Out $/1M", format="$%.2f"),
                        "Input_Cost_USD": st.column_config.NumberColumn("Est. in $", format="$%.6f"),
                        "Output_Cost_USD": st.column_config.NumberColumn("Est. out $", format="$%.6f"),
                        "Total_Cost_USD": st.column_config.NumberColumn("Total est. $", format="$%.6f"),
                        "Fits_Context": "Fits",
                    },
                )
            with c_cht:
                fig = px.bar(
                    cost_df.sort_values("Total_Cost_USD"),
                    x="Total_Cost_USD",
                    y="Model_Name",
                    color="Provider",
                    orientation="h",
                    color_discrete_map=PROVIDER_COLORS,
                    title="Total estimated cost per request (USD)",
                    labels={"Total_Cost_USD": "Estimated cost (USD)", "Model_Name": ""},
                )
                fig.update_yaxes(categoryorder="total ascending")
                st.plotly_chart(style_plot(fig, 430), width="stretch")

        with tab_complex:
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
            for res in results:
                with st.expander(f"Preview — {res.filename} ({res.status})", expanded=len(results) == 1):
                    if res.preview:
                        st.code(res.preview, language=None)
                    else:
                        st.caption("No extractable text preview.")

        with tab_tokens:
            est_table = [
                {
                    "Provider": p,
                    "Estimated input tokens": est.tokens,
                    "Total tokens": est.tokens + out_tokens,
                    "Methodology": est.method_label,
                    "Explanation": est.note,
                }
                for p, est in provider_ests.items()
            ]
            st.dataframe(est_table, hide_index=True, width="stretch")
            st.caption(
                "Note: Byte file size does not directly determine token count — tokenization depends on "
                "character density, code syntax, and provider tokenizer."
            )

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

        st.write("")
        n1, n2, n3 = st.columns(3)
        with n1:
            safe_page_link("pages/3_Smart_Recommendation.py", label="Next: Smart Recommendation →", icon="⭐")
        with n2:
            safe_page_link("pages/4_Model_Comparison.py", label="Compare Performance →", icon="⚖️")
        with n3:
            safe_page_link("pages/5_Budget_Optimizer.py", label="Optimize Monthly Budget →", icon="🎯")
    else:
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
        st.warning("No extractable text found in the uploaded files. Use Manual token entry on the right panel.")
elif existing_ctx and existing_ctx.get("mode") == "manual":
    st.info(
        f"**Active manual workload:** {existing_ctx['input_tokens']:,} input / "
        f"{existing_ctx['output_tokens']:,} output tokens · Task: **{existing_ctx['task']}**."
    )
    n1, n2, n3 = st.columns(3)
    with n1:
        safe_page_link("pages/3_Smart_Recommendation.py", label="Next: Smart Recommendation →", icon="⭐")
    with n2:
        safe_page_link("pages/4_Model_Comparison.py", label="Compare Performance →", icon="⚖️")
    with n3:
        safe_page_link("pages/5_Budget_Optimizer.py", label="Optimize Monthly Budget →", icon="🎯")
