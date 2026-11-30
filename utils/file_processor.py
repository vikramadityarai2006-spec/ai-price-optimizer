"""In-memory local file extraction & complexity analysis.

Supports PDF, DOCX, XLSX, CSV, TXT, JSON, Python, Java, JavaScript, and common
text/code formats. Uploaded bytes are validated against size limits, never
executed, and never persisted to disk or sent to external APIs.
"""
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import shutil

import pandas as pd

DEFAULT_MAX_FILE_MB = 25

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "Python",
    ".java": "Java",
    ".js": "JavaScript",
    ".jsx": "JavaScript (JSX)",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (TSX)",
    ".c": "C",
    ".cpp": "C++",
    ".h": "C/C++ Header",
    ".cs": "C#",
    ".go": "Go",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".sql": "SQL",
    ".sh": "Shell Script",
    ".bat": "Batch Script",
    ".ps1": "PowerShell",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".xml": "XML",
    ".html": "HTML",
    ".htm": "HTML",
    ".css": "CSS",
    ".ini": "INI",
    ".toml": "TOML",
}

TEXT_EXTENSIONS: dict[str, str] = {
    ".txt": "Text (TXT)",
    ".csv": "CSV",
    ".json": "JSON",
    ".md": "Markdown",
    ".log": "Log",
    **CODE_EXTENSIONS,
}

SUPPORTED_EXTENSIONS = sorted([".pdf", ".docx", ".xlsx", *TEXT_EXTENSIONS.keys()])
PREVIEW_LIMIT = 600


@dataclass
class FileResult:
    filename: str
    extension: str
    file_type: str
    size_bytes: int
    pages: int | None = None
    scanned_pages: list[int] = field(default_factory=list)
    ocr_pages_used: list[int] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0
    rows: int | None = None
    columns: int | None = None
    sheets: int | None = None
    lines_of_code: int | None = None
    text: str = ""
    preview: str = ""
    status: str = "Processed"
    warnings: list[str] = field(default_factory=list)
    is_scanned_pdf: bool = False
    is_code_file: bool = False


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def is_ocr_available() -> bool:
    """Return True if pytesseract and a Tesseract binary are both available."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    if shutil.which("tesseract"):
        return True
    return Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists()


def _configure_tesseract(pytesseract_mod) -> None:
    if not shutil.which("tesseract"):
        win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if win_default.exists():
            pytesseract_mod.pytesseract.tesseract_cmd = str(win_default)


def _make_preview(text: str, limit: int = PREVIEW_LIMIT) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    return stripped if len(stripped) <= limit else stripped[:limit].rstrip() + " ..."


def _count_text_metrics(text: str) -> tuple[int, int]:
    """Return (word_count, char_count)."""
    return len(text.split()), len(text)


def _decode_text_bytes(data: bytes) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if b"\x00" in data[:4096]:
        raise ValueError("File appears to contain binary data rather than plain text.")
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc), warnings
        except UnicodeDecodeError:
            continue
    warnings.append("Decoded with Latin-1 fallback because the file was not valid UTF-8.")
    return data.decode("latin-1", errors="replace"), warnings


def _process_pdf(filename: str, data: bytes, use_ocr: bool, max_ocr_pages: int) -> FileResult:
    try:
        import pymupdf
    except ImportError as exc:
        return FileResult(
            filename=filename,
            extension=".pdf",
            file_type="PDF",
            size_bytes=len(data),
            status="Error",
            warnings=[f"PyMuPDF is not installed: {exc}"],
        )

    warnings: list[str] = []
    page_texts: list[str] = []
    scanned_pages: list[int] = []
    ocr_pages_used: list[int] = []

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            total_pages = len(doc)
            if total_pages == 0:
                return FileResult(
                    filename=filename,
                    extension=".pdf",
                    file_type="PDF",
                    size_bytes=len(data),
                    pages=0,
                    status="Empty",
                    warnings=["PDF contains 0 pages."],
                )

            ocr_ready = is_ocr_available() if use_ocr else False
            if use_ocr and not ocr_ready:
                warnings.append(
                    "Optional OCR was requested, but Tesseract OCR is not installed on this host. "
                    "Extracted selectable PDF text only."
                )

            pytesseract_mod = None
            pil_image_mod = None
            if ocr_ready:
                import pytesseract as pytesseract_mod  # type: ignore[no-redef]
                from PIL import Image as pil_image_mod  # type: ignore[no-redef]

                _configure_tesseract(pytesseract_mod)

            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    page_texts.append(txt)
                    continue

                scanned_pages.append(idx)
                if ocr_ready and pytesseract_mod is not None and pil_image_mod is not None:
                    if len(ocr_pages_used) < max_ocr_pages:
                        try:
                            pix = page.get_pixmap(dpi=150)
                            img = pil_image_mod.open(io.BytesIO(pix.tobytes("png")))
                            ocr_txt = (pytesseract_mod.image_to_string(img) or "").strip()
                            if ocr_txt:
                                page_texts.append(ocr_txt)
                            ocr_pages_used.append(idx)
                        except Exception as ocr_exc:
                            warnings.append(f"OCR failed on page {idx}: {ocr_exc}")
                    elif len(ocr_pages_used) == max_ocr_pages:
                        warnings.append(f"OCR capped at first {max_ocr_pages} scanned pages.")
    except Exception as exc:
        return FileResult(
            filename=filename,
            extension=".pdf",
            file_type="PDF",
            size_bytes=len(data),
            status="Error",
            warnings=[f"Could not read PDF: {exc}"],
        )

    combined = "\n\n".join(page_texts).strip()
    is_scanned = len(scanned_pages) > 0
    if is_scanned and not ocr_pages_used:
        warnings.append(
            f"Detected {len(scanned_pages)} page(s) without selectable text "
            f"(pages {', '.join(map(str, scanned_pages[:8]))}"
            f"{'...' if len(scanned_pages) > 8 else ''}). Multimodal/vision processing may incur image charges."
        )

    if not combined and is_scanned:
        status = "Scanned PDF (no extractable text)"
    elif not combined:
        status = "Empty"
        warnings.append("No text content was extracted from this PDF.")
    elif ocr_pages_used:
        status = "Processed with OCR"
    elif is_scanned:
        status = "Processed (scanned pages detected)"
    else:
        status = "Processed"

    words, chars = _count_text_metrics(combined)
    return FileResult(
        filename=filename,
        extension=".pdf",
        file_type="PDF",
        size_bytes=len(data),
        pages=total_pages,
        scanned_pages=scanned_pages,
        ocr_pages_used=ocr_pages_used,
        word_count=words,
        char_count=chars,
        text=combined,
        preview=_make_preview(combined),
        status=status,
        warnings=warnings,
        is_scanned_pdf=is_scanned,
    )


def _process_docx(filename: str, data: bytes) -> FileResult:
    try:
        from docx import Document
    except ImportError as exc:
        return FileResult(
            filename=filename,
            extension=".docx",
            file_type="DOCX",
            size_bytes=len(data),
            status="Error",
            warnings=[f"python-docx is not installed: {exc}"],
        )

    try:
        doc = Document(io.BytesIO(data))
        parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_vals = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if row_vals:
                    parts.append(" | ".join(row_vals))
        combined = "\n".join(parts).strip()
    except Exception as exc:
        return FileResult(
            filename=filename,
            extension=".docx",
            file_type="DOCX",
            size_bytes=len(data),
            status="Error",
            warnings=[f"Could not read DOCX: {exc}"],
        )

    if not combined:
        return FileResult(
            filename=filename,
            extension=".docx",
            file_type="DOCX",
            size_bytes=len(data),
            status="Empty",
            warnings=["DOCX file contains no extractable text."],
        )

    words, chars = _count_text_metrics(combined)
    return FileResult(
        filename=filename,
        extension=".docx",
        file_type="DOCX",
        size_bytes=len(data),
        word_count=words,
        char_count=chars,
        text=combined,
        preview=_make_preview(combined),
        status="Processed",
    )


def _process_xlsx(filename: str, data: bytes) -> FileResult:
    try:
        import openpyxl
    except ImportError as exc:
        return FileResult(
            filename=filename,
            extension=".xlsx",
            file_type="Excel (XLSX)",
            size_bytes=len(data),
            status="Error",
            warnings=[f"openpyxl is not installed: {exc}"],
        )

    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        sheet_names = wb.sheetnames
        total_rows = 0
        max_cols = 0
        chunks: list[str] = []
        for sname in sheet_names:
            ws = wb[sname]
            sheet_lines: list[str] = [f"[Sheet: {sname}]"]
            for row in ws.iter_rows(values_only=True):
                vals = ["" if v is None else str(v).strip() for v in row]
                if any(vals):
                    total_rows += 1
                    max_cols = max(max_cols, len(vals))
                    sheet_lines.append(" | ".join(vals))
            if len(sheet_lines) > 1:
                chunks.append("\n".join(sheet_lines))
        wb.close()
        combined = "\n\n".join(chunks).strip()
    except Exception as exc:
        return FileResult(
            filename=filename,
            extension=".xlsx",
            file_type="Excel (XLSX)",
            size_bytes=len(data),
            status="Error",
            warnings=[f"Could not read XLSX workbook: {exc}"],
        )

    if not combined:
        return FileResult(
            filename=filename,
            extension=".xlsx",
            file_type="Excel (XLSX)",
            size_bytes=len(data),
            sheets=len(sheet_names),
            rows=0,
            columns=0,
            status="Empty",
            warnings=["Excel workbook contains no non-empty cells."],
        )

    words, chars = _count_text_metrics(combined)
    return FileResult(
        filename=filename,
        extension=".xlsx",
        file_type="Excel (XLSX)",
        size_bytes=len(data),
        sheets=len(sheet_names),
        rows=total_rows,
        columns=max_cols,
        word_count=words,
        char_count=chars,
        text=combined,
        preview=_make_preview(combined),
        status="Processed",
        warnings=[f"Workbook parsed: {len(sheet_names)} sheet(s), {total_rows:,} non-empty row(s), up to {max_cols} columns."],
    )


def _process_text_or_code(filename: str, ext: str, data: bytes) -> FileResult:
    file_type = TEXT_EXTENSIONS[ext]
    is_code = ext in CODE_EXTENSIONS
    try:
        text, warnings = _decode_text_bytes(data)
    except ValueError as exc:
        return FileResult(
            filename=filename,
            extension=ext,
            file_type=file_type,
            size_bytes=len(data),
            status="Error",
            warnings=[str(exc)],
            is_code_file=is_code,
        )

    if not text.strip():
        return FileResult(
            filename=filename,
            extension=ext,
            file_type=file_type,
            size_bytes=len(data),
            status="Empty",
            warnings=["File is empty or whitespace-only."],
            is_code_file=is_code,
        )

    words, chars = _count_text_metrics(text)
    rows = None
    cols = None
    loc = None

    if ext == ".csv":
        try:
            df_csv = pd.read_csv(io.StringIO(text))
            rows, cols = int(len(df_csv)), int(len(df_csv.columns))
            warnings.append(f"CSV parsed: {rows:,} rows × {cols} columns.")
        except Exception:
            warnings.append("CSV delimiter could not be parsed cleanly; raw text used for estimation.")
    elif ext == ".json":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                rows = len(parsed)
                warnings.append(f"Valid JSON array with {rows:,} item(s).")
            elif isinstance(parsed, dict):
                warnings.append(f"Valid JSON object with {len(parsed)} top-level key(s).")
        except json.JSONDecodeError as exc:
            warnings.append(f"Invalid JSON syntax ({exc.msg}); raw text still analyzed.")
    if is_code or ext in (".json", ".txt", ".md"):
        loc = sum(1 for ln in text.splitlines() if ln.strip())

    return FileResult(
        filename=filename,
        extension=ext,
        file_type=file_type,
        size_bytes=len(data),
        word_count=words,
        char_count=chars,
        rows=rows,
        columns=cols,
        lines_of_code=loc if is_code else None,
        text=text,
        preview=_make_preview(text),
        status="Processed",
        warnings=warnings,
        is_code_file=is_code,
    )


def process_file(
    filename: str,
    data: bytes,
    use_ocr: bool = False,
    max_ocr_pages: int = 10,
    max_file_mb: int = DEFAULT_MAX_FILE_MB,
) -> FileResult:
    """Extract text and complexity metrics from an uploaded file in memory."""
    ext = Path(filename).suffix.lower()
    size_bytes = len(data)

    if ext not in SUPPORTED_EXTENSIONS:
        return FileResult(
            filename=filename,
            extension=ext or "(none)",
            file_type="Unsupported",
            size_bytes=size_bytes,
            status="Unsupported",
            warnings=[
                f"Unsupported file type '{ext or 'none'}'. "
                "Supported: PDF, DOCX, XLSX, CSV, TXT, JSON, Python, Java, JavaScript, and common code/text files."
            ],
        )

    if size_bytes == 0:
        ft = (
            "PDF" if ext == ".pdf"
            else ("DOCX" if ext == ".docx" else ("Excel (XLSX)" if ext == ".xlsx" else TEXT_EXTENSIONS[ext]))
        )
        return FileResult(
            filename=filename,
            extension=ext,
            file_type=ft,
            size_bytes=0,
            status="Empty",
            warnings=["Uploaded file is 0 bytes."],
        )

    if size_bytes > max_file_mb * 1024 * 1024:
        return FileResult(
            filename=filename,
            extension=ext,
            file_type="Too Large",
            size_bytes=size_bytes,
            status="Error",
            warnings=[f"File exceeds the {max_file_mb} MB upload limit ({format_file_size(size_bytes)})."],
        )

    if ext == ".pdf":
        return _process_pdf(filename, data, use_ocr=use_ocr, max_ocr_pages=max_ocr_pages)
    if ext == ".docx":
        return _process_docx(filename, data)
    if ext == ".xlsx":
        return _process_xlsx(filename, data)
    return _process_text_or_code(filename, ext, data)
