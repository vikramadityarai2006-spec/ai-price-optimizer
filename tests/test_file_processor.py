import io

from docx import Document
import pymupdf

from utils.file_processor import process_file


def _make_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    buf = doc.tobytes()
    doc.close()
    return buf


def _make_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_pdf_upload():
    pdf_bytes = _make_pdf(["Hello PDF page 1", "Second page text"])
    res = process_file("sample.pdf", pdf_bytes)
    assert res.status == "Processed"
    assert res.pages == 2
    assert res.scanned_pages == []
    assert "Hello PDF page 1" in res.text
    assert "Second page text" in res.text


def test_large_pdf_upload():
    pages = [f"Page {i} repeated content for large PDF check." * 10 for i in range(1, 61)]
    pdf_bytes = _make_pdf(pages)
    res = process_file("large.pdf", pdf_bytes)
    assert res.status == "Processed"
    assert res.pages == 60
    assert "Page 60" in res.text
    assert res.preview.endswith("...")


def test_scanned_pdf_detection_without_ocr():
    # Two blank pages (no selectable text), OCR disabled -> flagged cleanly
    pdf_bytes = _make_pdf(["", ""])
    res = process_file("scanned.pdf", pdf_bytes, use_ocr=False)
    assert res.is_scanned_pdf
    assert res.scanned_pages == [1, 2]
    assert res.status == "Scanned PDF (no extractable text)"
    assert any("without extractable text" in w for w in res.warnings)


def test_mixed_pdf_with_ocr_requested_when_unavailable(monkeypatch):
    monkeypatch.setattr("utils.file_processor.is_ocr_available", lambda: False)
    pdf_bytes = _make_pdf(["Selectable page", ""])
    res = process_file("mixed.pdf", pdf_bytes, use_ocr=True)
    assert res.status == "Processed (scanned pages detected)"
    assert "Selectable page" in res.text
    assert res.scanned_pages == [2]
    assert any("Tesseract OCR is not installed" in w for w in res.warnings)


def test_docx_upload():
    docx_bytes = _make_docx(["Title paragraph"], table_rows=[["ColA", "ColB"], ["1", "2"]])
    res = process_file("report.docx", docx_bytes)
    assert res.status == "Processed"
    assert res.file_type == "DOCX"
    assert "Title paragraph" in res.text
    assert "ColA | ColB" in res.text


def test_txt_csv_and_code_uploads():
    txt_res = process_file("notes.txt", b"Plain text notes")
    assert txt_res.status == "Processed" and txt_res.file_type == "Text (TXT)"

    csv_res = process_file("data.csv", b"a,b\n1,2\n3,4\n")
    assert csv_res.status == "Processed" and csv_res.file_type == "CSV"
    assert any("2 rows" in w for w in csv_res.warnings)

    py_res = process_file("app.py", b"def hello():\n    return 42\n")
    assert py_res.status == "Processed" and py_res.file_type == "Python"

    java_res = process_file("Main.java", b"class Main { public static void main(String[] a) {} }")
    assert java_res.status == "Processed" and java_res.file_type == "Java"

    js_res = process_file("index.js", b"console.log('hi');")
    assert js_res.status == "Processed" and js_res.file_type == "JavaScript"


def test_unsupported_empty_and_binary_files():
    unsup = process_file("archive.zip", b"PK\x03\x04")
    assert unsup.status == "Unsupported"

    empty = process_file("empty.txt", b"")
    assert empty.status == "Empty"

    ws = process_file("blank.py", b"   \n\t ")
    assert ws.status == "Empty"

    binary_txt = process_file("fake.txt", b"abc\x00\x01\x02")
    assert binary_txt.status == "Error"
