import io

from docx import Document
import openpyxl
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


def _make_xlsx() -> bytes:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Revenue"
    ws1.append(["Month", "Amount"])
    ws1.append(["Jan", 100])
    ws1.append(["Feb", 200])
    ws2 = wb.create_sheet("Notes")
    ws2.append(["Summary"])
    ws2.append(["Q1 target"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_pdf_upload():
    pdf_bytes = _make_pdf(["Hello PDF page 1", "Second page text"])
    res = process_file("sample.pdf", pdf_bytes)
    assert res.status == "Processed"
    assert res.pages == 2
    assert res.word_count >= 6
    assert res.char_count > 10
    assert res.scanned_pages == []
    assert "Hello PDF page 1" in res.text


def test_large_pdf_upload():
    pages = [f"Page {i} repeated content for large PDF check." * 10 for i in range(1, 61)]
    pdf_bytes = _make_pdf(pages)
    res = process_file("large.pdf", pdf_bytes)
    assert res.status == "Processed"
    assert res.pages == 60
    assert "Page 60" in res.text
    assert res.preview.endswith("...")


def test_scanned_pdf_detection_without_ocr():
    pdf_bytes = _make_pdf(["", ""])
    res = process_file("scanned.pdf", pdf_bytes, use_ocr=False)
    assert res.is_scanned_pdf
    assert res.scanned_pages == [1, 2]
    assert res.status == "Scanned PDF (no extractable text)"
    assert any("without selectable text" in w for w in res.warnings)


def test_mixed_pdf_with_ocr_requested_when_unavailable(monkeypatch):
    monkeypatch.setattr("utils.file_processor.is_ocr_available", lambda: False)
    pdf_bytes = _make_pdf(["Selectable page", ""])
    res = process_file("mixed.pdf", pdf_bytes, use_ocr=True)
    assert res.status == "Processed (scanned pages detected)"
    assert "Selectable page" in res.text
    assert res.scanned_pages == [2]
    assert any("Tesseract OCR is not installed" in w for w in res.warnings)


def test_docx_and_xlsx_uploads():
    docx_bytes = _make_docx(["Title paragraph"], table_rows=[["ColA", "ColB"], ["1", "2"]])
    res_docx = process_file("report.docx", docx_bytes)
    assert res_docx.status == "Processed" and res_docx.file_type == "DOCX"
    assert "Title paragraph" in res_docx.text and "ColA | ColB" in res_docx.text

    xlsx_bytes = _make_xlsx()
    res_xlsx = process_file("financials.xlsx", xlsx_bytes)
    assert res_xlsx.status == "Processed" and res_xlsx.file_type == "Excel (XLSX)"
    assert res_xlsx.sheets == 2
    assert res_xlsx.rows == 5
    assert res_xlsx.columns == 2
    assert "Revenue" in res_xlsx.text


def test_txt_csv_json_and_code_uploads():
    txt_res = process_file("notes.txt", b"Plain text notes")
    assert txt_res.status == "Processed" and txt_res.file_type == "Text (TXT)"

    csv_res = process_file("data.csv", b"a,b\n1,2\n3,4\n")
    assert csv_res.status == "Processed" and csv_res.rows == 2 and csv_res.columns == 2

    json_res = process_file("cfg.json", b'{"a": 1, "b": [1, 2]}')
    assert json_res.status == "Processed" and json_res.file_type == "JSON"

    py_res = process_file("app.py", b"def hello():\n    return 42\n")
    assert py_res.status == "Processed" and py_res.file_type == "Python"
    assert py_res.lines_of_code == 2 and py_res.is_code_file

    java_res = process_file("Main.java", b"class Main { public static void main(String[] a) {} }")
    assert java_res.status == "Processed" and java_res.file_type == "Java"


def test_unsupported_empty_oversize_and_binary_files():
    assert process_file("archive.zip", b"PK\x03\x04").status == "Unsupported"
    assert process_file("empty.txt", b"").status == "Empty"
    assert process_file("blank.py", b"   \n\t ").status == "Empty"
    assert process_file("fake.txt", b"abc\x00\x01\x02").status == "Error"
    assert process_file("huge.txt", b"a" * (2 * 1024 * 1024), max_file_mb=1).status == "Error"
