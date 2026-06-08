from pathlib import Path

from reportlab.pdfgen import canvas

from backend.services.pdf import extract_pdf_pages


def test_extract_pdf_pages_reads_text(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, "Hello from page one")
    pdf.showPage()
    pdf.drawString(72, 720, "Second page content")
    pdf.save()

    pages = extract_pdf_pages(path)

    assert pages == [(1, "Hello from page one"), (2, "Second page content")]
