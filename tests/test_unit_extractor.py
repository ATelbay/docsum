"""Unit: Extractor — проверки файла до чтения, лимиты, сканы, разбиение на фрагменты."""
import subprocess
import zipfile

import pytest

from docsum import extractor
from conftest import DOCS

pytestmark = pytest.mark.unit


def code_of(path, **limits):
    with pytest.raises(extractor.ExtractionError) as e:
        extractor.load(path, limits or None)
    return e.value.code


def test_too_large_file(tmp_path):
    p = tmp_path / "big.txt"
    p.write_text("а" * 2_000_000, encoding="utf-8")
    assert code_of(p, max_file_mb=1) == "too_large"


def test_pdf_signature_checked(tmp_path):
    p = tmp_path / "fake.pdf"
    p.write_bytes(b"<html>not a pdf</html>")
    assert code_of(p) == "corrupt"


def test_docx_zip_bomb_rejected_before_parsing(tmp_path):
    p = tmp_path / "bomb.docx"
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", b"0" * (3 * 1024 * 1024))     # 3 МБ нулей сжимаются в килобайты
    assert p.stat().st_size < 100_000
    assert code_of(p, max_docx_uncompressed_mb=1) == "too_large"


def test_docx_without_document_xml(tmp_path):
    p = tmp_path / "x.docx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("hello.txt", "hi")
    assert code_of(p) == "corrupt"


def test_txt_cp1251(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("Договор поставки, стоимость 100 тенге.".encode("cp1251"))
    assert "Договор" in extractor.load(p).chunks[0].text


def test_scan_without_text_layer_rejected():
    assert code_of(DOCS / "D12_skan_bez_teksta.pdf") == "scan_no_text"


def test_mixed_pdf_reports_pages_without_text(tmp_path):
    from reportlab.pdfgen import canvas
    from evaluation.make_corpus import _font
    p = tmp_path / "mixed.pdf"
    c = canvas.Canvas(str(p))
    c.setFont(_font(), 12)
    c.drawString(72, 720, "Договор поставки. Стоимость 100 000 тенге.")
    c.showPage()
    c.showPage()                                  # пустая страница: как скан без текстового слоя
    c.save()
    doc = extractor.load(p)
    assert doc.n_pages == 2 and doc.pages_without_text == [2]
    assert "без текстового слоя" in doc.warnings[0]


def test_too_many_pages():
    assert code_of(DOCS / "D03_dogovor_arendy.pdf", max_pages=2) == "too_many_pages"


def test_too_much_text(tmp_path):
    p = tmp_path / "long.txt"
    p.write_text("слово " * 5000, encoding="utf-8")
    assert code_of(p, max_chars=1000) == "too_much_text"


def test_long_paragraph_is_split():
    parts = extractor.split_paragraphs("Предложение номер один. " * 200, max_chars=500)
    assert len(parts) > 5 and all(len(x) <= 500 for x in parts)


def test_pdf_pages_preserved():
    chunks = extractor.extract(DOCS / "D03_dogovor_arendy.pdf")
    pages = extractor.pages_text(chunks)
    assert sorted(pages) == [1, 2, 3, 4, 5]
    assert "2 500 000" in pages[2]


def test_pdf_tool_timeout_is_rejected_input(monkeypatch):
    """Зависший pdfinfo/pdftotext — отказ во входных данных, а не внутренняя ошибка."""
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 30)
    monkeypatch.setattr(extractor.subprocess, "run", hang)
    monkeypatch.setattr(extractor.shutil, "which", lambda b: "/usr/bin/" + b)
    with pytest.raises(extractor.ExtractionError) as e:
        extractor.load(DOCS / "D01_dogovor_uslug.pdf")
    assert e.value.code == "corrupt"
