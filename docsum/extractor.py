"""Extractor: проверка файла, извлечение текста из PDF/DOCX/TXT и разбиение на фрагменты.

Версия СРМ 2 добавляет проверки до вызова модели (мера против перерасхода бюджета и
вредоносных файлов): размер файла, сигнатура формата, распакованный размер DOCX,
число страниц, объём текста. Каждый отказ имеет код причины (ExtractionError.code).

OCR не реализован: PDF без текстового слоя отклоняется, а страницы без текста в
смешанном PDF перечисляются в предупреждениях.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LIMITS = {"max_file_mb": 10, "max_pages": 100, "max_chars": 300000,
                  "max_docx_uncompressed_mb": 50, "allowed_extensions": [".pdf", ".docx", ".txt"]}
MAX_CHARS = 1500          # размер фрагмента
CHARS_PER_PAGE = 3000     # условная страница для DOCX/TXT (в них нет настоящих страниц)


class ExtractionError(Exception):
    def __init__(self, message: str, code: str = "invalid_input"):
        super().__init__(message)
        self.code = code


@dataclass
class Chunk:
    id: int
    page: int
    text: str


@dataclass
class Document:
    chunks: list
    n_pages: int
    n_chars: int
    warnings: list = field(default_factory=list)
    pages_without_text: list = field(default_factory=list)


def check_file(path: Path, limits: dict) -> None:
    """Проверки до чтения содержимого: расширение, размер, сигнатура, zip-бомба в DOCX."""
    ext = path.suffix.lower()
    if ext not in limits.get("allowed_extensions", DEFAULT_LIMITS["allowed_extensions"]):
        raise ExtractionError(f"Неподдерживаемый формат: {ext or 'без расширения'}", "unsupported_format")
    if not path.exists():
        raise ExtractionError("Файл не найден", "not_found")
    size = path.stat().st_size
    if size > limits["max_file_mb"] * 1024 * 1024:
        raise ExtractionError(f"Файл больше {limits['max_file_mb']} МБ", "too_large")
    if size == 0:
        raise ExtractionError("Пустой файл", "empty")
    head = path.open("rb").read(8)
    if ext == ".pdf" and not head.startswith(b"%PDF"):
        raise ExtractionError("Повреждённый PDF: нет сигнатуры %PDF", "corrupt")
    if ext == ".docx":
        if not head.startswith(b"PK"):
            raise ExtractionError("Повреждённый DOCX: файл не является zip-архивом", "corrupt")
        try:
            with zipfile.ZipFile(path) as z:
                total = sum(i.file_size for i in z.infolist())
                names = set(z.namelist())
        except zipfile.BadZipFile as e:
            raise ExtractionError(f"Повреждённый DOCX: {e}", "corrupt")
        if "word/document.xml" not in names:
            raise ExtractionError("Повреждённый DOCX: нет word/document.xml", "corrupt")
        if total > limits["max_docx_uncompressed_mb"] * 1024 * 1024:
            raise ExtractionError("DOCX в распакованном виде слишком велик (возможна zip-бомба)", "too_large")


def _read_txt(path):
    for enc in ("utf-8", "cp1251"):
        try:
            return [Path(path).read_text(encoding=enc)]
        except UnicodeDecodeError:
            continue
    raise ExtractionError("Не удалось определить кодировку TXT", "encoding")


def _read_docx(path):
    try:
        import docx
        d = docx.Document(str(path))
    except Exception as e:
        raise ExtractionError(f"Повреждённый DOCX: {e}", "corrupt")
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return ["\n".join(parts)]


def pdf_page_count(path) -> int | None:
    if shutil.which("pdfinfo"):
        try:
            r = subprocess.run(["pdfinfo", str(path)], capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            raise ExtractionError("PDF не удалось прочитать за отведённое время", "corrupt")
        m = re.search(rb"Pages:\s+(\d+)", r.stdout)
        if m:
            return int(m.group(1))
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def _read_pdf(path, max_pages):
    """Основной способ – pdftotext (poppler): корректно читает кириллицу и пробелы.
    Запасной – pypdf (на некоторых PDF теряет пробелы и символы)."""
    n = pdf_page_count(path)
    if n is not None and n > max_pages:
        raise ExtractionError(f"В PDF {n} страниц, допускается не больше {max_pages}", "too_many_pages")
    pages = None
    if shutil.which("pdftotext"):
        try:
            r = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"],
                               capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise ExtractionError("PDF не удалось прочитать за отведённое время", "corrupt")
        if r.returncode == 0:
            pages = r.stdout.decode("utf-8", "replace").split("\f")
            if pages and not pages[-1].strip():
                pages = pages[:-1]
        elif b"Syntax Error" in r.stderr or b"Couldn't" in r.stderr or b"Error" in r.stderr:
            raise ExtractionError("Повреждённый PDF", "corrupt")
    if pages is None:
        try:
            from pypdf import PdfReader
            pages = [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
        except Exception as e:
            raise ExtractionError(f"Повреждённый PDF: {e}", "corrupt")
    if not any(p.strip() for p in pages):
        raise ExtractionError("В PDF нет текстового слоя (скан); нужен OCR", "scan_no_text")
    return [_unlayout(p) for p in pages]


def _unlayout(page: str) -> str:
    """Схлопываем длинные пробелы внутри строк (выравнивание таблиц и колонтитулов в PDF)."""
    return "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in page.split("\n"))


def split_paragraphs(text, max_chars=MAX_CHARS):
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        while len(p) > max_chars:                       # очень длинный абзац режем по предложениям
            cut = p.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 3 else max_chars
            if cur:
                out.append(cur); cur = ""
            out.append(p[:cut].strip()); p = p[cut:].strip()
        if cur and len(cur) + len(p) > max_chars:
            out.append(cur); cur = p
        else:
            cur = (cur + "\n" + p).strip()
    if cur:
        out.append(cur)
    return out


def load(path, limits: dict | None = None, chunking: dict | None = None) -> Document:
    """Проверяет и читает файл. Бросает ExtractionError с кодом причины на плохом входе."""
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    max_chars = (chunking or {}).get("max_chars", MAX_CHARS)
    per_page = (chunking or {}).get("chars_per_page", CHARS_PER_PAGE)
    path = Path(path)
    check_file(path, limits)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = _read_pdf(path, limits["max_pages"])
    elif ext == ".docx":
        pages = _read_docx(path)
    else:
        pages = _read_txt(path)
    n_chars = sum(len(p) for p in pages)
    if n_chars > limits["max_chars"]:
        raise ExtractionError(f"Текст длиннее {limits['max_chars']} символов", "too_much_text")
    chunks, warnings, empty_pages = [], [], []
    if ext == ".pdf":
        for n, ptxt in enumerate(pages, 1):
            if not ptxt.strip():
                empty_pages.append(n)
            for t in split_paragraphs(ptxt, max_chars):
                chunks.append(Chunk(len(chunks) + 1, n, t))
        n_pages = len(pages)
        if empty_pages:
            warnings.append(f"страницы {', '.join(map(str, empty_pages))} без текстового слоя "
                            "(вероятно, скан): их содержимое не анализировалось")
    else:  # условные страницы по объёму текста
        total = 0
        for t in split_paragraphs(pages[0], max_chars):
            chunks.append(Chunk(len(chunks) + 1, total // per_page + 1, t))
            total += len(t)
        n_pages = chunks[-1].page if chunks else 0
        if n_pages > limits["max_pages"]:
            raise ExtractionError(f"Документ длиннее {limits['max_pages']} условных страниц", "too_many_pages")
    if not chunks:
        raise ExtractionError("Документ не содержит текста", "empty")
    return Document(chunks, n_pages, n_chars, warnings, empty_pages)


def extract(path, limits: dict | None = None, chunking: dict | None = None) -> list:
    """Совместимость с СРМ 1: возвращает только список Chunk."""
    return load(path, limits, chunking).chunks


def pages_text(chunks) -> dict:
    """Номер страницы -> текст страницы (склейка фрагментов)."""
    out: dict = {}
    for c in chunks:
        out[c.page] = (out.get(c.page, "") + "\n" + c.text).strip()
    return out
