"""File loading: PDF/text into (text, page) pairs, plus PDF image extraction."""
from __future__ import annotations
import logging
import re
from pathlib import Path

logger = logging.getLogger("rag")


def clean_pdf_text(text: str) -> str:
    """Normalize PDF text before chunking: collapse newlines, drop standalone page
    numbers, squeeze whitespace."""
    text = re.sub(r"\n+", "\n", text)                       # collapse blank lines
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)            # join mid-paragraph line breaks
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)  # drop standalone page numbers
    text = re.sub(r"\s+", " ", text)                        # squeeze whitespace
    return text.strip()


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Return [(cleaned_text, page_number)] for each page with extractable text."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[str, int]] = []
    for i, page in enumerate(reader.pages):
        text = clean_pdf_text(page.extract_text() or "")
        if text:
            pages.append((text, i + 1))
    return pages


def extract_images(pdf_path: str | Path, out_dir: str | Path,
                   min_bytes: int = 3000) -> list[tuple[str, int]]:
    """Extract embedded raster images from a PDF via PyMuPDF.
    Saves each to out_dir, returns [(image_path, page_number)].
    Tiny images (logos/icons) below min_bytes are skipped. Needs `pymupdf`."""
    import fitz  # PyMuPDF — note: AGPL-licensed

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, int]] = []
    doc = fitz.open(str(pdf_path))
    try:
        seen: set[int] = set()
        for pno in range(doc.page_count):
            for img in doc.get_page_images(pno, full=True):
                xref = img[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.colorspace and pix.colorspace.n >= 4:  # CMYK -> RGB
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    data = pix.tobytes("png")
                    if len(data) < min_bytes:
                        continue
                    fpath = out / f"p{pno+1}_x{xref}.png"
                    fpath.write_bytes(data)
                    results.append((str(fpath), pno + 1))
                except Exception:
                    logger.debug("image extract failed (xref=%s, page=%s)", xref, pno + 1,
                                 exc_info=True)
                    continue
    finally:
        doc.close()
    return results


def _table_to_markdown(rows: list[list]) -> str:
    """Render a list-of-rows table to GitHub-flavored markdown. Generic — used for
    PDF, DOCX, CSV and XLSX tables so retrieval sees one consistent format."""
    clean = [["" if c is None else str(c).replace("\n", " ").strip() for c in row]
             for row in rows if row is not None]
    clean = [r for r in clean if any(c for c in r)]      # drop fully-empty rows
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]  # pad ragged rows
    header, *body = clean
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def load_docx(path: str | Path) -> list[tuple[str, int]]:
    """Return [(text, page)] for a .docx. DOCX has no pages, so page=1.
    Paragraph text plus any embedded tables (rendered to markdown). Needs `python-docx`."""
    from docx import Document

    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for tbl in doc.tables:
        md = _table_to_markdown([[cell.text for cell in row.cells] for row in tbl.rows])
        if md:
            parts.append(md)
    text = "\n".join(parts)
    return [(text, 1)] if text.strip() else []


def load_csv(path: str | Path) -> list[tuple[str, int]]:
    """Return [(markdown_table, page)] for a .csv (single page=1)."""
    import csv

    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.reader(f))
    md = _table_to_markdown(rows)
    return [(md, 1)] if md else []


def load_xlsx(path: str | Path) -> list[tuple[str, int]]:
    """Return [(markdown_table, page)] for a .xlsx, one entry per sheet (page = sheet index).
    Needs `openpyxl`."""
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    out: list[tuple[str, int]] = []
    for i, ws in enumerate(wb.worksheets, 1):
        md = _table_to_markdown([list(row) for row in ws.iter_rows(values_only=True)])
        if md:
            out.append((f"Sheet: {ws.title}\n{md}", i))
    wb.close()
    return out


def extract_tables(pdf_path: str | Path, min_rows: int = 2) -> list[tuple[str, int]]:
    """Extract real text tables from a PDF via pdfplumber.
    Returns [(markdown_table, page_number)]. Tables with fewer than min_rows are
    skipped as noise. Needs `pdfplumber`."""
    import pdfplumber

    results: list[tuple[str, int]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            for tbl in page.extract_tables() or []:
                if len(tbl) < min_rows:
                    continue
                md = _table_to_markdown(tbl)
                if md:
                    results.append((md, pno))
    return results


def load_file(path: str | Path) -> list[tuple[str, int]]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return load_pdf(p)
    if ext in (".txt", ".md"):
        return [(p.read_text(encoding="utf-8", errors="ignore"), 1)]
    if ext == ".docx":
        return load_docx(p)
    if ext == ".csv":
        return load_csv(p)
    if ext == ".xlsx":
        return load_xlsx(p)
    from .. import config
    raise ValueError(f"Unsupported file type: {ext} (supported: {', '.join(config.INGEST_EXTS)})")
