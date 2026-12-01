"""Turn uploaded / fetched files into source documents for the guardrail.

A source document is ``{"id", "text", "tables": [[[cell, ...], ...], ...], "meta"}``.
``meta["pages"]`` (PDF) holds the character range of each page in ``text`` so that
evidence offsets can be reported as page numbers.

Inputs are untrusted: sizes and page counts are capped, nothing in a file is executed,
and HTML scripts/styles are dropped. Instructions written inside a filing are treated
as plain text (the guardrail only ever compares claims against it).
"""
from __future__ import annotations

import hashlib
import io
import re

MAX_TEXT_CHARS = 5_000_000
MAX_PDF_PAGES = 500
MAX_TABLES = 400
MAX_TABLE_ROWS = 300

SUPPORTED = {
    "text/plain": "text", "text/markdown": "text", "application/pdf": "pdf",
    "text/html": "html", "application/xhtml+xml": "html",
}


class ParseError(ValueError):
    pass


def sniff(data: bytes, filename: str = "", declared: str = "") -> str:
    """Decide the type from magic bytes first; the declared type and name are hints only."""
    head = data[:1024].lstrip().lower()
    if data.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith((b"<!doctype html", b"<html", b"<?xml")) or b"<html" in head or b"<body" in head:
        return "html"
    if b"\x00" in data[:4096]:
        raise ParseError("binary file type is not supported (use .txt, .pdf or .html)")
    return "text"


def doc_id(text: str, prefix: str = "doc") -> str:
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8', 'ignore')).hexdigest()[:20]}"


def _clean(s: str) -> str:
    return re.sub(r"[ \t ]+", " ", s).strip()


def parse_text(data: bytes) -> dict:
    text = data.decode("utf-8", errors="replace")
    if len(text) > MAX_TEXT_CHARS:
        raise ParseError(f"text longer than {MAX_TEXT_CHARS:,} characters")
    return {"text": text, "tables": [], "meta": {"format": "text"}}


def parse_pdf(data: bytes) -> dict:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ParseError("encrypted PDFs are not supported")
        n = len(reader.pages)
    except ParseError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ParseError(f"could not read PDF: {type(e).__name__}") from e
    if n > MAX_PDF_PAGES:
        raise ParseError(f"PDF has {n} pages; limit is {MAX_PDF_PAGES}")
    parts, pages, pos = [], [], 0
    for i, page in enumerate(reader.pages):
        try:
            t = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            t = ""
        t = t.strip() + "\n\n"
        pages.append({"page": i + 1, "start": pos, "end": pos + len(t)})
        parts.append(t)
        pos += len(t)
        if pos > MAX_TEXT_CHARS:
            raise ParseError(f"PDF text longer than {MAX_TEXT_CHARS:,} characters")
    return {"text": "".join(parts), "tables": [], "meta": {"format": "pdf", "pages": pages}}


def parse_html(data: bytes | str) -> dict:
    from bs4 import BeautifulSoup

    html = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "template", "head"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        t.decompose()  # hidden XBRL header blocks in inline-XBRL filings
    tables = []
    for tbl in soup.find_all("table"):
        rows = []
        for tr in tbl.find_all("tr")[:MAX_TABLE_ROWS]:
            cells = [_clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
            cells = _merge_cells(cells)
            if any(cells):
                rows.append(cells)
        numeric = sum(bool(re.search(r"\d", c)) for r in rows for c in r[1:])
        if len(rows) >= 2 and numeric >= 2:
            width = max(len(r) for r in rows)
            tables.append([r + [""] * (width - len(r)) for r in rows])
            tbl.replace_with(soup.new_string("\n"))
        if len(tables) >= MAX_TABLES:
            break
    blocks = []
    for el in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "span", "font", "td"]):
        if el.find(["p", "div", "li", "table"]):
            continue
        t = _clean(el.get_text(" "))
        if t and (not blocks or blocks[-1] != t):
            blocks.append(t)
    text = "\n".join(blocks)
    if len(text) > MAX_TEXT_CHARS:
        raise ParseError(f"HTML text longer than {MAX_TEXT_CHARS:,} characters")
    return {"text": text, "tables": tables, "meta": {"format": "html", "n_tables": len(tables)}}


def _merge_cells(cells: list[str]) -> list[str]:
    """Filings split "$", "1,234" and ")" into separate cells; glue them back."""
    out: list[str] = []
    for c in cells:
        if not c:
            continue
        if out and (c in (")", "%") or out[-1] in ("$", "(", "($")):
            out[-1] += c
        else:
            out.append(c)
    return out


def parse_bytes(data: bytes, filename: str = "", declared: str = "") -> dict:
    kind = sniff(data, filename, declared)
    doc = {"text": parse_text, "pdf": parse_pdf, "html": parse_html}[kind](data)
    doc["meta"]["filename"] = filename[:200]
    doc["meta"]["sha256"] = hashlib.sha256(data).hexdigest()
    doc["id"] = doc_id(doc["text"] + str(doc["tables"]))
    return doc


def page_of(doc: dict, offset: int | None) -> int | None:
    if offset is None:
        return None
    for p in doc.get("meta", {}).get("pages", []):
        if p["start"] <= offset < p["end"]:
            return p["page"]
    return None
