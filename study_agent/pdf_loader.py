"""Step 1a: load a PDF and extract clean text, one record per page (= one slide)."""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf as fitz

from . import config

# "12", "12 / 20", "12 of 20", and the doubled "1212" / "19 19" some slide templates produce
_PAGE_NUMBER = re.compile(r"^(\d{1,3}(\s*(/|of)\s*\d{1,3})?|(\d{1,2})\s?\4)$")
_EDGE_NUMBER = re.compile(r"^\d{1,3}\s+|\s+\d{1,3}(\s*(/|of)\s*\d{1,3})?$")


def _key(line: str) -> str:
    return _EDGE_NUMBER.sub("", line).strip().lower()


LOGO = -1  # block number used to mark text read from an image by OCR


@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception:  # OCR is optional: without it, image text is simply skipped
        return None


def _correct_terms(text: str) -> str:
    """Snap OCR'd product names to the domain vocabulary ("drant" -> "Qdrant", "chroma" -> "ChromaDB")."""
    terms = {t.lower(): t for t in config.DOMAIN_TERMS}
    hit = difflib.get_close_matches(text.lower(), terms, n=1, cutoff=0.8)
    return terms[hit[0]] if hit else text


def image_text_blocks(page: "fitz.Page", repeated: set[int], min_confidence: float = 0.8) -> list[tuple]:
    """Text inside images (product logos, text rendered as pictures) as pseudo text blocks.

    Many slides show product names only as logos (e.g. three unlabeled comparison columns with a
    logo under each), so without this the numbers cannot be attributed to the right product.
    Skips page backgrounds, tiny icons and images repeated across slides (the company logo).
    """
    engine = _ocr_engine()
    if engine is None:
        return []
    W, H = page.rect.width, page.rect.height
    squash = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())  # OCR drops spaces, so compare without them
    seen = {squash(page.get_text("text"))}
    blocks = []
    for im in page.get_image_info(xrefs=True):
        r = fitz.Rect(im["bbox"]) & page.rect
        if im["xref"] in repeated or r.width * r.height > 0.5 * W * H or max(r.width, r.height) < 20:
            continue
        pix = page.get_pixmap(clip=r, dpi=200, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        result, _ = engine(img)
        lines = []
        for _, text, conf in result or []:
            text = text.strip()
            if conf < min_confidence or sum(ch.isalnum() for ch in text) < 3:
                continue
            if len(text.split()) <= 3:
                text = _correct_terms(text)  # names and logos
            key = squash(text)
            if any(key in s for s in seen):  # already on the slide, or in an overlapping image
                continue
            seen.add(key)
            lines.append(text)
        if lines:
            blocks.append((r.x0, r.y0, r.x1, r.y1, "\n".join(lines) + "\n", LOGO, 0))
    return blocks


def _repeated_images(doc: "fitz.Document") -> set[int]:
    counts = Counter(x for page in doc for x in {im["xref"] for im in page.get_image_info(xrefs=True)})
    return {x for x, c in counts.items() if c >= 3}


def _reading_order_text(page: "fitz.Page", row_tolerance: float = 6.0, extra: list | None = None) -> str:
    """Join text blocks in reading order without merging lines across columns.

    get_text(sort=True) merges lines that share a baseline, which interleaves multi-column
    slides line by line. Instead we keep each text block intact and choose between:
    * column-major: slides with side-by-side columns (product comparisons, do's/don'ts),
      where each column belongs together;
    * row-major: tables (cells line up in rows) and ordinary single-column slides.
    """
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()] + (extra or [])
    columns = _columns(blocks, page.rect.width)
    if columns:
        return "\n".join(b[4] for b in columns)
    return _rows(blocks, row_tolerance)


def _columns(blocks: list, page_width: float, table_alignment: float = 0.7) -> list | None:
    """Blocks in column-major order, or None if the slide is not a side-by-side column layout."""
    full_width = [b for b in blocks if b[2] - b[0] > 0.6 * page_width]
    narrow = [b for b in blocks if b not in full_width]
    starts: list[list[float]] = []  # cluster block left edges into columns
    for x in sorted(b[0] for b in narrow):
        if starts and x - starts[-1][-1] < 0.12 * page_width:
            starts[-1].append(x)
        else:
            starts.append([x])
    col_of = lambda b: max(i for i, c in enumerate(starts) if b[0] >= c[0])
    groups = [[b for b in narrow if col_of(b) == i] for i in range(len(starts))]
    big = [g for g in groups if sum(len(b[4].strip()) > 3 for b in g) >= 3]
    if len(big) < 2:
        return None
    inner = [b for g in big for b in g if len(b[4].strip()) > 3]
    aligned = sum(any(abs(b[1] - o[1]) <= 3 and col_of(o) != col_of(b) for o in inner) for b in inner)
    if aligned / len(inner) >= table_alignment:
        return None  # cells line up in rows: it is a table, read it row by row
    top = min(b[1] for b in narrow)
    header = sorted((b for b in full_width if b[1] < top), key=lambda b: b[1])
    footer = sorted((b for b in full_width if b[1] >= top), key=lambda b: b[1])
    # A logo in a column names what the column is about, so it goes first ("Qdrant", then its specs).
    body = [b for g in groups for b in sorted(g, key=lambda b: (b[5] != LOGO, b[1]))]
    return header + body + footer


def _rows(blocks: list, row_tolerance: float) -> str:
    """Group blocks whose tops are within `row_tolerance` points into rows; read rows
    top-to-bottom and blocks left-to-right."""
    blocks = sorted(blocks, key=lambda b: b[1])
    rows: list[list] = []
    for b in blocks:
        if rows and b[1] - rows[-1][0][1] <= row_tolerance:
            rows[-1].append(b)
        else:
            rows.append([b])
    return "\n".join(b[4] for row in rows for b in sorted(row, key=lambda b: b[0]))


def _page_lines(page: "fitz.Page", repeated: set[int] = frozenset()) -> list[str]:
    extra = image_text_blocks(page, repeated) if config.OCR_SLIDE_IMAGES else []
    text = _reading_order_text(page, extra=extra)
    if len(text.strip()) < 20:
        # Probably an image-only slide: try OCR (needs Tesseract installed; skipped silently otherwise).
        try:
            text = page.get_text("text", textpage=page.get_textpage_ocr(full=True, dpi=200))
        except Exception:
            pass
    text = unicodedata.normalize("NFKC", text)  # ligatures like "ﬁ" -> "fi", odd spaces -> " "
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    out: list[str] = []
    marker = ""
    for line in filter(None, lines):
        if len(line) <= 3 and not any(ch.isalnum() for ch in line):
            marker = line  # a lone bullet/icon such as ✅ or 🆇: attach it to the next line
            continue
        out.append(f"{marker} {line}" if marker else line)
        marker = ""
    return out


def load_pdf(path: Path) -> list[dict]:
    """Return [{source, page, text}] with repeated headers/footers and page numbers removed."""
    with fitz.open(path) as doc:
        repeated = _repeated_images(doc)
        pages = [_page_lines(page, repeated) for page in doc]

    # Boilerplate = a line that appears on at least half of the pages (logos, footers, course name).
    # Lines are compared without a leading/trailing page number, because the footer and the page
    # number are often extracted as one line ("Course name   12").
    n = len(pages)
    counts = Counter(key for lines in pages for key in {_key(l) for l in lines})
    boilerplate = {key for key, c in counts.items() if key and n >= 4 and c >= max(3, n / 2)}

    records = []
    for number, lines in enumerate(pages, start=1):
        kept = [l for l in lines if _key(l) not in boilerplate and not _PAGE_NUMBER.match(l)]
        records.append({"source": path.name, "page": number, "text": "\n".join(kept)})
    return records
