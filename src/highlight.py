"""Render a PDF page with the cited passage highlighted, like a highlighter pen.

How it works:
  1. pdfium gives the page's text, with every character's position on the page.
  2. We find the cited chunk in that text. Spaces and line breaks are ignored
     when matching, because pypdf (used for chunking) and pdfium space text
     slightly differently. If the full passage isn't found (e.g. ligatures
     like "ﬁ"), we fall back to matching its beginning.
  3. pdfium returns rectangles for that character range; we draw them in
     translucent yellow on the rendered page image.
"""

import io

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

HIGHLIGHT = (255, 214, 10, 95)   # translucent highlighter yellow (RGBA)
PROBE_SIZES = (80, 50, 30, 18)   # characters (without spaces) used to locate the passage


def _squash(text: str) -> tuple[str, list[int]]:
    """Remove whitespace, lowercased. Returns the squashed text and, for each kept
    character, its index in the original text."""
    kept, index = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            kept.append(ch.lower())
            index.append(i)
    return "".join(kept), index


def find_passage(page_text: str, passage: str) -> tuple[int, int] | None:
    """Return (start, end) character indexes of `passage` in `page_text`, or None."""
    page_sq, index = _squash(page_text)
    pas_sq, _ = _squash(passage)
    if not page_sq or not pas_sq:
        return None
    start = page_sq.find(pas_sq)
    if start != -1:
        return index[start], index[start + len(pas_sq) - 1] + 1
    for size in PROBE_SIZES:  # locate the start and the end separately
        if len(pas_sq) < size:
            continue
        head = page_sq.find(pas_sq[:size])
        if head == -1:
            continue
        tail = page_sq.find(pas_sq[-size:], head)
        end = tail + size if tail != -1 else min(head + len(pas_sq), len(page_sq))
        return index[head], index[end - 1] + 1
    return None


def passage_rects(page: pdfium.PdfPage, passage: str) -> list[tuple[float, float, float, float]]:
    """Rectangles (left, bottom, right, top in PDF points) covering `passage` on the page."""
    textpage = page.get_textpage()
    try:
        span = find_passage(textpage.get_text_range(), passage)
        if span is None:
            return []
        start, end = span
        n = textpage.count_rects(start, end - start)
        return [textpage.get_rect(i) for i in range(n)]
    finally:
        textpage.close()


def page_count(pdf_bytes: bytes) -> int:
    return len(pdfium.PdfDocument(pdf_bytes))


def render_page(pdf_bytes: bytes, page_number: int, passage: str | None = None,
                scale: float = 1.6) -> tuple[bytes, bool]:
    """Render a page (1-based) as PNG, highlighting `passage` if given.

    Returns (png_bytes, highlighted) where highlighted is False if the passage
    couldn't be located (e.g. a scanned page or a figure description).
    """
    doc = pdfium.PdfDocument(pdf_bytes)
    page = doc[page_number - 1]
    image = page.render(scale=scale).to_pil().convert("RGBA")
    highlighted = False
    if passage:
        rects = passage_rects(page, passage)
        if rects:
            _, height = page.get_size()
            overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            for left, bottom, right, top in rects:
                # PDF y-axis points up from the bottom; image y-axis points down from the top.
                box = (left * scale - 1, (height - top) * scale - 1, right * scale + 1, (height - bottom) * scale + 1)
                draw.rectangle(box, fill=HIGHLIGHT)
            image = Image.alpha_composite(image, overlay)
            highlighted = True
    out = io.BytesIO()
    image.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue(), highlighted
