"""Read visual content in PDFs with Gemini's vision ability.

Two cases plain text extraction (pypdf) misses:
  1. Scanned pages: the page is a photo, so there is no text layer at all.
     -> render the page to an image and ask Gemini to transcribe it.
  2. Figures, charts and diagrams on normal pages.
     -> render the page and ask Gemini to describe only the visuals.
        The description becomes a searchable chunk, so questions like
        "What does Figure 1 show?" can be answered.

Rendering uses pypdfium2 (the PDF engine from Chrome, permissive license).
"""

import io

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from google.genai import types

from src.embeddings import get_client, with_retry

VISION_MODEL = "gemini-3.5-flash-lite"
NONE_REPLY = "NONE"

# A page "has visuals" if it contains an embedded image, or many vector
# shapes (charts/diagrams drawn as paths). Calibrated on a real paper:
# table borders produce ~30-50 paths, diagrams produce hundreds.
MIN_PATHS_FOR_DIAGRAM = 100
MIN_TEXT_CHARS = 50  # fewer extractable characters than this = probably a scanned page

TRANSCRIBE_PROMPT = """This is one page of a PDF that has no text layer (likely scanned or a photo).
1. Transcribe ALL readable text exactly, in reading order.
2. Then, if there are any figures, charts, diagrams, photos or tables, describe each one
   under a heading "Visual content:" - what it shows, labels, numbers and trends.
Reply with plain text only. If the page is blank, reply NONE."""

DESCRIBE_PROMPT = """Describe every figure, chart, diagram, photo or illustration on this PDF page.
For each one include: its caption/title if visible, what it shows, labels and components,
any numbers or values, and the key takeaway or trend.
Refer to each figure by the number in its own caption (e.g. "Figure 2"), not by its order on the page.
Do NOT transcribe the normal body text of the page. Tables made only of text can be skipped.
Start directly with the description, with no preamble.
If the page has no visual content, reply exactly NONE."""


def page_visual_stats(page: pdfium.PdfPage) -> tuple[int, int]:
    """Count embedded images and vector path objects on a page."""
    images = paths = 0
    for obj in page.get_objects():
        if obj.type == pdfium_raw.FPDF_PAGEOBJ_IMAGE:
            images += 1
        elif obj.type == pdfium_raw.FPDF_PAGEOBJ_PATH:
            paths += 1
    return images, paths


def render_page_png(page: pdfium.PdfPage, scale: float = 1.5) -> bytes:
    """Render a PDF page to PNG bytes (scale 1.5 ≈ 108 DPI: readable, still small)."""
    buffer = io.BytesIO()
    page.render(scale=scale).to_pil().save(buffer, format="PNG")
    return buffer.getvalue()


def ask_about_image(png: bytes, prompt: str) -> str | None:
    """Send a page image to Gemini. Returns None if the model says there's nothing to read."""
    response = with_retry(lambda: get_client().models.generate_content(
        model=VISION_MODEL,
        contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
        config=types.GenerateContentConfig(temperature=0.1),
    ))
    text = (response.text or "").strip()
    return None if not text or text.upper().startswith(NONE_REPLY) else text


def transcribe_page(page: pdfium.PdfPage) -> str | None:
    return ask_about_image(render_page_png(page), TRANSCRIBE_PROMPT)


def describe_visuals(page: pdfium.PdfPage) -> str | None:
    return ask_about_image(render_page_png(page), DESCRIBE_PROMPT)
