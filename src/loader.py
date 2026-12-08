"""Step 1: Load a PDF and extract its text page by page.

We keep the page number with every piece of text so that, later, the
assistant can cite *where* in the document an answer came from.

With read_visuals=True, Gemini vision also:
  - transcribes scanned pages (pages with no text layer), and
  - describes figures/charts/diagrams, added as extra "figure" pages.
"""

import io
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader

MAX_VISION_PAGES = 10  # cap Gemini vision calls per document (free-tier quota)


@dataclass
class Page:
    source: str       # file name, e.g. "notes.pdf"
    page_number: int  # 1-based, as a human would count
    text: str
    kind: str = "text"  # "text", "scanned" (transcribed from an image) or "figure" (description of visuals)


def _read_bytes(file: str | BinaryIO) -> bytes:
    if isinstance(file, str):
        with open(file, "rb") as f:
            return f.read()
    if hasattr(file, "getvalue"):
        return file.getvalue()
    file.seek(0)
    return file.read()


def load_pdf(
    file: str | BinaryIO,
    source_name: str | None = None,
    read_visuals: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[Page]:
    """Read a PDF (a path or an uploaded file object) into a list of Pages.

    read_visuals: also use Gemini vision for scanned pages and figures.
    on_progress:  optional callback(done, total, message) for progress bars.
    """
    data = _read_bytes(file)
    name = source_name or (os.path.basename(file) if isinstance(file, str) else "uploaded.pdf")
    reader = PdfReader(io.BytesIO(data))
    texts = [(p.extract_text() or "").strip() for p in reader.pages]

    pages = [Page(name, i, t) for i, t in enumerate(texts, start=1) if len(t) >= 1]
    if read_visuals:
        pages = _add_visual_content(data, name, texts, pages, on_progress)

    if not pages:
        hint = "" if read_visuals else " Turn on image reading to transcribe scanned pages."
        raise ValueError(f"No text found in {name}. It may be a scanned PDF (images only).{hint}")
    pages.sort(key=lambda p: (p.page_number, p.kind != "text"))  # keep reading order
    return pages


def _add_visual_content(data, name, texts, pages, on_progress) -> list[Page]:
    # Imported here so the basic text-only path doesn't need pypdfium2 or an API key.
    import pypdfium2 as pdfium

    from src.vision import (
        MIN_PATHS_FOR_DIAGRAM, MIN_TEXT_CHARS, describe_visuals, page_visual_stats, transcribe_page,
    )

    doc = pdfium.PdfDocument(data)
    # Decide which pages need vision: scanned pages first, then pages with figures.
    jobs = []
    for i, text in enumerate(texts):
        images, paths = page_visual_stats(doc[i])
        if len(text) < MIN_TEXT_CHARS and (images or paths):
            jobs.append((i, "scanned"))
        elif images or paths >= MIN_PATHS_FOR_DIAGRAM:
            jobs.append((i, "figure"))
    jobs.sort(key=lambda job: job[1] != "scanned")
    jobs = jobs[:MAX_VISION_PAGES]

    for done, (i, kind) in enumerate(jobs):
        if on_progress:
            what = "Reading scanned page" if kind == "scanned" else "Describing figures on page"
            on_progress(done, len(jobs), f"{what} {i + 1}...")
        if kind == "scanned":
            result = transcribe_page(doc[i])
            if result:
                # Replace any tiny text fragment from this page with the full transcription.
                pages = [p for p in pages if p.page_number != i + 1]
                pages.append(Page(name, i + 1, result, kind="scanned"))
        else:
            result = describe_visuals(doc[i])
            if result:
                pages.append(Page(name, i + 1, result, kind="figure"))
    if on_progress and jobs:
        on_progress(len(jobs), len(jobs), "Done reading images.")
    return pages


if __name__ == "__main__":
    # Quick manual test:  python -m src.loader path/to/file.pdf [--visuals]
    import sys

    visuals = "--visuals" in sys.argv
    path = [a for a in sys.argv[1:] if not a.startswith("--")][0]
    for page in load_pdf(path, read_visuals=visuals, on_progress=lambda d, t, m: print(f"  [{d}/{t}] {m}")):
        print(f"--- page {page.page_number} [{page.kind}] ({len(page.text)} chars) ---")
        print(page.text[:300], "...\n")
