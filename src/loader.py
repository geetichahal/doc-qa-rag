"""Step 1: Load a PDF and extract its text page by page.

We keep the page number with every piece of text so that, later, the
assistant can cite *where* in the document an answer came from.
"""

import os
from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader


@dataclass
class Page:
    source: str       # file name, e.g. "notes.pdf"
    page_number: int  # 1-based, as a human would count
    text: str


def load_pdf(file: str | BinaryIO, source_name: str | None = None) -> list[Page]:
    """Read a PDF (a path or an uploaded file object) into a list of Pages.

    Pages with no extractable text (e.g. scanned images) are skipped.
    """
    reader = PdfReader(file)
    name = source_name or (os.path.basename(file) if isinstance(file, str) else "uploaded.pdf")

    pages = []
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = (pdf_page.extract_text() or "").strip()
        if text:
            pages.append(Page(source=name, page_number=i, text=text))

    if not pages:
        raise ValueError(
            f"No text found in {name}. It may be a scanned PDF (images only)."
        )
    return pages


if __name__ == "__main__":
    # Quick manual test:  python -m src.loader path/to/file.pdf
    import sys

    for page in load_pdf(sys.argv[1]):
        print(f"--- page {page.page_number} ({len(page.text)} chars) ---")
        print(page.text[:300], "...\n")
