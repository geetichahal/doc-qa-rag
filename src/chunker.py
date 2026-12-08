"""Step 2: Split page text into overlapping chunks.

Why chunk at all?
- Embeddings work best on short, focused text. A whole page mixes topics,
  so its embedding is a blurry "average" and retrieval gets worse.
- The LLM's prompt has limited room; sending a few small relevant chunks is
  cheaper and more accurate than sending whole documents.

Why overlap?
- If an answer sits on the border between two chunks, overlap makes sure
  at least one chunk contains the full sentence.

Why try to break at paragraph/sentence boundaries?
- Cutting mid-sentence produces fragments that are harder to embed and
  harder for the LLM to read.
"""

from dataclasses import dataclass

from src.loader import Page

# Preferred places to cut, best first.
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    chunk_id: str     # e.g. "notes.pdf-p3-c1"
    source: str
    page_number: int
    text: str
    kind: str = "text"  # "text", "scanned" or "figure" (see src/loader.py)


def _find_cut(text: str, start: int, end: int) -> int:
    """Return a cut position <= end, preferring a natural boundary.

    Only looks in the second half of the window so chunks don't get tiny.
    """
    if end >= len(text):
        return len(text)
    min_cut = start + (end - start) // 2
    for sep in SEPARATORS:
        pos = text.rfind(sep, min_cut, end)
        if pos != -1:
            return pos + len(sep)
    return end  # no boundary found: hard cut


def split_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters,
    each starting `overlap` characters before the previous one ended."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        cut = _find_cut(text, start, start + chunk_size)
        piece = text[start:cut].strip()
        if piece:
            chunks.append(piece)
        if cut >= len(text):
            break
        # Step back by `overlap`, but always move forward overall.
        next_start = max(cut - overlap, start + 1)
        # Don't start mid-word: skip ahead to the next word boundary.
        space = text.find(" ", next_start, cut)
        if next_start > 0 and not text[next_start - 1].isspace() and space != -1:
            next_start = space + 1
        start = next_start
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    """Chunk every page, keeping source and page number on each chunk."""
    chunks = []
    for page in pages:
        suffix = "" if page.kind == "text" else f"-{page.kind}"
        for i, text in enumerate(split_text(page.text, chunk_size, overlap), start=1):
            if page.kind == "figure":
                # Label every piece, so each chunk still says what it describes.
                text = f"[Figure description, page {page.page_number}] {text}"
            chunks.append(
                Chunk(
                    chunk_id=f"{page.source}-p{page.page_number}{suffix}-c{i}",
                    source=page.source,
                    page_number=page.page_number,
                    text=text,
                    kind=page.kind,
                )
            )
    return chunks


if __name__ == "__main__":
    # Quick manual test:  python -m src.chunker path/to/file.pdf
    import sys

    from src.loader import load_pdf

    chunks = chunk_pages(load_pdf(sys.argv[1]))
    print(f"{len(chunks)} chunks\n")
    for c in chunks:
        print(f"[{c.chunk_id}] {len(c.text)} chars")
        print(c.text[:120].replace("\n", " "), "...\n")
