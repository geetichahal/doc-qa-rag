"""Step 4: Generate a grounded answer with citations.

This is the "G" in RAG. We give Gemini the retrieved chunks as numbered
sources and instruct it to:
  1. answer ONLY from those sources (reduces hallucination),
  2. cite them like [1], [2] so the user can verify the answer,
  3. say it doesn't know when the sources don't contain the answer.
"""

import re
from dataclasses import dataclass

from google.genai import types

from src.embeddings import get_client, with_retry
from src.vector_store import SearchResult, VectorStore

CHAT_MODEL = "gemini-3.5-flash-lite"
NOT_FOUND = "I couldn't find the answer in the uploaded document(s)."

SYSTEM_PROMPT = f"""You are a document question-answering assistant.

Rules:
- Answer using ONLY the numbered sources provided. Do not use outside knowledge.
- After each claim, cite the source number(s) in square brackets, e.g. [1] or [2][3].
- Some sources are descriptions of figures, charts or images in the document. Use them to
  answer questions about what a figure or image shows, and say it comes from a figure.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise and factual. Do not invent details, numbers, or citations."""


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]   # only the sources the model actually cited
    retrieved: list[SearchResult]  # everything we sent to the model


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks as numbered sources followed by the question."""
    labels = {"figure": ", description of a figure/image", "scanned": ", transcribed from a scanned page"}
    blocks = [
        f"[{i}] (source: {r.chunk.source}, page {r.chunk.page_number}"
        f"{labels.get(getattr(r.chunk, 'kind', 'text'), '')})\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(text: str, n_sources: int) -> list[int]:
    """Extract citation numbers like [2] from the answer, ignoring invalid ones."""
    found = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return sorted(n for n in found if 1 <= n <= n_sources)


def answer_question(store: VectorStore, question: str, top_k: int = 4) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")

    results = store.search(question, top_k=top_k)
    response = with_retry(lambda: get_client().models.generate_content(
        model=CHAT_MODEL,
        contents=build_prompt(question, results),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,  # low = more factual, less creative
        ),
    ))
    text = (response.text or "").strip() or NOT_FOUND
    used = [results[n - 1] for n in cited_numbers(text, len(results))]
    return Answer(text=text, sources=used, retrieved=results)


if __name__ == "__main__":
    # Quick manual test:  python -m src.generator path/to/file.pdf "your question"
    import sys

    from src.chunker import chunk_pages
    from src.loader import load_pdf

    store = VectorStore.from_chunks(chunk_pages(load_pdf(sys.argv[1])))
    for q in sys.argv[2:]:
        ans = answer_question(store, q)
        print(f"Q: {q}\nA: {ans.text}")
        for i, s in enumerate(ans.sources, start=1):
            print(f"   source: {s.chunk.source}, page {s.chunk.page_number} (score {s.score:.2f})")
        print()
