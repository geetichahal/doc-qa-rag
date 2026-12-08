"""Step 3b: Store chunk embeddings and find the most similar ones to a question.

We use plain NumPy instead of a vector database (Chroma, FAISS, Pinecone).
For a few thousand chunks, one matrix multiplication is fast enough, and
it makes every step of the search visible and easy to explain.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.chunker import Chunk
from src.embeddings import embed_documents, embed_query


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: 1 = same meaning, ~0 = unrelated


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors  # shape (n_chunks, dim), each row unit length

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "VectorStore":
        """Embed all chunks (one API call per 100 chunks) and build the store."""
        if not chunks:
            raise ValueError("No chunks to index")
        vectors = embed_documents([c.text for c in chunks])
        return cls(chunks, vectors)

    def search(self, question: str, top_k: int = 4) -> list[SearchResult]:
        """Return the top_k chunks most similar to the question."""
        q = embed_query(question)
        # Vectors are unit length, so dot product = cosine similarity.
        scores = self.vectors @ q                 # shape (n_chunks,)
        best = np.argsort(scores)[::-1][:top_k]   # indices, highest score first
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]

    # --- Saving / loading, so we don't pay to re-embed the same document ---

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks], indent=2))

    @classmethod
    def load(cls, folder: str | Path) -> "VectorStore":
        folder = Path(folder)
        vectors = np.load(folder / "vectors.npy")
        chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text())]
        return cls(chunks, vectors)


if __name__ == "__main__":
    # Quick manual test:  python -m src.vector_store path/to/file.pdf "your question"
    import sys

    from src.chunker import chunk_pages
    from src.loader import load_pdf

    store = VectorStore.from_chunks(chunk_pages(load_pdf(sys.argv[1])))
    print(f"Indexed {len(store.chunks)} chunks, vector size {store.vectors.shape[1]}\n")
    for r in store.search(sys.argv[2], top_k=3):
        print(f"{r.score:.3f}  [page {r.chunk.page_number}] {r.chunk.text[:100]!r}")
