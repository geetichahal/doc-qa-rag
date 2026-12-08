"""Step 3a: Turn text into embedding vectors with the Gemini API.

An embedding is a list of numbers that captures the *meaning* of a text.
Texts with similar meaning get vectors that point in similar directions,
even if they use different words ("salary" vs "pay").
"""

import os

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768    # model supports up to 3072; 768 is ~4x smaller with little quality loss
BATCH_SIZE = 100   # max texts per API request

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Create the Gemini client once and reuse it."""
    global _client
    if _client is None:
        load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = genai.Client(api_key=api_key)
    return _client


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so cosine similarity = dot product.

    Needed because we ask for 768 of the model's 3072 dimensions; truncated
    vectors are no longer unit length.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    """Embed a list of texts. Returns an array of shape (len(texts), EMBED_DIM).

    task_type tells the model how the text will be used:
      - "RETRIEVAL_DOCUMENT" for chunks we store
      - "RETRIEVAL_QUERY"    for the user's question
    Using the matching pair gives better search results than one generic type.
    """
    client = get_client()
    all_vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        all_vectors.extend(e.values for e in result.embeddings)
    return _normalize(np.array(all_vectors, dtype=np.float32))


def embed_documents(texts: list[str]) -> np.ndarray:
    return embed_texts(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text], "RETRIEVAL_QUERY")[0]
