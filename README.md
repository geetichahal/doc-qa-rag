# Document Q&A Assistant (RAG)

Ask questions about your PDF documents and get answers grounded in the document's text, with page-level citations.

> 🚧 Work in progress — being built step by step.

## How it works

1. **Load** – extract text from each PDF page, keeping page numbers ✅
2. **Chunk** – split text into ~800-char overlapping chunks at sentence boundaries ✅
3. **Embed** – convert chunks into 768-dim vectors using Gemini embeddings (`gemini-embedding-001`) ✅
4. **Retrieve** – find the chunks most similar to the question (cosine similarity in NumPy) ✅
5. **Generate** – Gemini answers using only the retrieved chunks, citing pages
6. **UI** – Streamlit app for uploading PDFs and chatting

## Tech stack

Python · Streamlit · Google Gemini API · pypdf · NumPy

No vector database: for document-sized collections, a single NumPy matrix multiplication is fast and keeps retrieval fully transparent.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Gemini API key
```

Test the PDF loader:

```bash
python -m src.loader path/to/file.pdf
```

Test the chunker:

```bash
python -m src.chunker path/to/file.pdf
```

Test search (needs your API key in `.env`):

```bash
python -m src.vector_store path/to/file.pdf "your question"
```
