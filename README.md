# Document Q&A Assistant (RAG)

Ask questions about your PDF documents and get answers grounded in the document's text, with page-level citations.

**🔗 Live demo:** https://geetichahal-doc-qa-rag-app-fmr4cx.streamlit.app

## How it works

1. **Load** – extract text from each PDF page, keeping page numbers
   - **Images & scanned pages (optional):** pages with embedded images or vector diagrams are rendered with `pypdfium2` and sent to Gemini vision, which writes a detailed description of each figure (caption, components, values, takeaway). Pages with no text layer are transcribed. These become searchable chunks labelled as figures, so questions like *"What does Figure 2 show?"* can be answered and cited.
2. **Chunk** – split text into ~400-char overlapping chunks at sentence boundaries (size chosen by evaluation, see below)
3. **Embed** – convert chunks into 768-dim vectors using Gemini embeddings (`gemini-embedding-001`)
4. **Retrieve** – find the chunks most similar to the question (cosine similarity in NumPy)
5. **Generate** – Gemini answers using only the retrieved chunks, citing sources like [1], and says so when the answer is not in the document
6. **UI** – a document reader, not a chat: the PDF page is shown like a viewer, and clicking a citation under an answer jumps to that page with the **cited passage highlighted in yellow** (`src/highlight.py` locates the chunk's characters on the page with pdfium and draws over them)

## Tech stack

Python · Streamlit · Google Gemini API (text, embeddings, vision) · pypdf · pypdfium2 · Pillow · NumPy

No vector database: for document-sized collections, a single NumPy matrix multiplication is fast and keeps retrieval fully transparent.

## Evaluation

I built a test set of **25 questions** on the paper [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (15 pages): 20 with known answers and pages, plus 5 the paper cannot answer (e.g. "How many parameters does BERT have?"). Each chunk size was scored on:

- **Retrieval hit rate** – a retrieved chunk came from a page containing the answer
- **Answer accuracy** – the answer contains the expected fact
- **Citation accuracy** – the answer cited a chunk from a correct page
- **Refusal accuracy** – for unanswerable questions, the assistant said it couldn't find the answer instead of guessing

| Chunk size (overlap) | Chunks | Retrieval | Answers | Citations | Refusals |
|---|---|---|---|---|---|
| **400 (80)** | 139 | **100%** | **100%** | **100%** | **100%** |
| 800 (150) | 66 | 95% | 95% | 95% | 100% |
| 1200 (250) | 47 | 95% | 95% | 90% | 100% |

**Findings**
- **Smaller chunks retrieved small facts better.** The only miss ("Who proposed scaled dot-product attention?") is answered in a page-1 footnote. In 800+ character chunks it is mixed with the author list and abstract, so its embedding no longer matches the question. The app now uses 400-character chunks.
- **No hallucinations on unanswerable questions** at any chunk size: all 15 refusals were correct.
- **Limitations:** 25 questions on one paper is a small test set, so the differences between configs rest on 1–2 questions. The questions are mostly single-fact lookups; questions that need several sections combined are not yet tested.

Full results with every answer: [`eval/results.md`](eval/results.md) · Reproduce: `python -m eval.run_eval`

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Gemini API key
```

Start the app:

```bash
streamlit run app.py
```

Test the PDF loader (add `--visuals` to also read figures and scanned pages):

```bash
python -m src.loader path/to/file.pdf --visuals
```

Test the chunker:

```bash
python -m src.chunker path/to/file.pdf
```

Test search (needs your API key in `.env`):

```bash
python -m src.vector_store path/to/file.pdf "your question"
```

Ask questions (needs your API key in `.env`):

```bash
python -m src.generator path/to/file.pdf "question 1" "question 2"
```

### Example

```
Q: How does the SQL assistant keep the database safe?
A: ...by validating generated queries and restricting database execution
   to approved read-only operations [1].
   source: resume.pdf, page 1 (score 0.62)

Q: Who won the 2022 FIFA World Cup?
A: I couldn't find the answer in the uploaded document(s).
```

## Deploy (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → **Deploy a public app from GitHub**
2. Repository: this repo · Branch: `main` · Main file: `app.py`
3. **Advanced settings** → Python 3.12 → Secrets:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
4. Deploy

The public demo runs on a shared free-tier API key, which allows **1,000 embeddings per day**. To make that last:

- **The sample paper's embeddings are precomputed** (`assets/sample_vectors.npy`). Only the vectors are stored, not the paper's text: the app downloads the PDF from arXiv, re-chunks it, and reuses the vectors only if a SHA-256 hash of the chunk texts matches. Loading the sample costs zero API calls (0.4s instead of ~1 min).
- **Embedding requests are paced** to stay under the per-minute limit instead of hitting it and retrying.
- **Daily-limit errors are not retried** (they reset in hours, not seconds) and show a friendly message.
- Uploads are limited to 10 pages and 15 questions per session.

