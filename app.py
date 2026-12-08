"""Step 5: Streamlit web app.

Run with:  streamlit run app.py
"""

import hashlib
import os

import streamlit as st

from src.chunker import chunk_pages
from src.generator import answer_question
from src.loader import load_pdf
from src.vector_store import VectorStore

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

# Limits for the public demo, which runs on a free-tier API key shared by all visitors.
MAX_PAGES = 20
MAX_QUESTIONS_PER_SESSION = 15

# On Streamlit Cloud the key comes from st.secrets; locally it comes from .env.
if "GEMINI_API_KEY" not in os.environ:
    try:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass

# session_state survives reruns (Streamlit re-runs this script on every click).
st.session_state.setdefault("store", None)
st.session_state.setdefault("indexed_key", None)
st.session_state.setdefault("messages", [])  # [{"role", "content", "sources"}]


def files_key(files) -> str:
    """A fingerprint of the uploaded files, so we only re-embed when they change."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    return h.hexdigest()


def build_store(files) -> VectorStore:
    pages = []
    for f in files:
        try:
            pages += load_pdf(f, source_name=f.name)
        except ValueError as e:  # e.g. scanned PDF with no text
            st.warning(str(e))
    if not pages:
        raise ValueError("None of the uploaded files contained readable text.")
    if len(pages) > MAX_PAGES:
        raise ValueError(f"The uploaded files have {len(pages)} pages; this demo allows up to {MAX_PAGES}.")
    return VectorStore.from_chunks(chunk_pages(pages))


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['source']} — page {s['page']}** · similarity {s['score']:.2f}")
            st.caption(s["text"])


# ---------------- Sidebar: upload & settings ----------------
with st.sidebar:
    st.header("📄 Documents")
    files = st.file_uploader(f"Upload PDF files (up to {MAX_PAGES} pages total)",
                             type="pdf", accept_multiple_files=True)

    if files:
        key = files_key(files)
        if key != st.session_state.indexed_key:
            with st.spinner("Reading and indexing documents..."):
                try:
                    st.session_state.store = build_store(files)
                    st.session_state.indexed_key = key
                    st.session_state.messages = []
                except Exception as e:
                    st.session_state.store = None
                    st.error(f"Could not index documents: {e}")
        if st.session_state.store:
            n = len(st.session_state.store.chunks)
            st.success(f"Indexed {len(files)} file(s) · {n} chunks")
    else:
        st.session_state.store = None
        st.session_state.indexed_key = None

    st.divider()
    top_k = st.slider("Chunks to retrieve", 1, 10, 4,
                      help="How many of the most similar chunks are sent to the model.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main: chat ----------------
st.title("Document Q&A Assistant")
st.caption("Answers come only from your uploaded PDFs, with citations you can check.")

if not st.session_state.store:
    st.info("⬅️ Upload one or more PDFs to start asking questions.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

asked = sum(m["role"] == "user" for m in st.session_state.messages)
if asked >= MAX_QUESTIONS_PER_SESSION:
    st.warning(f"This demo allows {MAX_QUESTIONS_PER_SESSION} questions per session. "
               "Clone the repo to run it with your own API key.")
    st.stop()

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                ans = answer_question(st.session_state.store, question, top_k=top_k)
                content = ans.text
                sources = [
                    {"source": s.chunk.source, "page": s.chunk.page_number,
                     "score": s.score, "text": s.chunk.text}
                    for s in ans.sources
                ]
            except Exception as e:
                content, sources = f"⚠️ Something went wrong: {e}", []
        st.markdown(content)
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": content, "sources": sources})
