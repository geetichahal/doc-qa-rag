"""Streamlit web app for the Document Q&A Assistant.

Run with:  streamlit run app.py
"""

import hashlib
import html
import io
import json
import os
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader
import streamlit as st

from src.chunker import chunk_pages
from src.embeddings import is_daily_quota_error
from src.generator import answer_question, cited_numbers
from src.loader import load_pdf
from src.vector_store import VectorStore

st.set_page_config(page_title="DocQA · Ask your PDFs", page_icon="📄", layout="wide")

# Limits for the public demo, which runs on a free-tier API key shared by all visitors.
# The free tier allows 1,000 embeddings per day; 10 pages is ~100 chunks.
MAX_PAGES = 10
MAX_QUESTIONS_PER_SESSION = 15
GITHUB_URL = "https://github.com/geetichahal/doc-qa-rag"
ASSETS = Path(__file__).resolve().parent / "assets"

SAMPLE = {
    "name": "Attention Is All You Need.pdf",
    "url": "https://arxiv.org/pdf/1706.03762v7",
    "questions": [
        "How many attention heads does the base model use?",
        "Why are the dot products scaled by 1/sqrt(d_k)?",
        "What hardware was used and how long did training take?",
        "How many parameters does BERT have?",
    ],
}
GENERIC_QUESTIONS = [
    "Summarize the main points of this document",
    "What are the key conclusions?",
    "What methods or approaches are described?",
    "What do the figures or images in this document show?",
]

# On Streamlit Cloud the key comes from st.secrets; locally it comes from .env.
def key_from_secrets() -> str | None:
    """Find the key in Streamlit secrets, tolerating common formatting variations."""
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets configured at all
        return None
    for name in ("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY"):
        if secrets.get(name):
            return str(secrets[name]).strip()
    for section in secrets.values():  # e.g. under a [gemini] section
        if hasattr(section, "get"):  # Streamlit sections are dict-like, not plain dicts
            for name in ("GEMINI_API_KEY", "api_key", "gemini_api_key"):
                if section.get(name):
                    return str(section[name]).strip()
    return None


if not os.environ.get("GEMINI_API_KEY") and (key := key_from_secrets()):
    os.environ["GEMINI_API_KEY"] = key

if not os.environ.get("GEMINI_API_KEY") and not Path(__file__).with_name(".env").exists():
    st.error(
        "**Gemini API key not found.** On Streamlit Cloud: open the app menu (⋮) → **Settings** → "
        '**Secrets**, add the line `GEMINI_API_KEY = "your-key"`, click **Save**, then **Reboot app**.'
    )

# ---------------- Styling ----------------
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {
  padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%); color: white;
}
.hero h1 {color: white; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: rgba(255,255,255,.9); margin: 0 0 .9rem 0; font-size: 1.02rem;}
.badge {
  display: inline-block; padding: .22rem .7rem; margin: 0 .35rem .3rem 0; border-radius: 999px;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); font-size: .8rem;
}
.step {
  background: #F4F6FB; border: 1px solid #E5E7EB; border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%;
}
.step .num {
  display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
  border-radius: 50%; background: #4F46E5; color: white; font-weight: 700; margin-bottom: .5rem;
}
.step h4 {margin: .1rem 0 .3rem 0;}
.step p {color: #4B5563; font-size: .92rem; margin: 0;}
.src {
  border: 1px solid #E5E7EB; border-left: 4px solid #4F46E5; border-radius: 10px;
  padding: .7rem .9rem; margin-bottom: .6rem; background: #FAFAFF;
}
.src-head {display: flex; justify-content: space-between; align-items: center; margin-bottom: .35rem;}
.src-tag {font-weight: 700; color: #4F46E5;}
.src-meta {color: #6B7280; font-size: .82rem;}
.bar {height: 5px; background: #E5E7EB; border-radius: 3px; margin: .2rem 0 .5rem 0;}
.bar > div {height: 5px; background: #4F46E5; border-radius: 3px;}
.src-text {color: #374151; font-size: .87rem; line-height: 1.45; white-space: pre-wrap;}
.footer {text-align: center; color: #9CA3AF; font-size: .82rem; margin-top: 2rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- State ----------------
# session_state survives reruns (Streamlit re-runs this script on every click).
for key, default in {
    "store": None, "source": None, "indexed_key": None, "doc_info": None,
    "messages": [], "pending": None,
}.items():
    st.session_state.setdefault(key, default)


def files_key(files, read_visuals: bool) -> str:
    """A fingerprint of the uploaded files + settings, so we only re-index when they change."""
    h = hashlib.sha256(str(read_visuals).encode())
    for f in files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    return h.hexdigest()


def read_pages(named_files: list[tuple[str, io.BytesIO]], read_visuals: bool = False,
               on_progress=None) -> list:
    pages = []
    for name, f in named_files:
        try:
            pages += load_pdf(f, source_name=name, read_visuals=read_visuals, on_progress=on_progress)
        except ValueError as e:  # e.g. scanned PDF with no text
            st.warning(str(e))
    if not pages:
        raise ValueError("None of the uploaded files contained readable text.")
    return pages


def doc_info(names: list[str], pages: list, store: VectorStore) -> dict:
    return {
        "files": len(names),
        "pages": len({(p.source, p.page_number) for p in pages}),  # figure entries aren't extra pages
        "chunks": len(store.chunks),
        "figures": sum(p.kind == "figure" for p in pages),
        "scanned": sum(p.kind == "scanned" for p in pages),
        "names": names,
    }


def count_pages(named_files) -> int:
    total = 0
    for _, f in named_files:
        try:
            total += len(PdfReader(io.BytesIO(f.getvalue())).pages)
        except Exception:
            pass  # unreadable files are reported later by load_pdf
    return total


def build_store(named_files, read_visuals: bool = False, on_progress=None) -> tuple[VectorStore, dict]:
    # Check the page limit BEFORE any API calls, so big files don't use up quota.
    n_pages = count_pages(named_files)
    if n_pages > MAX_PAGES:
        raise ValueError(f"The uploaded files have {n_pages} pages; this demo allows up to {MAX_PAGES}.")
    pages = read_pages(named_files, read_visuals, on_progress)
    store = VectorStore.from_chunks(chunk_pages(pages))
    return store, doc_info([n for n, _ in named_files], pages, store)


@st.cache_resource(show_spinner=False)
def sample_store() -> tuple[VectorStore, dict]:
    """Load the sample paper once, shared by every visitor.

    Its embeddings are precomputed in assets/ (the API's free tier allows only
    1,000 embeddings per day). The PDF itself is downloaded from arXiv, and we
    only reuse the saved vectors if the chunk texts match exactly what they
    were computed from; otherwise we fall back to embedding again.
    """
    response = requests.get(SAMPLE["url"], timeout=30)
    response.raise_for_status()
    pages = read_pages([(SAMPLE["name"], io.BytesIO(response.content))])
    chunks = chunk_pages(pages)

    meta = json.loads((ASSETS / "sample_meta.json").read_text())
    digest = hashlib.sha256("\x00".join(c.text for c in chunks).encode()).hexdigest()
    if digest == meta["chunk_text_sha256"]:
        store = VectorStore(chunks, np.load(ASSETS / "sample_vectors.npy"))
    else:
        store = VectorStore.from_chunks(chunks)
    return store, doc_info([SAMPLE["name"]], pages, store)


def friendly_error(e: Exception) -> str:
    if is_daily_quota_error(e):
        return ("⏳ This demo has reached today's free Gemini API limit. Please try again tomorrow, "
                f"or [run it locally]({GITHUB_URL}) with your own free API key.")
    if "429" in str(e):
        return "⏳ Too many requests right now. Please wait a minute and try again."
    if isinstance(e, ValueError):  # our own checks (page limit, no text): already user-friendly
        return str(e)
    return f"⚠️ Something went wrong: {e}"


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.pending = None


def load_sample() -> bool:
    """Load the shared sample paper. Returns False (and shows an error) if it fails."""
    with st.spinner("Loading the sample paper..."):
        try:
            store, info = sample_store()
        except Exception as e:
            st.error(f"Could not load the sample paper: {e}")
            return False
    st.session_state.update(store=store, doc_info=info, source="sample", indexed_key=None)
    reset_chat()
    return True


KIND_LABELS = {"figure": "🖼️ figure · ", "scanned": "📷 scanned page · "}


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 {len(sources)} source{'s' if len(sources) > 1 else ''}"):
        for s in sources:
            pct = max(0, min(100, round(s["score"] * 100)))
            st.markdown(
                f"""<div class="src">
  <div class="src-head">
    <span class="src-tag">[{s['n']}]</span>
    <span class="src-meta">{KIND_LABELS.get(s.get('kind', 'text'), '')}{html.escape(s['source'])} · page {s['page']} · similarity {s['score']:.2f}</span>
  </div>
  <div class="bar"><div style="width:{pct}%"></div></div>
  <div class="src-text">{html.escape(s['text'])}</div>
</div>""",
                unsafe_allow_html=True,
            )


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 📄 Your documents")
    read_visuals = st.toggle(
        "🖼️ Read images & scanned pages", value=True,
        help="Uses Gemini vision to describe figures, charts and diagrams, and to read scanned "
             "pages that have no selectable text. Slower: about 4 seconds per page with images.",
    )
    files = st.file_uploader(f"Upload PDFs (up to {MAX_PAGES} pages total)",
                             type="pdf", accept_multiple_files=True)

    if files:
        key = files_key(files, read_visuals)
        if key != st.session_state.indexed_key:
            with st.spinner("Reading and indexing your documents..."):
                bar = st.empty()

                def show_progress(done, total, message):
                    bar.progress(done / total if total else 1.0, text=message)

                try:
                    store, info = build_store([(f.name, f) for f in files], read_visuals, show_progress)
                    bar.empty()
                    st.session_state.update(store=store, doc_info=info, source="upload", indexed_key=key)
                    reset_chat()
                except Exception as e:
                    st.session_state.update(store=None, doc_info=None, source=None, indexed_key=None)
                    st.error(f"Could not index documents. {friendly_error(e)}")
    elif st.session_state.source == "upload":
        # The user removed their uploads.
        st.session_state.update(store=None, doc_info=None, source=None, indexed_key=None)
        reset_chat()

    if not files:
        st.caption("No PDF handy?")
        if st.button("✨ Try a sample paper", use_container_width=True) and load_sample():
            st.rerun()

    info = st.session_state.doc_info
    if info:
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Files", info["files"])
        c2.metric("Pages", info["pages"])
        c3.metric("Chunks", info["chunks"])
        extras = []
        if info.get("figures"):
            extras.append(f"🖼️ {info['figures']} page(s) of figures described")
        if info.get("scanned"):
            extras.append(f"📷 {info['scanned']} scanned page(s) read")
        for line in extras:
            st.caption(line)
        for name in info["names"]:
            st.caption(f"• {name}")

    st.divider()
    with st.expander("⚙️ Settings"):
        top_k = st.slider("Chunks to retrieve", 1, 10, 4,
                          help="How many of the most similar chunks are sent to the model.")
    if st.button("🗑️ Clear chat", use_container_width=True):
        reset_chat()
        st.rerun()
    st.caption(f"[View source on GitHub]({GITHUB_URL})")

# ---------------- Header ----------------
st.markdown(
    """
<div class="hero">
  <h1>📄 DocQA</h1>
  <p>Ask questions about your PDFs. Every answer comes from your documents, with citations you can check.</p>
  <span class="badge">🔎 Retrieval-Augmented Generation</span>
  <span class="badge">✨ Google Gemini</span>
  <span class="badge">📌 Page-level citations</span>
  <span class="badge">🖼️ Reads figures &amp; scanned pages</span>
  <span class="badge">🛡️ Says "I don't know" instead of guessing</span>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------- Empty state ----------------
if not st.session_state.store:
    cols = st.columns(3)
    steps = [
        ("Upload", "Add one or more PDFs from the sidebar, or try the sample paper."),
        ("Ask", "Ask anything in plain English. The most relevant passages are found for you."),
        ("Verify", "Every answer cites its sources. Open them to see the exact page and text."),
    ]
    for col, (i, (title, text)) in zip(cols, enumerate(steps, start=1)):
        col.markdown(f'<div class="step"><div class="num">{i}</div><h4>{title}</h4><p>{text}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    _, mid, _ = st.columns([1, 1.2, 1])
    if mid.button("✨ Try it with a sample paper", type="primary", use_container_width=True):
        if load_sample():
            st.rerun()
    st.markdown('<div class="footer">Sample: "Attention Is All You Need" (Vaswani et al., 2017)</div>',
                unsafe_allow_html=True)
    st.stop()

# ---------------- Chat ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📄"):
        st.markdown(msg["content"])
        render_sources(msg.get("sources"))

asked = sum(m["role"] == "user" for m in st.session_state.messages)
if asked >= MAX_QUESTIONS_PER_SESSION:
    st.warning(f"This demo allows {MAX_QUESTIONS_PER_SESSION} questions per session. "
               f"Clone the [repo]({GITHUB_URL}) to run it with your own API key.")
    st.stop()

# Suggested questions before the first message.
if not st.session_state.messages:
    st.markdown("##### 💡 Try asking")
    suggestions = SAMPLE["questions"] if st.session_state.source == "sample" else GENERIC_QUESTIONS
    cols = st.columns(2)
    for i, q in enumerate(suggestions):
        if cols[i % 2].button(q, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()

typed = st.chat_input("Ask a question about your documents...")
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="📄"):
        with st.spinner("Searching your documents..."):
            try:
                ans = answer_question(st.session_state.store, question, top_k=top_k)
                content = ans.text
                numbers = cited_numbers(ans.text, len(ans.retrieved))
                sources = [
                    {"n": n, "source": ans.retrieved[n - 1].chunk.source,
                     "page": ans.retrieved[n - 1].chunk.page_number,
                     "kind": getattr(ans.retrieved[n - 1].chunk, "kind", "text"),
                     "score": ans.retrieved[n - 1].score, "text": ans.retrieved[n - 1].chunk.text}
                    for n in numbers
                ]
            except Exception as e:
                content, sources = friendly_error(e), []
        st.markdown(content)
        render_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": content, "sources": sources})
