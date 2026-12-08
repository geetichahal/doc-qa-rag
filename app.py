"""Streamlit web app for the Document Q&A Assistant.

Designed as a document reader, not a chat app:
  - left: the PDF page itself, rendered like a viewer
  - right: questions and answers; clicking a citation jumps the viewer to
    that page with the cited passage highlighted in yellow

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
import streamlit as st
from pypdf import PdfReader

from src.chunker import chunk_pages
from src.embeddings import is_daily_quota_error
from src.generator import answer_question, cited_numbers
from src.highlight import page_count, render_page
from src.loader import load_pdf
from src.vector_store import VectorStore

st.set_page_config(page_title="DocQA · Read and ask", page_icon="📄", layout="wide",
                   initial_sidebar_state="collapsed")

# The free tier allows 1,000 embeddings per day; 10 pages is ~100 chunks.
MAX_PAGES = 10
MAX_QUESTIONS_PER_SESSION = 15
GITHUB_URL = "https://github.com/geetichahal/doc-qa-rag"
ASSETS = Path(__file__).resolve().parent / "assets"
SAMPLE = {
    "name": "Attention Is All You Need.pdf",
    "url": "https://arxiv.org/pdf/1706.03762v7",
    "questions": ["How many attention heads does the base model use?",
                  "Why are the dot products scaled by 1/sqrt(d_k)?",
                  "What hardware was used and how long did training take?",
                  "How many parameters does BERT have?"],
}
GENERIC_QUESTIONS = ["Summarize the main points of this document", "What are the key conclusions?",
                     "What methods or approaches are described?", "What do the figures show?"]


# ---------------- API key (Streamlit Cloud secrets or local .env) ----------------
def key_from_secrets() -> str | None:
    try:
        secrets = dict(st.secrets)
    except Exception:
        return None
    for name in ("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY"):
        if secrets.get(name):
            return str(secrets[name]).strip()
    for section in secrets.values():
        if hasattr(section, "get"):
            for name in ("GEMINI_API_KEY", "api_key", "gemini_api_key"):
                if section.get(name):
                    return str(section[name]).strip()
    return None


if not os.environ.get("GEMINI_API_KEY") and (key := key_from_secrets()):
    os.environ["GEMINI_API_KEY"] = key
if not os.environ.get("GEMINI_API_KEY") and not Path(__file__).with_name(".env").exists():
    st.error('**Gemini API key not found.** On Streamlit Cloud: ⋮ → **Settings** → **Secrets**, add '
             '`GEMINI_API_KEY = "your-key"`, **Save**, then **Reboot app**.')

# ---------------- Styling: a document viewer ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {--desk:#E9ECF0; --bar:#1F2328; --ink:#1F2328; --muted:#636C76; --line:#D8DEE4; --blue:#2B4ACB; --hl:#FFD60A;}
html, body, [class*="css"] {font-family: 'Inter', system-ui, sans-serif;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.block-container {padding-top: 3.4rem; max-width: 1360px;}
.toolbar {background: var(--bar); color: #E6EDF3; border-radius: 10px; padding: .65rem 1rem; display: flex;
  align-items: center; gap: 1rem; margin-bottom: .9rem;}
.toolbar .logo {font-weight: 700; letter-spacing: -.01em; font-size: 1.05rem;}
.toolbar .logo span {background: var(--hl); color: var(--bar); padding: 0 .25rem; border-radius: 3px; margin-left: 1px;}
.toolbar .file {color: #9BA6B2; font-size: .86rem; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.toolbar .file b {color: #E6EDF3; font-weight: 500;}
.toolbar .meta {color: #9BA6B2; font-size: .8rem;}
[data-testid="stImage"] img {background: white; box-shadow: 0 1px 3px rgba(0,0,0,.14), 0 10px 28px rgba(0,0,0,.10);
  border-radius: 2px;}
.viewer-note {font-size: .8rem; color: var(--muted); margin: .45rem 0 0 0;}
.viewer-note mark {background: rgba(255, 214, 10, .55); padding: 0 .2rem; border-radius: 2px;}
.panel-title {font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600; margin: .2rem 0 .5rem 0;}
.qa {background: white; border: 1px solid var(--line); border-radius: 10px; padding: .85rem 1rem .6rem 1rem; margin-bottom: .55rem;}
.qa .q {font-weight: 600; color: var(--ink); margin-bottom: .45rem;}
.qa .a {color: #2D333B; line-height: 1.55; font-size: .95rem;}
.qa .a .cite {background: rgba(255, 214, 10, .45); border-radius: 3px; padding: 0 .2rem; font-weight: 600; font-size: .82rem;}
.qa.notfound .a {color: var(--muted); font-style: italic;}
.empty-desk {display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
  min-height: 52vh; background: white; border: 2px dashed var(--line); border-radius: 12px; padding: 2rem;}
.empty-desk h2 {font-size: 1.5rem; margin: .4rem 0 .3rem 0; color: var(--ink);}
.empty-desk p {color: var(--muted); max-width: 30rem; margin: 0 auto 1rem auto;}
.footer {text-align: center; color: var(--muted); font-size: .78rem; margin-top: 1.6rem;}
.footer a {color: var(--muted);}
</style>
""", unsafe_allow_html=True)

esc = html.escape
for key, default in {"store": None, "docs": {}, "source": None, "indexed_key": None, "messages": [],
                     "view": None, "uploader_round": 0}.items():
    st.session_state.setdefault(key, default)


# ---------------- Indexing ----------------
def friendly_error(e: Exception) -> str:
    if is_daily_quota_error(e):
        return ("This demo has reached today's free Gemini API limit. Please try again tomorrow, "
                f"or [run it locally]({GITHUB_URL}) with your own free API key.")
    if "429" in str(e):
        return "Too many requests right now. Please wait a minute and try again."
    if isinstance(e, ValueError):
        return str(e)
    return f"Something went wrong: {e}"


def build_store(files: list[tuple[str, bytes]], read_visuals: bool, progress) -> VectorStore:
    total = sum(len(PdfReader(io.BytesIO(data)).pages) for _, data in files)
    if total > MAX_PAGES:  # check before any API calls
        raise ValueError(f"The PDFs have {total} pages; this demo allows up to {MAX_PAGES}.")
    pages = []
    for name, data in files:
        pages += load_pdf(io.BytesIO(data), source_name=name, read_visuals=read_visuals, on_progress=progress)
    return VectorStore.from_chunks(chunk_pages(pages))


@st.cache_resource(show_spinner=False)
def sample_document() -> tuple[VectorStore, bytes]:
    """The sample paper, shared by all visitors. Its embeddings ship in assets/ (verified by a hash
    of the chunk texts), so loading it costs no API calls."""
    data = requests.get(SAMPLE["url"], timeout=30).content
    chunks = chunk_pages(load_pdf(io.BytesIO(data), source_name=SAMPLE["name"]))
    meta = json.loads((ASSETS / "sample_meta.json").read_text())
    digest = hashlib.sha256("\x00".join(c.text for c in chunks).encode()).hexdigest()
    if digest == meta["chunk_text_sha256"]:
        return VectorStore(chunks, np.load(ASSETS / "sample_vectors.npy")), data
    return VectorStore.from_chunks(chunks), data


def open_documents(store: VectorStore, docs: dict[str, bytes], source: str, key: str | None = None) -> None:
    first = next(iter(docs))
    st.session_state.update(store=store, docs=docs, source=source, indexed_key=key, messages=[],
                            view={"doc": first, "page": 1, "passage": None, "label": None})


@st.cache_data(show_spinner=False, max_entries=64)
def rendered(doc_hash: str, page: int, passage: str | None, _data: bytes) -> tuple[bytes, bool]:
    """Cached page image. `_data` (leading underscore) isn't hashed; doc_hash identifies the file."""
    return render_page(_data, page, passage)


# ---------------- Toolbar ----------------
docs = st.session_state.docs
view = st.session_state.view
file_text = ("<b>" + esc(", ".join(docs)) + "</b>") if docs else "no document open"
meta = ""
if st.session_state.store:
    pages_total = sum(page_count(d) for d in docs.values())
    meta = f"{pages_total} pages · {len(st.session_state.store.chunks)} passages indexed"

bar, open_col = st.columns([5, 1], vertical_alignment="center")
bar.markdown(f'<div class="toolbar"><div class="logo">Doc<span>QA</span></div>'
             f'<div class="file">{file_text}</div><div class="meta">{meta}</div></div>', unsafe_allow_html=True)
with open_col.popover("📂 Open PDF", width="stretch"):
    read_visuals = st.toggle("Read images & scanned pages", value=True,
                             help="Gemini vision describes figures and reads scanned pages. Slower.")
    uploads = st.file_uploader(f"PDF files (up to {MAX_PAGES} pages in total)", type="pdf",
                               accept_multiple_files=True, key=f"uploader_{st.session_state.uploader_round}")
    if uploads:
        files = [(f.name, f.getvalue()) for f in uploads]
        key = hashlib.sha256(str(read_visuals).encode() + b"".join(n.encode() + d for n, d in files)).hexdigest()
        if key != st.session_state.indexed_key:
            bar_slot = st.empty()

            def progress(done, total, message):
                bar_slot.progress(done / total if total else 1.0, text=message)

            try:
                with st.spinner("Reading and indexing..."):
                    store = build_store(files, read_visuals, progress)
                open_documents(store, dict(files), "upload", key)
                st.rerun()
            except Exception as e:
                st.error(friendly_error(e))
    st.divider()
    if st.button("Use the sample paper instead", width="stretch"):
        with st.spinner("Loading the sample paper..."):
            store, data = sample_document()
        st.session_state.uploader_round += 1  # clear the uploader
        open_documents(store, {SAMPLE["name"]: data}, "sample")
        st.rerun()

# ---------------- Empty desk ----------------
if not st.session_state.store:
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown('<div class="empty-desk"><div style="font-size:2.6rem">📄</div><h2>Open a PDF to start reading</h2>'
                    '<p>Ask questions about it. Every answer cites the page it came from, and clicking a citation '
                    'shows you the exact passage, highlighted.</p></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.markdown('<p class="viewer-note" style="text-align:right;margin-top:.7rem">Use <b>📂 Open PDF</b> above, or</p>',
                    unsafe_allow_html=True)
        if c2.button("✨ Try the sample paper", type="primary"):
            with st.spinner("Loading the sample paper..."):
                try:
                    store, data = sample_document()
                    open_documents(store, {SAMPLE["name"]: data}, "sample")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load the sample paper: {e}")
    st.markdown(f'<div class="footer">DocQA · retrieval-augmented generation with Gemini · '
                f'<a href="{GITHUB_URL}">source on GitHub</a></div>', unsafe_allow_html=True)
    st.stop()


# ---------------- Asking ----------------
def ask(question: str) -> None:
    try:
        ans = answer_question(st.session_state.store, question)
        numbers = cited_numbers(ans.text, len(ans.retrieved))
        cites = [{"n": n, "doc": ans.retrieved[n - 1].chunk.source, "page": ans.retrieved[n - 1].chunk.page_number,
                  "text": ans.retrieved[n - 1].chunk.text, "kind": getattr(ans.retrieved[n - 1].chunk, "kind", "text")}
                 for n in numbers]
        msg = {"q": question, "a": ans.text, "cites": cites, "error": False}
    except Exception as e:
        msg = {"q": question, "a": friendly_error(e), "cites": [], "error": True}
    st.session_state.messages.append(msg)
    if msg["cites"]:
        show(msg["cites"][0])


def show(cite: dict) -> None:
    st.session_state.view = {"doc": cite["doc"], "page": cite["page"],
                             "passage": cite["text"] if cite["kind"] == "text" else None,
                             "label": f"[{cite['n']}] page {cite['page']}", "kind": cite["kind"]}


def answer_html(text: str) -> str:
    out = esc(text)
    for n in range(1, 11):
        out = out.replace(f"[{n}]", f'<span class="cite">[{n}]</span>')
    return out


# ---------------- Reader layout ----------------
viewer, panel = st.columns([1.25, 1], gap="large")

with viewer:
    doc_names = list(docs)
    view = st.session_state.view
    nav = st.columns([2.2, 0.6, 1.2, 0.6]) if len(doc_names) > 1 else st.columns([0.01, 0.6, 1.2, 0.6])
    if len(doc_names) > 1:
        chosen = nav[0].selectbox("Document", doc_names, index=doc_names.index(view["doc"]), label_visibility="collapsed")
        if chosen != view["doc"]:
            st.session_state.view = {"doc": chosen, "page": 1, "passage": None, "label": None}
            st.rerun()
    n_pages = page_count(docs[view["doc"]])
    if nav[1].button("◀", disabled=view["page"] <= 1, width="stretch"):
        st.session_state.view = {**view, "page": view["page"] - 1, "passage": None, "label": None}
        st.rerun()
    nav[2].markdown(f'<p style="text-align:center;margin:.45rem 0;color:#636C76;font-size:.9rem">'
                    f'page <b style="color:#1F2328">{view["page"]}</b> of {n_pages}</p>', unsafe_allow_html=True)
    if nav[3].button("▶", disabled=view["page"] >= n_pages, width="stretch"):
        st.session_state.view = {**view, "page": view["page"] + 1, "passage": None, "label": None}
        st.rerun()

    data = docs[view["doc"]]
    png, highlighted = rendered(hashlib.md5(data).hexdigest(), view["page"], view["passage"], data)
    st.image(png, width="stretch")
    if view.get("label"):
        if highlighted:
            note = f'Showing source <b>{esc(view["label"])}</b>: the cited passage is <mark>highlighted</mark>.'
        elif view.get("kind") == "figure":
            note = f'Showing source <b>{esc(view["label"])}</b>: this citation is a description of a figure on this page.'
        else:
            note = f'Showing source <b>{esc(view["label"])}</b> (the exact passage could not be located on the page).'
        st.markdown(f'<p class="viewer-note">{note}</p>', unsafe_allow_html=True)

with panel:
    st.markdown('<div class="panel-title">Ask this document</div>', unsafe_allow_html=True)
    asked_count = len(st.session_state.messages)
    limit = asked_count >= MAX_QUESTIONS_PER_SESSION
    with st.form("ask", clear_on_submit=True, border=False):
        q = st.text_input("Question", placeholder="Ask anything about the document…", label_visibility="collapsed",
                          disabled=limit)
        submitted = st.form_submit_button("Ask", type="primary", width="stretch", disabled=limit)
    if limit:
        st.caption(f"This demo allows {MAX_QUESTIONS_PER_SESSION} questions per session.")
    if submitted and q.strip():
        with st.spinner("Finding the relevant passages..."):
            ask(q.strip())
        st.rerun()

    if not st.session_state.messages:
        st.markdown('<div class="panel-title" style="margin-top:1rem">Try asking</div>', unsafe_allow_html=True)
        suggestions = SAMPLE["questions"] if st.session_state.source == "sample" else GENERIC_QUESTIONS
        for i, s in enumerate(suggestions):
            if st.button(s, key=f"sug_{i}", width="stretch"):
                with st.spinner("Finding the relevant passages..."):
                    ask(s)
                st.rerun()

    for i in reversed(range(len(st.session_state.messages))):
        m = st.session_state.messages[i]
        not_found = m["error"] or "couldn't find" in m["a"].lower()
        st.markdown(f'<div class="qa{" notfound" if not_found else ""}"><div class="q">{esc(m["q"])}</div>'
                    f'<div class="a">{answer_html(m["a"])}</div></div>', unsafe_allow_html=True)
        if m["cites"]:
            cols = st.columns(min(len(m["cites"]), 4))
            for j, c in enumerate(m["cites"]):
                icon = "🖼️ " if c["kind"] == "figure" else ""
                active = view.get("label") == f"[{c['n']}] page {c['page']}" and view["doc"] == c["doc"]
                if cols[j % len(cols)].button(f"{icon}[{c['n']}] p.{c['page']}", key=f"cite_{i}_{j}",
                                              type="primary" if active else "secondary", width="stretch"):
                    show(c)
                    st.rerun()

st.markdown(f'<div class="footer">DocQA · retrieval-augmented generation with Gemini · '
            f'<a href="{GITHUB_URL}">source on GitHub</a></div>', unsafe_allow_html=True)
