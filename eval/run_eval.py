"""Step 6: Evaluate the RAG pipeline and compare chunk sizes.

Metrics (per configuration):
  - Retrieval hit rate: did any retrieved chunk come from a page that contains the answer?
  - Answer accuracy:    does the answer contain an expected keyword?
  - Citation accuracy:  did the answer cite a chunk from a correct page?
  - Refusal accuracy:   for questions the document can't answer, did it say "not found"?

Run from the project root:
    python -m eval.run_eval
"""

import json
import re
import time
import urllib.request
from pathlib import Path

from src.chunker import chunk_pages
from src.generator import NOT_FOUND, answer_question
from src.loader import load_pdf
from src.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS_JSON = ROOT / "eval" / "results.json"
RESULTS_MD = ROOT / "eval" / "results.md"
CACHE = ROOT / "data" / "eval_cache"  # git-ignored: saved embeddings + finished answers, for resuming

# (chunk_size, overlap): overlap is ~20% of chunk size in each case.
CONFIGS = [(400, 80), (800, 150), (1200, 250)]
TOP_K = 4
PAUSE_SECONDS = 4  # stay under the free-tier requests-per-minute limit


def get_document(doc: dict) -> Path:
    """Download the test PDF once (PDFs are git-ignored, so it isn't committed)."""
    path = ROOT / doc["file"]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"Downloading {doc['url']} ...")
        try:
            urllib.request.urlretrieve(doc["url"], path)
        except Exception as e:
            raise SystemExit(
                f"Download failed ({e}).\nDownload it manually instead:\n"
                f"  curl -L -o {doc['file']} {doc['url']}"
            )
    return path


def contains_any(text: str, keywords: list[str]) -> bool:
    """Case-insensitive whole-word match, so "8" doesn't match "28.4"."""
    text = text.lower()
    return any(re.search(rf"(?<![\w.]){re.escape(k.lower())}(?![\w]|\.\d)", text) for k in keywords)


def is_refusal(text: str) -> bool:
    return NOT_FOUND.lower() in text.lower() or "couldn't find" in text.lower()


def get_store(pages, chunk_size: int, overlap: int) -> VectorStore:
    """Embed the chunks once per configuration and reuse the saved vectors on reruns."""
    folder = CACHE / f"store_{chunk_size}_{overlap}"
    if (folder / "vectors.npy").exists():
        return VectorStore.load(folder)
    store = VectorStore.from_chunks(chunk_pages(pages, chunk_size, overlap))
    store.save(folder)
    return store


def evaluate(store: VectorStore, questions: list[dict], progress_file: Path) -> dict:
    """Ask every question. Finished rows are saved after each one, so a crash can resume."""
    done = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    rows = []
    for i, item in enumerate(questions, start=1):
        if item["q"] in done:
            rows.append(done[item["q"]])
            print(f"  [{i:2}/{len(questions)}] (saved) {item['q'][:62]}")
            continue
        ans = answer_question(store, item["q"], top_k=TOP_K)
        refused = is_refusal(ans.text)
        row = {"q": item["q"], "answerable": item["answerable"], "answer": ans.text, "refused": refused}

        if item["answerable"]:
            pages = set(item["expected_pages"])
            row["retrieval_hit"] = any(r.chunk.page_number in pages for r in ans.retrieved)
            row["correct"] = not refused and contains_any(ans.text, item["expected_any"])
            row["citation_ok"] = any(s.chunk.page_number in pages for s in ans.sources)
        else:
            row["correct"] = refused

        mark = "✓" if row["correct"] else "✗"
        print(f"  [{i:2}/{len(questions)}] {mark} {item['q'][:70]}")
        rows.append(row)
        done[item["q"]] = row
        progress_file.write_text(json.dumps(done, indent=2, ensure_ascii=False))
        time.sleep(PAUSE_SECONDS)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else 0.0
    return {
        "retrieval_hit_rate": pct([r["retrieval_hit"] for r in answerable]),
        "answer_accuracy": pct([r["correct"] for r in answerable]),
        "citation_accuracy": pct([r["citation_ok"] for r in answerable]),
        "refusal_accuracy": pct([r["correct"] for r in unanswerable]),
        "rows": rows,
    }


def write_markdown(doc: dict, results: list[dict], n_ans: int, n_unans: int) -> None:
    lines = [
        "# Evaluation results",
        "",
        f"Document: [{doc['name']}]({doc['url']}) · {n_ans} answerable + {n_unans} unanswerable questions · top_k = {TOP_K}",
        "",
        "| Chunk size (overlap) | Chunks | Retrieval hit rate | Answer accuracy | Citation accuracy | Refusal accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['chunk_size']} ({r['overlap']}) | {r['n_chunks']} | {r['retrieval_hit_rate']}% | "
            f"{r['answer_accuracy']}% | {r['citation_accuracy']}% | {r['refusal_accuracy']}% |"
        )
    lines += ["", "## Failed questions", ""]
    for r in results:
        failed = [row for row in r["rows"] if not row["correct"]]
        lines.append(f"**Chunk size {r['chunk_size']}:** " + ("none" if not failed else ""))
        for row in failed:
            lines.append(f"- {row['q']} → _{row['answer'][:200].replace(chr(10), ' ')}_")
        lines.append("")
    RESULTS_MD.write_text("\n".join(lines))


def main() -> None:
    spec = json.loads(QUESTIONS.read_text())
    doc, questions = spec["document"], spec["questions"]
    pages = load_pdf(str(get_document(doc)))

    results = []
    for chunk_size, overlap in CONFIGS:
        store = get_store(pages, chunk_size, overlap)
        print(f"\nChunk size {chunk_size}, overlap {overlap}: {len(store.chunks)} chunks")
        res = evaluate(store, questions, CACHE / f"answers_{chunk_size}_{overlap}.json")
        res.update(chunk_size=chunk_size, overlap=overlap, n_chunks=len(store.chunks))
        results.append(res)
        print(f"  → retrieval {res['retrieval_hit_rate']}% · answers {res['answer_accuracy']}% · "
              f"citations {res['citation_accuracy']}% · refusals {res['refusal_accuracy']}%")

    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    n_ans = sum(q["answerable"] for q in questions)
    write_markdown(doc, results, n_ans, len(questions) - n_ans)
    print(f"\nSaved {RESULTS_MD.relative_to(ROOT)} and {RESULTS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
