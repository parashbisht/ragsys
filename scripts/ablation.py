"""
Ablation study over retrieval modes.

Computes recall@1, recall@3, recall@5, and MRR for each of the four
retrieval modes (vector, bm25, hybrid, hybrid_rerank) over the answerable
questions in data/eval/eval_set.json.

A hit at rank r means: at least one of the top-r retrieved chunks comes
from relevant_source AND contains at least one relevant_keyword
(case-insensitive).

Writes results/ablation.json and results/ablation.md.

No LLM calls are made — this is purely a retrieval evaluation.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.retriever import HybridRetriever
from app.vectorstore import VectorStore

EVAL_SET_PATH = Path(__file__).resolve().parent.parent / "data" / "eval" / "eval_set.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
K_VALUES = [1, 3, 5]

SOURCE_MAP = {"REALM": "2002.08909v1.pdf", "Ragas": "2309.15217v2.pdf", "RAG Survey": "rag_test.pdf"}


def load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def is_hit(chunks, relevant_source: str, relevant_keywords: list[str]) -> bool:
    """Return True if any chunk matches source and contains a keyword."""
    if not relevant_source or not relevant_keywords:
        return False
    for c in chunks:
        if c.source != SOURCE_MAP.get(relevant_source, relevant_source):
            continue
        text_lower = c.text.lower()
        if any(kw.lower() in text_lower for kw in relevant_keywords):
            return True
    return False


def evaluate_mode(retriever: HybridRetriever, questions: list[dict], mode: str) -> dict:
    """Run retrieval with the given mode and compute recall@K + MRR."""
    metrics = {f"recall@{k}": 0.0 for k in K_VALUES}
    mrr_sum = 0.0
    n = 0

    for q in questions:
        if q.get("unanswerable", False):
            continue
        n += 1
        chunks = retriever.retrieve(q["question"], top_k=max(K_VALUES), mode=mode)

        # Find first hit rank
        first_hit_rank = None
        for rank, c in enumerate(chunks, start=1):
            if c.source == SOURCE_MAP.get(q["relevant_source"], q["relevant_source"]):
                text_lower = c.text.lower()
                if any(kw.lower() in text_lower for kw in q["relevant_keywords"]):
                    first_hit_rank = rank
                    break

        if first_hit_rank is not None:
            mrr_sum += 1.0 / first_hit_rank
            for k in K_VALUES:
                if first_hit_rank <= k:
                    metrics[f"recall@{k}"] += 1.0

    if n == 0:
        return {"mode": mode, "n": 0, **metrics, "mrr": 0.0}

    return {
        "mode": mode,
        "n": n,
        **{k: v / n for k, v in metrics.items()},
        "mrr": mrr_sum / n,
    }


def main() -> None:
    index_path = Path(settings.index_dir) / "faiss.index"
    if not index_path.exists():
        print("No index found. Run scripts/ingest.py first.")
        return

    eval_set = load_eval_set()
    answerable = [q for q in eval_set if not q.get("unanswerable", False)]

    store = VectorStore(settings.index_dir)
    store.load()
    retriever = HybridRetriever(store)

    results = []
    for mode in MODES:
        result = evaluate_mode(retriever, answerable, mode)
        results.append(result)
        print(
            f"{mode:16s} n={result['n']:3d} "
            + " ".join(f"r@{k}={result[f'recall@{k}']:.3f}" for k in K_VALUES)
            + f" MRR={result['mrr']:.3f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Write JSON
    json_path = RESULTS_DIR / "ablation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {json_path}")

    # Write Markdown table
    md_path = RESULTS_DIR / "ablation.md"
    lines = ["# Ablation Results", ""]
    lines.append("| Mode | n | recall@1 | recall@3 | recall@5 | MRR |")
    lines.append("|------|---|----------|----------|----------|-----|")
    for r in results:
        lines.append(
            f"| {r['mode']} | {r['n']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | "
            f"{r['recall@5']:.3f} | {r['mrr']:.3f} |"
        )
    lines.append("")
    lines.append(
        "A hit means a retrieved chunk comes from `relevant_source` and contains "
        "at least one `relevant_keyword` (case-insensitive)."
    )
    lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()