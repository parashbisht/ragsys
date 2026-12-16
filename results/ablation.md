# Ablation Results

| Mode | n | recall@1 | recall@3 | recall@5 | MRR |
|------|---|----------|----------|----------|-----|
| vector | 28 | 0.571 | 0.714 | 0.857 | 0.665 |
| bm25 | 28 | 0.679 | 0.893 | 0.964 | 0.790 |
| hybrid | 28 | 0.571 | 0.964 | 0.964 | 0.756 |
| hybrid_rerank | 28 | 0.750 | 0.964 | 1.000 | 0.860 |

A hit means a retrieved chunk comes from `relevant_source` and contains at least one `relevant_keyword` (case-insensitive).
