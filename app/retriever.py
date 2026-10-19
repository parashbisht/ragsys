"""
Hybrid retrieval: combine BM25 (keyword) and vector (semantic) search,
then rerank the merged candidate pool with a cross-encoder.

Why hybrid: pure vector search misses exact keyword/ID/acronym matches
(e.g. "error code E204" or a product SKU) that BM25 catches trivially.
Pure BM25 misses paraphrases and synonyms that vector search catches.
Combining both and reranking the union is the standard production
pattern — this is usually the single biggest quality jump over a
vector-only RAG demo.
"""
from functools import lru_cache
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.config import settings
from app.embeddings import embed_query
from app.ingestion import Chunk
from app.vectorstore import VectorStore


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.rerank_model)


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.chunks: List[Chunk] = vector_store.chunks
        self._bm25 = self._build_bm25(self.chunks)

    @staticmethod
    def _build_bm25(chunks: List[Chunk]) -> BM25Okapi:
        tokenized = [c.text.lower().split() for c in chunks]
        return BM25Okapi(tokenized)

    def _bm25_scores(self, query: str) -> np.ndarray:
        tokenized_query = query.lower().split()
        scores = np.array(self._bm25.get_scores(tokenized_query))
        # normalize to [0, 1] so it's comparable with cosine similarity
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores

    def retrieve(
        self, query: str, top_k: int | None = None, mode: str = "hybrid_rerank"
    ) -> List[Chunk]:
        valid_modes = {"vector", "bm25", "hybrid", "hybrid_rerank"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown retrieval mode: {mode}. Must be one of {valid_modes}")

        # --- Vector search (candidates) ---
        query_vec = embed_query(query)
        vector_results = self.vector_store.search(query_vec, top_k=settings.top_k_retrieve)

        # Map chunk id -> integer index for O(1) lookups
        chunk_id_to_idx = {c.id: i for i, c in enumerate(self.chunks)}

        if mode == "vector":
            return [c for c, _ in vector_results][:top_k] if top_k else [c for c, _ in vector_results]

        # --- BM25 search (candidates) ---
        bm25_scores_all = self._bm25_scores(query)
        top_bm25_idx = np.argsort(bm25_scores_all)[::-1][: settings.top_k_retrieve]

        if mode == "bm25":
            return [self.chunks[int(i)] for i in top_bm25_idx][:top_k] if top_k else [self.chunks[int(i)] for i in top_bm25_idx]

        # --- Hybrid: fuse scores (weighted sum) using integer indices ---
        vector_scores: dict[int, float] = {}
        for c, score in vector_results:
            idx = chunk_id_to_idx.get(c.id)
            if idx is not None:
                vector_scores[idx] = score

        alpha = settings.hybrid_alpha
        candidate_indices = set(vector_scores.keys()) | set(int(i) for i in top_bm25_idx)
        fused: List[tuple[int, float]] = []
        for idx in candidate_indices:
            v_score = vector_scores.get(idx, 0.0)
            b_score = float(bm25_scores_all[idx])
            fused_score = alpha * v_score + (1 - alpha) * b_score
            fused.append((idx, fused_score))

        fused.sort(key=lambda x: x[1], reverse=True)
        top_candidate_indices = [idx for idx, _ in fused[: settings.top_k_retrieve]]
        candidate_chunks = [self.chunks[idx] for idx in top_candidate_indices]

        if mode == "hybrid":
            final_n = top_k if top_k is not None else settings.top_k_final
            return candidate_chunks[:final_n]

        # mode == "hybrid_rerank": rerank with cross-encoder
        return self._rerank(query, candidate_chunks, top_k if top_k is not None else settings.top_k_final)

    def _rerank(self, query: str, chunks: List[Chunk], top_k: int) -> List[Chunk]:
        if not chunks:
            return []
        reranker = _get_reranker()
        pairs = [[query, c.text] for c in chunks]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in ranked[:top_k]]
