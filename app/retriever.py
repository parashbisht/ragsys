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


def _rrf_fusion(
    vector_indices: List[int], bm25_indices: List[int], k: int = 60
) -> List[tuple[int, float]]:
    vector_ranks = {
        index: rank for rank, index in enumerate(vector_indices, start=1)
    }
    bm25_ranks = {
        index: rank for rank, index in enumerate(bm25_indices, start=1)
    }
    candidate_indices = dict.fromkeys([*vector_indices, *bm25_indices])
    scores = []
    for index in candidate_indices:
        score = 0.0
        if index in vector_ranks:
            score += 1 / (k + vector_ranks[index])
        if index in bm25_ranks:
            score += 1 / (k + bm25_ranks[index])
        scores.append((index, score))
    return sorted(scores, key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.chunks: List[Chunk] = vector_store.chunks
        self._bm25 = self._build_bm25(self.chunks)

    @staticmethod
    def _build_bm25(chunks: List[Chunk]) -> BM25Okapi:
        tokenized = [c.text.lower().split() for c in chunks]
        return BM25Okapi(tokenized)

    def update_index(self) -> None:
        self.chunks = self.vector_store.chunks
        self._bm25 = self._build_bm25(self.vector_store.chunks)

    def _bm25_scores(self, query: str) -> np.ndarray:
        tokenized_query = query.lower().split()
        return np.array(self._bm25.get_scores(tokenized_query))

    def retrieve(
        self, query: str, top_k: int | None = None, mode: str = "hybrid_rerank"
    ) -> List[Chunk]:
        chunks, _ = self._retrieve(query, top_k, mode)
        return chunks

    def retrieve_with_debug(
        self, query: str, top_k: int | None = None, mode: str = "hybrid_rerank"
    ) -> tuple[List[Chunk], dict[str, float]]:
        return self._retrieve(query, top_k, mode)

    def _retrieve(
        self, query: str, top_k: int | None, mode: str
    ) -> tuple[List[Chunk], dict[str, float]]:
        valid_modes = {"vector", "bm25", "hybrid", "hybrid_rerank"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown retrieval mode: {mode}. Must be one of {valid_modes}")

        # --- Vector search (candidates) ---
        query_vec = embed_query(query)
        vector_results = self.vector_store.search(query_vec, top_k=settings.top_k_retrieve)

        # Map chunk id -> integer index for O(1) lookups
        chunk_id_to_idx = {c.id: i for i, c in enumerate(self.chunks)}

        if mode == "vector":
            chunks = [c for c, _ in vector_results]
            return (chunks[:top_k] if top_k else chunks), {}

        # --- BM25 search (candidates) ---
        bm25_scores_all = self._bm25_scores(query)
        top_bm25_idx = np.argsort(bm25_scores_all)[::-1][: settings.top_k_retrieve]

        if mode == "bm25":
            chunks = [self.chunks[int(i)] for i in top_bm25_idx]
            return (chunks[:top_k] if top_k else chunks), {}

        vector_indices = [
            chunk_id_to_idx[c.id]
            for c, _ in vector_results
            if c.id in chunk_id_to_idx
        ]
        bm25_indices = [int(index) for index in top_bm25_idx]
        fused = _rrf_fusion(vector_indices, bm25_indices)
        top_candidate_indices = [idx for idx, _ in fused[: settings.top_k_retrieve]]
        candidate_chunks = [self.chunks[idx] for idx in top_candidate_indices]

        if mode == "hybrid":
            final_n = top_k if top_k is not None else settings.top_k_final
            return candidate_chunks[:final_n], {}

        # mode == "hybrid_rerank": rerank with cross-encoder
        final_n = top_k if top_k is not None else settings.top_k_final
        ranked = self._rerank(query, candidate_chunks, final_n)
        return (
            [chunk for chunk, _ in ranked],
            {chunk.id: float(score) for chunk, score in ranked},
        )

    def _rerank(
        self, query: str, chunks: List[Chunk], top_k: int
    ) -> List[tuple[Chunk, float]]:
        if not chunks:
            return []
        reranker = _get_reranker()
        pairs = [[query, c.text] for c in chunks]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k]]
