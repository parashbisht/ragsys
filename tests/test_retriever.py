"""
Basic sanity tests. Run with: pytest tests/

These aren't exhaustive — they check that the pipeline's core pieces
(chunking, retrieval ranking) behave sensibly, which is enough to catch
regressions as you extend the project.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion import chunk_text
from app.retriever import HybridRetriever


def test_chunking_produces_nonempty_chunks():
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three." * 20
    chunks = chunk_text(text, source="test.txt", target_chars=200, overlap_chars=50)
    assert len(chunks) > 1
    assert all(c.text.strip() for c in chunks)


def test_chunking_preserves_content():
    text = "Unique marker ABC123 appears here.\n\nAnd some more text follows after it."
    chunks = chunk_text(text, source="test.txt")
    combined = " ".join(c.text for c in chunks)
    assert "ABC123" in combined


def test_hybrid_retriever_ranks_relevant_chunk_higher(monkeypatch):
    from app.ingestion import Chunk
    from app import retriever as retriever_module

    chunks = [
        Chunk(id="1", text="The capital of France is Paris.", source="a.txt"),
        Chunk(id="2", text="Bananas are a good source of potassium.", source="b.txt"),
        Chunk(id="3", text="Paris is known for the Eiffel Tower.", source="c.txt"),
    ]

    class InMemoryVectorStore:
        def __init__(self):
            self.chunks = chunks

        def search(self, query_vector, top_k):
            return [(chunk, 1.0) for chunk in chunks[:top_k]]

    monkeypatch.setattr(retriever_module, "embed_query", lambda query: [0.0])
    store = InMemoryVectorStore()
    retriever = HybridRetriever(store)
    results = retriever.retrieve("What is the capital of France?", top_k=3)

    assert len(results) > 0
    # The banana chunk should not be the top result for a France question.
    assert results[0].text != "Bananas are a good source of potassium."


def test_off_topic_query_with_low_rerank_score_returns_refusal(monkeypatch):
    from app import main
    from app.ingestion import Chunk
    from app.schemas import QueryRequest

    technical_chunk = Chunk(
        id="technical-1",
        text="REALM uses retrieval-augmented language model pre-training.",
        source="realm.txt",
    )

    class LowConfidenceRetriever:
        def retrieve_with_debug(self, query, top_k=None, mode="hybrid_rerank"):
            return [technical_chunk], {technical_chunk.id: -3.0}

    monkeypatch.setattr(main, "_retriever", LowConfidenceRetriever())
    monkeypatch.setattr(main.settings, "min_rerank_score", -2.0)

    def fail_if_generated(query, chunks):
        raise AssertionError("Gemini must not be called for low-confidence retrieval")

    monkeypatch.setattr(main, "generate_answer", fail_if_generated)

    response = main.query(
        QueryRequest(question="How do I make chocolate chip cookies?")
    )

    assert response.answer == main.LOW_CONFIDENCE_ANSWER
    assert response.sources == []
