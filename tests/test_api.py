import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ingestion import Chunk


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(main, "_vector_store", None)
    monkeypatch.setattr(main, "_retriever", None)
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_returns_ok_and_index_counts(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "index_loaded": False,
        "num_chunks": 0,
        "num_documents": 0,
    }


def test_upload_adds_chunks_and_refreshes_index(client, monkeypatch):
    existing_chunk = Chunk(
        id="existing",
        text="Existing technical content.",
        source="existing.txt",
    )

    class InMemoryVectorStore:
        def __init__(self):
            self.chunks = [existing_chunk]
            self.index = object()

        def add_chunks(self, chunks):
            self.chunks.extend(chunks)

    class InMemoryRetriever:
        def __init__(self, vector_store):
            self.vector_store = vector_store
            self.updated = False

        def update_index(self):
            self.updated = True

    vector_store = InMemoryVectorStore()
    retriever = InMemoryRetriever(vector_store)
    monkeypatch.setattr(main, "_vector_store", vector_store)
    monkeypatch.setattr(main, "_retriever", retriever)

    response = client.post(
        "/upload",
        files={
            "file": (
                "new-notes.txt",
                b"New technical notes for the live index.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "filename": "new-notes.txt",
        "chunks_added": 1,
    }
    assert len(vector_store.chunks) == 2
    assert retriever.updated
    assert client.get("/health").json()["num_chunks"] == 2
    assert client.get("/health").json()["num_documents"] == 2


def test_query_returns_answer_and_source_structure(client, monkeypatch):
    chunk = Chunk(
        id="realm",
        text="REALM uses retrieval-augmented pre-training.",
        source="realm.txt",
        metadata={"chunk_index": 0},
    )

    class InMemoryRetriever:
        def retrieve_with_debug(self, query, top_k=None, mode="hybrid_rerank"):
            return [chunk], {chunk.id: 0.5}

    monkeypatch.setattr(main, "_retriever", InMemoryRetriever())
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question, chunks: {
            "answer": "REALM uses retrieval-augmented pre-training. [1]",
            "sources": [
                {"index": 1, "source": "realm.txt", "text": chunk.text[:300]}
            ],
        },
    )
    monkeypatch.setattr(main.settings, "min_rerank_score", -2.0)

    response = client.post("/query", json={"question": "What is REALM?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "REALM uses retrieval-augmented pre-training. [1]",
        "sources": [
            {"index": 1, "source": "realm.txt", "text": chunk.text}
        ],
    }


@pytest.mark.parametrize("helpful", [True, False])
def test_feedback_logs_both_rating_values(client, tmp_path, helpful):
    response = client.post(
        "/feedback",
        json={
            "question": "Was this useful?",
            "answer": "Example answer.",
            "helpful": helpful,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"status": "recorded"}
    entries = [
        json.loads(line)
        for line in (tmp_path / "feedback.log").read_text(encoding="utf-8").splitlines()
    ]
    assert entries == [
        {
            "question": "Was this useful?",
            "answer": "Example answer.",
            "helpful": helpful,
        }
    ]
