# Production-Grade RAG System

A retrieval-augmented generation (RAG) system built to demonstrate real
engineering depth — not just "LangChain + a PDF". Covers ingestion, hybrid
retrieval (BM25 + vector), reranking, citation-aware generation, and an
evaluation harness.

## Why this exists

Most RAG portfolio projects stop at "embed chunks → cosine similarity → ask
LLM". This one goes further, because that's what separates a junior
candidate from someone who understands production RAG:

- **Hybrid retrieval** (keyword + semantic) instead of vector-only search
- **Reranking** to fix the common problem of relevant-looking-but-wrong chunks
- **Citations** in every answer, tied back to source chunks
- **Evaluation harness** with faithfulness/relevance scoring, not just vibes
- **A working API + UI**, not just a notebook

## Architecture

```
   ┌─────────────┐
   │  Documents  │  (PDF, MD, TXT, HTML)
   └──────┬──────┘
          │ ingestion.py — parse + semantic chunking
          ▼
   ┌─────────────┐
   │  Chunks +   │
   │  Metadata   │
   └──────┬──────┘
          │ embeddings.py — sentence-transformers
          ▼
   ┌─────────────┐        ┌──────────────┐
   │ Vector Store│        │  BM25 Index  │
   │   (FAISS)   │        │  (keyword)   │
   └──────┬──────┘        └───────┬──────┘
          │                       │
          └───────────┬───────────┘
                       ▼
              retriever.py — hybrid merge + rerank
                       ▼
              generation.py — LLM answer + citations
                       ▼
                 FastAPI (app/main.py)
                       ▼
              Streamlit UI (frontend/streamlit_app.py)
```

## Quickstart

Use Python 3.11. The pinned dependencies do not support Python 3.14.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up your API key
cp .env.example .env
# edit .env and add the API key for your selected provider

# 3. Add your documents
# Drop .pdf, .md, or .txt files into data/sample/

# 4. Build the index
python scripts/ingest.py

# 5. Run the API
uvicorn app.main:app --reload --port 8000

# 6. (Optional) Run the UI
streamlit run frontend/streamlit_app.py
```

Then visit `http://localhost:8000/docs` for the interactive API,
or the Streamlit URL it prints for the chat UI.

## Evaluate it

```bash
python scripts/evaluate.py
```

This runs a small Q&A eval set (edit `scripts/evaluate.py` to add your own
questions + expected answers) and reports faithfulness and answer-relevance
scores using an LLM-as-judge approach. Log this in your README/portfolio —
recruiters notice when you can *quantify* how well your system performs,
not just show a demo.

## Deploying it for real users

This scaffold is designed to be
deployed on Render/Railway (backend) + Streamlit Community Cloud or Vercel
(frontend) with minimal changes. Swap FAISS for a hosted vector DB
(Pinecone/Qdrant Cloud) once you have real concurrent users.

## Project structure

```
app/
  main.py          FastAPI app + endpoints
  config.py        Settings (env vars, model names)
  ingestion.py      Document loading + chunking
  embeddings.py     Embedding model wrapper
  vectorstore.py    FAISS index build/load/search
  retriever.py      Hybrid (BM25 + vector) retrieval + rerank
  generation.py     LLM call with citation-aware prompting
  schemas.py        Pydantic request/response models
scripts/
  ingest.py         CLI: build the index from data/sample/
  evaluate.py       CLI: run eval harness, print scores
frontend/
  streamlit_app.py  Minimal chat UI
tests/
  test_retriever.py Basic retrieval sanity tests
```

## Future improvements

- Docker deployment
- Hosted vector DB
- Auth

## Sample data
Download these papers into data/sample/ before running ingestion:
- REALM: https://arxiv.org/abs/2002.08909
- Ragas: https://arxiv.org/abs/2309.15217
- RAG Survey: https://arxiv.org/abs/2312.10997

## Evaluation

Run the retrieval ablation study and the LLM-as-judge evaluation harness:

```bash
python scripts/ablation.py
python scripts/evaluate.py
```

`scripts/ablation.py` prints recall@1/3/5 and MRR for each retrieval mode
(vector, bm25, hybrid, hybrid_rerank) and writes `results/ablation.json`
and `results/ablation.md`.

### Retrieval results (n=28)

| Mode | recall@1 | recall@3 | recall@5 | MRR |
|------|----------|----------|----------|-----|
| vector | 0.571 | 0.714 | 0.857 | 0.665 |
| bm25 | 0.679 | 0.893 | 0.964 | 0.790 |
| hybrid | 0.679 | 0.964 | 0.964 | 0.792 |
| hybrid_rerank | 0.750 | 0.964 | 1.000 | 0.860 |

Vector-only search misses exact terms, with recall@1 of just 57.1%. Adding BM25
and Cross-Encoder reranking raises recall@1 to 75.0% and reaches 100% recall@5.
MRR improves by about 29% (0.665 to 0.860), providing quantitative evidence
for why two-stage hybrid retrieval is necessary.

Faithfulness: —/5 Relevance: —/5 Refusal accuracy: —
