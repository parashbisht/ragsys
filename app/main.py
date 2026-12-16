"""
FastAPI app exposing the RAG pipeline.

Run with:
    uvicorn app.main:app --reload --port 8000

Then visit http://localhost:8000/docs for the interactive API.
"""
import logging
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import settings
from app.generation import generate_answer
from app.ingestion import chunk_text
from app.retriever import HybridRetriever
from app.schemas import FeedbackRequest, QueryRequest, QueryResponse
from app.vectorstore import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag")

app = FastAPI(title="Production RAG API", version="0.1.0")

# --- CORS (from settings, default localhost:8501) ---
allowed_origins = [
    origin.strip() for origin in settings.allowed_origins.split(",") if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

_vector_store: VectorStore | None = None
_retriever: HybridRetriever | None = None
LOW_CONFIDENCE_ANSWER = (
    "I couldn't find any information in the indexed documents to answer that question."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vector_store, _retriever
    index_path = Path(settings.index_dir) / "faiss.index"
    if not index_path.exists():
        logger.warning(
            "No index found at %s. Run `python scripts/ingest.py` first.",
            settings.index_dir,
        )
    else:
        _vector_store = VectorStore(settings.index_dir)
        _vector_store.load()
        _retriever = HybridRetriever(_vector_store)
        logger.info("Loaded index with %d chunks.", len(_vector_store.chunks))
    yield
    # Shutdown: nothing to clean up


app.router.lifespan_context = lifespan


@app.get("/health")
def health() -> dict:
    chunks = _vector_store.chunks if _vector_store else []
    return {
        "status": "ok",
        "index_loaded": _retriever is not None,
        "num_chunks": len(chunks),
        "num_documents": len({chunk.source for chunk in chunks}),
    }


@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
) -> QueryResponse:
    if _retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Index not loaded. Run scripts/ingest.py first, then restart the API.",
        )

    start = time.time()
    # request.top_k = FINAL chunk count; candidate retrieval uses settings.top_k_retrieve
    chunks, reranker_scores = _retriever.retrieve_with_debug(request.question, top_k=request.top_k, mode="hybrid_rerank")
    if not chunks:
        return QueryResponse(
            answer=LOW_CONFIDENCE_ANSWER,
            sources=[],
        )

    best_score = reranker_scores.get(chunks[0].id)
    if best_score is None or best_score < settings.min_rerank_score:
        return QueryResponse(answer=LOW_CONFIDENCE_ANSWER, sources=[])

    result = generate_answer(request.question, chunks)
    elapsed = time.time() - start
    logger.info(
        "query='%s' chunks=%d latency=%.2fs",
        request.question,
        len(chunks),
        elapsed,
    )
    return QueryResponse(**result)

    def stream_events():
        yield _sse_event("sources", json.dumps(sources, ensure_ascii=False))

        if chunks:
            for token in generate_answer_stream(request.question, chunks):
                yield _sse_event("token", token)
        else:
            yield _sse_event(
                "token",
                "I couldn't find anything relevant in the documents to answer that.",
            )

        yield _sse_event("done", "[DONE]")
        logger.info(
            "streaming query='%s' chunks=%d latency=%.2fs",
            request.question,
            len(chunks),
            time.time() - start,
        )

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/upload")
def upload(file: UploadFile = File(...)) -> dict:
    global _vector_store, _retriever

    filename = file.filename or "uploaded-file"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PDF, TXT, or MD file.",
        )

    contents = file.file.read()
    try:
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(contents))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = contents.decode("utf-8")
    except (PdfReadError, UnicodeDecodeError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read uploaded file: {error}",
        ) from error

    chunks = chunk_text(text, source=filename)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not contain extractable text.",
        )

    if _vector_store is None:
        vector_store = VectorStore(settings.index_dir)
        vector_store.build(chunks)
        vector_store.save()
        _vector_store = vector_store
        _retriever = HybridRetriever(vector_store)
    else:
        _vector_store.add_chunks(chunks)
        if _retriever is None:
            _retriever = HybridRetriever(_vector_store)
        else:
            _retriever.update_index()

    return {
        "status": "ok",
        "filename": filename,
        "chunks_added": len(chunks),
    }


@app.post("/feedback")
def feedback(
    request: FeedbackRequest,
) -> dict:
    # Minimal stub: append to a local log file. Swap for a real DB in
    # production so you can analyze which answers users found unhelpful.
    with open("feedback.log", "a", encoding="utf-8") as f:
        f.write(request.model_dump_json() + "\n")
    return {"status": "recorded"}
