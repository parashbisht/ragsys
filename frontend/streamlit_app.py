"""
Minimal chat UI for the RAG API (runs standalone on Streamlit Cloud or against a remote API_URL).
"""
import hashlib
import os
import re
import sys
from pathlib import Path

import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    for key, value in st.secrets.items():
        if isinstance(value, str) and key not in os.environ:
            os.environ[key] = value
except Exception:
    pass

API_URL = os.environ.get("API_URL", "").strip()


@st.cache_resource
def get_in_process_client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def api_get(path: str, timeout: int = 10):
    if API_URL:
        resp = requests.get(f"{API_URL}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    resp = get_in_process_client().get(path)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json=None, files=None, timeout=180):
    if API_URL:
        resp = requests.post(f"{API_URL}{path}", json=json, files=files, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    resp = get_in_process_client().post(path, json=json, files=files)
    resp.raise_for_status()
    return resp.json()


st.set_page_config(page_title="Chat with your docs", page_icon="💬")
st.title("💬 Chat with your docs")
st.caption("A production-grade RAG system — hybrid retrieval + reranking + citations.")

if "history" not in st.session_state:
    st.session_state.history = []

if "uploaded_document_digest" not in st.session_state:
    st.session_state.uploaded_document_digest = None

uploaded_file = st.sidebar.file_uploader(
    "Upload new document", type=["pdf", "txt", "md"]
)
if uploaded_file is not None:
    uploaded_content = uploaded_file.getvalue()
    upload_identity = uploaded_file.name.encode("utf-8") + b"\0" + uploaded_content
    uploaded_digest = hashlib.sha256(upload_identity).hexdigest()
    if uploaded_digest != st.session_state.uploaded_document_digest:
        try:
            upload_result = api_post(
                "/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_content,
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=(10, 300),
            )
            filename = upload_result["filename"]
            chunks_added = upload_result["chunks_added"]
            st.sidebar.success(f"Indexed {filename} ({chunks_added} chunks)")
            st.session_state.uploaded_document_digest = uploaded_digest
        except Exception as error:
            st.sidebar.error(f"Could not upload {uploaded_file.name}: {error}")
else:
    st.session_state.uploaded_document_digest = None

st.sidebar.divider()
st.sidebar.subheader("Index Inspector")
try:
    index_stats = api_get("/health", timeout=10)
    st.sidebar.metric("Indexed documents", index_stats.get("num_documents", 0))
    st.sidebar.metric("Indexed chunks", index_stats.get("num_chunks", 0))
except Exception:
    st.sidebar.caption("Index stats are unavailable.")

st.sidebar.divider()
show_retrieval_debug = st.sidebar.toggle("Show retrieval debug scores", value=True)


def send_feedback(question: str, answer: str, helpful: bool) -> None:
    """Fire-and-forget feedback to the API."""
    try:
        api_post(
            "/feedback",
            json={"question": question, "answer": answer, "helpful": helpful},
            timeout=30,
        )
    except Exception:
        pass


def highlight_citations(answer: str) -> str:
    return re.sub(r"\[(\d+)\]", r"**[\1]**", answer)


def render_answer(answer: str) -> None:
    st.markdown(highlight_citations(answer))


def render_sources(sources: list) -> None:
    """Render retrieved excerpts and their retrieval metadata."""
    if not sources:
        return
    with st.expander(f"Sources & Evidence · {len(sources)}", expanded=False):
        for source_idx, s in enumerate(sources):
            chunk_index = s.get("chunk_index", s["index"])
            with st.container(border=True):
                st.markdown(
                    f"**[{s['index']}] {s['source']} · chunk {chunk_index}**"
                )
                badges = [f"`retrieval rank #{s.get('rank', s['index'])}`"]
                if show_retrieval_debug and "reranker_score" in s:
                    badges.append(f"`reranker score {s['reranker_score']:.4f}`")
                st.markdown(" ".join(badges))
                st.code(s["text"], language=None)
            if source_idx < len(sources) - 1:
                st.divider()


def render_feedback(question: str, answer: str, msg_idx: int) -> None:
    """Render helpful / not-helpful feedback buttons with unique keys."""
    col1, col2 = st.columns(2)
    col1.button(
        "👍 Helpful",
        key=f"up_{msg_idx}",
        on_click=send_feedback,
        args=(question, answer, True),
    )
    col2.button(
        "👎 Not helpful",
        key=f"down_{msg_idx}",
        on_click=send_feedback,
        args=(question, answer, False),
    )


for i, turn in enumerate(st.session_state.history):
    with st.chat_message(turn["role"]):
        if turn["role"] == "assistant":
            render_answer(turn["content"])
        else:
            st.markdown(turn["content"])
        if turn["role"] == "assistant":
            render_sources(turn.get("sources", []))
            question = st.session_state.history[i - 1]["content"] if i > 0 else turn["content"]
            render_feedback(question, turn["content"], i)

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                data = api_post(
                    "/query",
                    json={"question": question},
                    timeout=180,
                )
                answer = data["answer"]
                sources = data.get("sources", [])

                render_answer(answer)
                render_sources(sources)
                msg_idx = len(st.session_state.history)
                render_feedback(question, answer, msg_idx)
                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as e:
                st.error(f"Query failed: {e}")
