"""
Minimal chat UI for the RAG API.

Run with:
    streamlit run frontend/streamlit_app.py

Assumes the FastAPI backend is running at http://localhost:8000
(set API_URL env var to point elsewhere, e.g. your deployed backend).
"""
import hashlib
import re
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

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
            response = requests.post(
                f"{API_URL}/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_content,
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=(10, 300),
            )
            response.raise_for_status()
            upload_result = response.json()
            filename = upload_result["filename"]
            chunks_added = upload_result["chunks_added"]
            st.sidebar.success(f"Indexed {filename} ({chunks_added} chunks)")
            st.session_state.uploaded_document_digest = uploaded_digest
        except (requests.exceptions.RequestException, ValueError, KeyError) as error:
            st.sidebar.error(f"Could not upload {uploaded_file.name}: {error}")
else:
    st.session_state.uploaded_document_digest = None

st.sidebar.divider()
st.sidebar.subheader("Index Inspector")
try:
    index_response = requests.get(f"{API_URL}/health", timeout=10)
    index_response.raise_for_status()
    index_stats = index_response.json()
    st.sidebar.metric("Indexed documents", index_stats.get("num_documents", 0))
    st.sidebar.metric("Indexed chunks", index_stats.get("num_chunks", 0))
except (requests.exceptions.RequestException, ValueError):
    st.sidebar.caption("Index stats are unavailable.")

st.sidebar.divider()
show_retrieval_debug = st.sidebar.toggle("Show retrieval debug scores", value=True)


def send_feedback(question: str, answer: str, helpful: bool) -> None:
    """Fire-and-forget feedback to the API."""
    try:
        requests.post(
            f"{API_URL}/feedback",
            json={"question": question, "answer": answer, "helpful": helpful},
            timeout=30,
        )
    except requests.exceptions.RequestException:
        pass  # UI should not block on feedback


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
# Render history from session state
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
                resp = requests.post(
                    f"{API_URL}/query",
                    json={"question": question},
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data.get("sources", [])

                render_answer(answer)
                render_sources(sources)
                msg_idx = len(st.session_state.history)
                render_feedback(question, answer, msg_idx)
                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except requests.exceptions.RequestException as e:
                st.error(f"Couldn't reach the API at {API_URL}. Is it running? ({e})")
            except RuntimeError as e:
                st.error(f"Answer streaming failed: {e}")
