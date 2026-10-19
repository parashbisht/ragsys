"""
Minimal chat UI for the RAG API.

Run with:
    streamlit run frontend/streamlit_app.py

Assumes the FastAPI backend is running at http://localhost:8000
(set API_URL env var to point elsewhere, e.g. your deployed backend).
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")

_headers = {"X-API-Key": API_KEY} if API_KEY else {}

st.set_page_config(page_title="Chat with your docs", page_icon="💬")
st.title("💬 Chat with your docs")
st.caption("A production-grade RAG system — hybrid retrieval + reranking + citations.")

if "history" not in st.session_state:
    st.session_state.history = []


def _send_feedback(question: str, answer: str, helpful: bool) -> None:
    try:
        requests.post(
            f"{API_URL}/feedback",
            json={"question": question, "answer": answer, "helpful": helpful},
            headers=_headers,
            timeout=30,
        )
    except requests.exceptions.RequestException:
        pass  # fire-and-forget; UI should not block on feedback


def _render_assistant_message(answer: str, sources: list, msg_idx: int) -> None:
    st.markdown(answer)
    if sources:
        with st.expander(f"📄 {len(sources)} source(s)", expanded=False):
            for s in sources:
                st.markdown(f"**[{s['index']}] {s['source']}**")
                st.caption(s["text"])
    col1, col2 = st.columns(2)
    col1.button(
        "👍 Helpful",
        key=f"up_{msg_idx}",
        on_click=_send_feedback,
        args=(st.session_state.history[msg_idx - 1]["content"] if msg_idx > 0 else "", answer, True),
    )
    col2.button(
        "👎 Not helpful",
        key=f"down_{msg_idx}",
        on_click=_send_feedback,
        args=(st.session_state.history[msg_idx - 1]["content"] if msg_idx > 0 else "", answer, False),
    )


# Render history from session state
for i, turn in enumerate(st.session_state.history):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant" and turn.get("sources"):
            with st.expander(f"📄 {len(turn['sources'])} source(s)", expanded=False):
                for s in turn["sources"]:
                    st.markdown(f"**[{s['index']}] {s['source']}**")
                    st.caption(s["text"])
            col1, col2 = st.columns(2)
            col1.button(
                "👍 Helpful",
                key=f"up_{i}",
                on_click=_send_feedback,
                args=(
                    st.session_state.history[i - 1]["content"] if i > 0 else "",
                    turn["content"],
                    True,
                ),
            )
            col2.button(
                "👎 Not helpful",
                key=f"down_{i}",
                on_click=_send_feedback,
                args=(
                    st.session_state.history[i - 1]["content"] if i > 0 else "",
                    turn["content"],
                    False,
                ),
            )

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
                    headers=_headers,
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data.get("sources", [])

                st.markdown(answer)
                if sources:
                    with st.expander(f"📄 {len(sources)} source(s)", expanded=False):
                        for s in sources:
                            st.markdown(f"**[{s['index']}] {s['source']}**")
                            st.caption(s["text"])

                msg_idx = len(st.session_state.history)
                col1, col2 = st.columns(2)
                col1.button(
                    "👍 Helpful",
                    key=f"up_{msg_idx}",
                    on_click=_send_feedback,
                    args=(question, answer, True),
                )
                col2.button(
                    "👎 Not helpful",
                    key=f"down_{msg_idx}",
                    on_click=_send_feedback,
                    args=(question, answer, False),
                )

                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except requests.exceptions.RequestException as e:
                st.error(f"Couldn't reach the API at {API_URL}. Is it running? ({e})")
