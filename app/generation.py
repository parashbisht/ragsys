"""
Generation: takes the retrieved chunks and produces an answer that cites
its sources. We number the chunks and instruct the model to reference
them inline (e.g. "[1]"), then return the numbered source list alongside
the answer so the UI can render clickable citations.
"""
from typing import  List

from app.config import settings
from app.ingestion import Chunk

SYSTEM_PROMPT = """You are a document-grounded assistant. Use ONLY information explicitly \
stated in the provided source excerpts. Never use your general knowledge, \
training data, assumptions, or outside information to answer or fill gaps. If \
the excerpts are insufficient, irrelevant, or do not explicitly contain the \
answer, clearly say: "The provided documents do not contain the answer." Do not \
guess or infer an answer from outside the excerpts.

When the excerpts do support an answer, cite sources inline using [1], [2], etc., \
matching the source numbers below. Be concise and direct.
"""


def _build_context(chunks: List[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] (source: {c.source})\n{c.text}")
    return "\n\n".join(parts)


def _build_prompt(query: str, chunks: List[Chunk]) -> str:
    context = _build_context(chunks)
    return f"Sources:\n\n{context}\n\nQuestion: {query}\n\nAnswer:"


def _call_gemini(prompt: str) -> str:
    import time
    from google import genai
    from google.genai import errors

    client = genai.Client(api_key=settings.google_api_key)

    wait_times = [5, 10, 20, 40]
    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=f"{SYSTEM_PROMPT}\n\n{prompt}",
            )

            return response.text

        except (errors.ServerError, errors.ClientError) as e:
            if getattr(e, "code", None) in (503, 429):
                if attempt < 4:
                    wait_time = wait_times[attempt]

                    print(
                        f"Gemini temporarily unavailable. "
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)
                    continue

            raise

def generate_answer(query: str, chunks: List[Chunk]) -> dict:
    prompt = _build_prompt(query, chunks)

    answer = _call_gemini(prompt)

    return {
        "answer": answer,
        "sources": [
            {"index": i + 1, "source": c.source, "text": c.text[:300]}
            for i, c in enumerate(chunks)
        ],
    }
