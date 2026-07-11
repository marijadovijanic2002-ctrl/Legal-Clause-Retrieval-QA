import os

from openai import OpenAI

from src.retrieval.base import ScoredChunk

SYSTEM_PROMPT = (
    "You are a contract-review assistant. Answer the user's question using ONLY "
    "the provided contract excerpts. If the excerpts do not contain enough "
    "information to answer, say so explicitly instead of guessing or using "
    "outside knowledge. Keep the answer short and cite which excerpt(s) you used "
    "by their number."
)


def build_context(scored_chunks: list[ScoredChunk]) -> str:
    parts = []
    for i, sc in enumerate(scored_chunks, start=1):
        parts.append(f"[Excerpt {i} — {sc.chunk.doc_id}]\n{sc.chunk.text}")
    return "\n\n".join(parts)


def answer_question(
    question: str,
    scored_chunks: list[ScoredChunk],
    model: str = "gpt-4o-mini",
    client: OpenAI | None = None,
) -> str:
    if not scored_chunks:
        return "No relevant contract excerpts were found for this question."

    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    context = build_context(scored_chunks)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Contract excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0,
    )
    return response.choices[0].message.content or ""
