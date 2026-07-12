import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# `streamlit run` only adds this script's own directory (src/app/) to
# sys.path, not the project root, so the `from src...` imports below fail
# unless the root is added explicitly - unlike `python -m`, which does this
# automatically for the other entrypoints (src/eval/run_experiments.py etc).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chunking.metadata import build_embedding_text
from src.chunking.rcts import chunk_rcts
from src.data import cuad_loader, legalbenchrag_loader
from src.data.schema import Document
from src.retrieval.dense import DenseRetriever

load_dotenv()

# Default pipeline: RCTS chunking + plain dense retrieval (generic
# sentence-transformer), no reranking. Picked from results/results_grid.csv:
# dense_generic had the best mean precision AND recall of every retriever
# variant, and rerank=True was never in the top 5 for any k (the MS
# MARCO-trained cross-encoder is out-of-domain for legal text and reorders
# away from the correct chunks more often than it helps) - see README.md's
# "Results" section.
DENSE_MODEL = "sentence-transformers/all-mpnet-base-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# The full corpus (~1200 docs) takes hours to embed on CPU. The demo loads a
# bounded subset instead so it stays interactive; override via env var for a
# bigger local run once embeddings can be precomputed/cached ahead of time.
MAX_DOCS_PER_SOURCE = int(os.environ.get("DEMO_MAX_DOCS_PER_SOURCE", "20"))


@st.cache_resource(show_spinner="Loading corpus and building indexes (first run only)...")
def load_pipeline():
    documents: dict[str, Document] = {}
    lbr_docs = legalbenchrag_loader.load_documents()
    documents.update(dict(list(lbr_docs.items())[:MAX_DOCS_PER_SOURCE]))
    cuad_docs, _ = cuad_loader.load_cuad()
    documents.update(dict(list(cuad_docs.items())[:MAX_DOCS_PER_SOURCE]))

    chunks = []
    for document in documents.values():
        chunks.extend(chunk_rcts(document, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP))

    def embed_fn(chunk):
        return build_embedding_text(chunk, documents[chunk.doc_id])

    retriever = DenseRetriever(DENSE_MODEL, embed_fn=embed_fn)
    retriever.index(chunks)

    return documents, retriever


def main() -> None:
    st.set_page_config(page_title="Legal Clause Retrieval & QA", layout="wide")
    st.title("Legal Clause Retrieval & QA")

    documents, retriever = load_pipeline()
    if not documents:
        st.error(
            "No documents loaded. Download LegalBenchRAG and/or CUAD per the README "
            "into data/raw/ before running the app."
        )
        return

    doc_options = ["(search entire corpus)"] + sorted(documents.keys())
    selected_doc = st.selectbox("Restrict to a document (optional)", doc_options)
    doc_id_filter = None if selected_doc == doc_options[0] else selected_doc

    question = st.text_input("Ask a question about the contract(s)")
    top_k = st.slider("Number of clauses to retrieve", 1, 10, 5)
    generate_answer = st.checkbox(
        "Generate a grounded answer with an LLM",
        value=False,
        disabled="OPENAI_API_KEY" not in os.environ,
        help="Requires OPENAI_API_KEY in .env" if "OPENAI_API_KEY" not in os.environ else None,
    )

    if not question:
        return

    scored_chunks = retriever.query(question, top_k, doc_id=doc_id_filter)

    st.subheader("Retrieved clauses")
    if not scored_chunks:
        st.info("No matching clauses found.")
    for i, sc in enumerate(scored_chunks, start=1):
        with st.expander(f"{i}. {sc.chunk.doc_id}  (score={sc.score:.3f})", expanded=(i == 1)):
            st.write(sc.chunk.text)
            st.caption(f"chars [{sc.chunk.start_char}:{sc.chunk.end_char}]")

    if generate_answer:
        from openai import OpenAIError

        from src.generation.qa import answer_question

        st.subheader("Answer")
        try:
            with st.spinner("Generating answer..."):
                answer = answer_question(question, scored_chunks)
            st.write(answer)
        except OpenAIError as e:
            st.error(f"LLM generation failed: {e}")


if __name__ == "__main__":
    main()
