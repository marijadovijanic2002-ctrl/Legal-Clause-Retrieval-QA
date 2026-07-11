import os

import streamlit as st
from dotenv import load_dotenv

from src.chunking.metadata import build_embedding_text
from src.chunking.rcts import chunk_rcts
from src.data import cuad_loader, legalbenchrag_loader
from src.data.schema import Document
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import RerankingRetriever

load_dotenv()

# Default pipeline: RCTS chunking + hybrid (BM25 + generic dense) + reranking.
# Swap these once configs/experiments.yaml results.csv identifies the actual
# best-performing configuration for the loaded corpus.
DENSE_MODEL = "sentence-transformers/all-mpnet-base-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


@st.cache_resource(show_spinner="Loading corpus and building indexes (first run only)...")
def load_pipeline():
    documents: dict[str, Document] = {}
    documents.update(legalbenchrag_loader.load_documents())
    cuad_docs, _ = cuad_loader.load_cuad()
    documents.update(cuad_docs)

    chunks = []
    for document in documents.values():
        chunks.extend(chunk_rcts(document, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP))

    def embed_fn(chunk):
        return build_embedding_text(chunk, documents[chunk.doc_id])

    bm25 = BM25Retriever()
    bm25.index(chunks)
    dense = DenseRetriever(DENSE_MODEL, embed_fn=embed_fn)
    dense.index(chunks)
    hybrid = HybridRetriever(bm25, dense)
    retriever = RerankingRetriever(hybrid, model_name=RERANKER_MODEL)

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
        from src.generation.qa import answer_question

        with st.spinner("Generating answer..."):
            answer = answer_question(question, scored_chunks)
        st.subheader("Answer")
        st.write(answer)


if __name__ == "__main__":
    main()
