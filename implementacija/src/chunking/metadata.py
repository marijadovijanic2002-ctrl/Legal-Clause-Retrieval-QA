from src.chunking.naive import Chunk
from src.data.schema import Document


def build_embedding_text(chunk: Chunk, document: Document, *, use_metadata: bool = True) -> str:
    """Text actually fed to the retriever/embedder for a chunk.

    Prepending document-level metadata (name, contract type) to each chunk
    measurably improves retrieval on structured legal text (Metadata-DPO
    paper). Span offsets in ``Chunk`` stay relative to the original document
    text regardless of this prefix, since it's only used for embedding/BM25
    input, not for gold-span scoring.
    """
    if not use_metadata:
        return chunk.text

    doc_name = document.doc_id.rsplit("/", maxsplit=1)[-1]
    header_parts = [f"Document: {doc_name}"]
    if document.contract_type:
        header_parts.append(f"Type: {document.contract_type}")
    header = " | ".join(header_parts)
    return f"{header}\n\n{chunk.text}"
