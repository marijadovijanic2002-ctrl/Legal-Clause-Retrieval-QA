from src.chunking.naive import Chunk
from src.data.schema import Document


def chunk_rcts(document: Document, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """Recursive Character Text Splitter: splits on a hierarchy of separators
    (paragraph, sentence, word) instead of naive fixed offsets, which the
    cited literature (UCL RAG paper, Metadata-DPO paper) finds outperforms
    naive chunking for legal text."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # deferred: optional at import time

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    lc_chunks = splitter.create_documents([document.text])

    chunks: list[Chunk] = []
    for index, lc_chunk in enumerate(lc_chunks):
        start_char = lc_chunk.metadata["start_index"]
        end_char = start_char + len(lc_chunk.page_content)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}::rcts::{index}",
                doc_id=document.doc_id,
                text=lc_chunk.page_content,
                start_char=start_char,
                end_char=end_char,
            )
        )
    return chunks
