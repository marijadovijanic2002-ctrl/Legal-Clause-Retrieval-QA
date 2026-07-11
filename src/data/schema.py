from dataclasses import dataclass, field


@dataclass(frozen=True)
class GoldSpan:
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    source: str  # e.g. "legalbenchrag_cuad", "legalbenchrag_maud", "cuad"
    contract_type: str = ""


@dataclass(frozen=True)
class Query:
    query_id: str
    doc_id: str
    question: str
    gold_spans: list[GoldSpan] = field(default_factory=list)
    source: str = ""
