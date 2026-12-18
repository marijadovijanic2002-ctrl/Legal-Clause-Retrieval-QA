"""How a model is named in a config's ``models`` section.

An entry is either the Hugging Face name, as in paper 1's configs, or a
mapping with the name and the input conventions from the model card
(plan step O7)::

    models:
      dense_generic: sentence-transformers/all-mpnet-base-v2
      dense_e5:
        name: intfloat/e5-base-v2
        query_prefix: "query: "
        passage_prefix: "passage: "
      reranker:
        name: BAAI/bge-reranker-v2-m3
        max_length: 512
        dtype: float16

``query_prefix`` and ``passage_prefix`` are prepended to the question and to
the passage text a dense retriever embeds; ``max_length`` caps the tokens a
cross-encoder reads and ``dtype`` sets the precision it runs in (the model
card's ``use_fp16=True``). A bare name means no prefixes, the model's own
maximum length and float32, which is what the existing runs used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

FIELDS = ("name", "query_prefix", "passage_prefix", "max_length", "dtype")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int | None = None
    dtype: str | None = None  # a torch dtype name, e.g. "float16"

    def options(self) -> dict:
        """The settings that differ from a bare name, for the run config."""
        return {k: v for k, v in asdict(self).items() if k != "name" and v != ModelSpec.__dataclass_fields__[k].default}


def model_spec(entry: str | dict) -> ModelSpec:
    if isinstance(entry, str):
        return ModelSpec(entry)
    unknown = set(entry) - set(FIELDS)
    if unknown or "name" not in entry:
        raise ValueError(f"Model entry {entry!r} needs 'name' and may have only {', '.join(FIELDS)}")
    return ModelSpec(**entry)
