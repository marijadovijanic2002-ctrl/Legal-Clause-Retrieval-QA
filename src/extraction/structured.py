"""Stretch goal: LLM-based structured attribute extraction, so questions like
"which contracts with company X are still active" can be answered by
filtering/aggregating over extracted fields instead of relying purely on
text retrieval (per the Neo4j GraphRAG example cited in the proposal).
"""

import json
import os
from dataclasses import dataclass

from openai import OpenAI

from src.data.schema import Document

EXTRACTION_PROMPT = """Extract the following fields from this contract as JSON:
- "parties": list of party/company names
- "contract_type": short label, e.g. "NDA", "Distributor Agreement", "License Agreement"
- "effective_date": ISO date (YYYY-MM-DD) if stated, else null
- "expiration_date": ISO date (YYYY-MM-DD) if stated, else null

Respond with ONLY a JSON object with exactly these four keys.

Contract text:
{text}"""


@dataclass(frozen=True)
class ContractAttributes:
    doc_id: str
    parties: list[str]
    contract_type: str | None
    effective_date: str | None
    expiration_date: str | None


def extract_attributes(
    document: Document,
    model: str = "gpt-4o-mini",
    client: OpenAI | None = None,
    max_chars: int = 8000,
) -> ContractAttributes:
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = EXTRACTION_PROMPT.format(text=document.text[:max_chars])

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content or "{}")

    return ContractAttributes(
        doc_id=document.doc_id,
        parties=data.get("parties") or [],
        contract_type=data.get("contract_type"),
        effective_date=data.get("effective_date"),
        expiration_date=data.get("expiration_date"),
    )


def filter_contracts(
    attributes: list[ContractAttributes],
    party: str | None = None,
    contract_type: str | None = None,
) -> list[ContractAttributes]:
    results = attributes
    if party:
        needle = party.lower()
        results = [a for a in results if any(needle in p.lower() for p in a.parties)]
    if contract_type:
        needle = contract_type.lower()
        results = [a for a in results if a.contract_type and needle in a.contract_type.lower()]
    return results
