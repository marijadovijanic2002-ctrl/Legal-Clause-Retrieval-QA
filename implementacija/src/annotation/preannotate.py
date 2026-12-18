"""Pre-annotation of A1 span types with a local Ollama model.

Only for the main annotation (``glavna_anotacija.csv``); the pilot files and
``pravnik.csv`` are labelled without pre-annotation, since they measure human
agreement (guidelines, rule 6). Every label proposed here is checked by a
person; the comment column says which model proposed it.

Subcommands (run from ``implementacija/``)::

    python -m src.annotation.preannotate run annotations/a1/glavna_anotacija.csv \\
        --out annotations/a1/glavna_anotacija_predlog.csv --model gemma4:31b
    python -m src.annotation.preannotate evaluate MODEL.csv HUMAN.csv --out kappa_model.csv

The prompt carries the type definitions and decision rules verbatim from
``annotations/a1/smernice.md`` (from "## Tipovi" up to "## Ocena slaganja").
Calls go only to the local Ollama HTTP API (``/api/chat``) with temperature 0,
a fixed seed, thinking off and a JSON schema as ``format``. Raw responses,
the prompt hash and the model digest go to a JSONL file next to the output.
When the run ends (or fails), the model is unloaded (``keep_alive: 0``), so
the GPU is free for the next job.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from src.annotation.span_types import (COMMENT_COLUMN, EXPORT_FIELDS, TYPE_COLUMNS, Log, agreement, read_annotations,
                                       write_annotator_file, write_csv)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:31b"
DEFAULT_GUIDELINES = Path("annotations/a1/smernice.md")
DEFAULT_SEED = 2027
DEFAULT_NUM_CTX = 12288
RETRIES = 3  # extra attempts after an invalid answer
SECTION_START = "## Tipovi"
SECTION_END = "## Ocena slaganja"
NO_ANSWER = "model nije dao odgovor"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "types": {"type": "array", "items": {"type": "string", "enum": TYPE_COLUMNS}, "minItems": 1,
                  "uniqueItems": True},
        "reason": {"type": "string"},
    },
    "required": ["types", "reason"],
}

SYSTEM_TEMPLATE = """You annotate the legal content of text spans from contracts and privacy policies.
The annotation guidelines below are in Serbian; follow them exactly. They define eight types,
with the column names in parentheses, and decision rules.

{guidelines}

Task: label the text in SPAN_TEXT only. CONTEXT_BEFORE and CONTEXT_AFTER help you understand it, but a type
that occurs only in the context is not labelled. QUESTION is the query the span answers; it does not decide the type.
Mark every type that occurs anywhere in the span (several are allowed). Use "ostalo" only when no other type applies,
and never together with another type.
Answer with JSON: "types" is the list of column names that apply (at least one, from: {columns});
"reason" is one sentence in Serbian naming the words in the span that justify the types."""

USER_TEMPLATE = """DATASET: {dataset}
SOURCE: {source}
CUAD_CATEGORY: {category}
QUESTION: {question}

CONTEXT_BEFORE:
{context_before}

SPAN_TEXT:
{span_text}

CONTEXT_AFTER:
{context_after}"""


# --- prompt -----------------------------------------------------------------------


def guideline_section(text: str) -> str:
    """Type definitions and decision rules, verbatim from smernice.md."""
    start, end = text.find(SECTION_START), text.find(SECTION_END)
    if start < 0 or end <= start:
        raise ValueError(f"guidelines must contain '{SECTION_START}' before '{SECTION_END}'")
    return text[start:end].strip()


def system_prompt(guidelines_text: str) -> str:
    return SYSTEM_TEMPLATE.format(guidelines=guideline_section(guidelines_text), columns=", ".join(TYPE_COLUMNS))


def user_prompt(row: dict) -> str:
    return USER_TEMPLATE.format(**{k: (row.get(k) or "").strip() or "-" for k in
                                   ("dataset", "source", "category", "question", "context_before", "span_text",
                                    "context_after")})


def options(seed: int, num_ctx: int) -> dict:
    return {"temperature": 0, "seed": seed, "num_ctx": num_ctx}


def prompt_hash(system: str, model: str, seed: int, num_ctx: int) -> str:
    """Identifies the prompt setup (system prompt, templates, schema, options);
    rows differ only by the filled user template."""
    blob = json.dumps({"system": system, "user_template": USER_TEMPLATE, "schema": RESPONSE_SCHEMA, "model": model,
                       "options": options(seed, num_ctx), "think": False}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --- Ollama -----------------------------------------------------------------------


def http_post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get(url: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def model_digest(host: str, model: str, get: Callable[[str], dict] = http_get) -> str:
    """Digest of the installed model from /api/tags; refuses a model that is not pulled."""
    names = {model, model if ":" in model else f"{model}:latest"}
    for m in get(f"{host}/api/tags").get("models", []):
        if m.get("name") in names or m.get("model") in names:
            return m["digest"]
    raise ValueError(f"model {model} is not installed in Ollama at {host} (ollama pull {model})")


def unload(host: str, model: str, post: Callable[[str, dict], dict] = http_post) -> None:
    """Frees the GPU: an empty generate request with keep_alive 0 unloads the model."""
    post(f"{host}/api/generate", {"model": model, "keep_alive": 0})


def parse_answer(content: str) -> tuple[list[str], str, str]:
    """(types in column order, reason, note). Raises ValueError for an invalid answer.
    'ostalo' together with other types is fixed by dropping 'ostalo' (guidelines:
    it applies only when no other type does), and the note says so."""
    data = json.loads(content)
    if not isinstance(data, dict) or not isinstance(data.get("types"), list):
        raise ValueError("answer has no 'types' list")
    unknown = [t for t in data["types"] if t not in TYPE_COLUMNS]
    if unknown:
        raise ValueError(f"unknown types {unknown}")
    types = [c for c in TYPE_COLUMNS if c in data["types"]]
    if not types:
        raise ValueError("no type")
    note = ""
    if "ostalo" in types and len(types) > 1:
        types = [t for t in types if t != "ostalo"]
        note = "ostalo uklonjeno jer je uz druge tipove"
    reason = " ".join(str(data.get("reason") or "").split())
    return types, reason, note


def ask(row: dict, *, system: str, model: str, host: str, seed: int, num_ctx: int,
        post: Callable[[str, dict], dict] = http_post, retries: int = RETRIES) -> dict:
    """One span; returns the record written to the JSONL. A retry uses seed + attempt,
    since with temperature 0 the same seed would give the same invalid answer."""
    attempts = []
    for attempt in range(retries + 1):
        payload = {
            "model": model, "stream": False, "think": False, "format": RESPONSE_SCHEMA,
            "options": options(seed + attempt, num_ctx),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_prompt(row)}],
        }
        started = time.perf_counter()
        content = None
        try:
            resp = post(f"{host}/api/chat", payload)
            content = resp.get("message", {}).get("content", "")
            types, reason, note = parse_answer(content)
            attempts.append({"seed": seed + attempt, "content": content, "seconds": time.perf_counter() - started,
                             "eval_count": resp.get("eval_count"), "prompt_eval_count": resp.get("prompt_eval_count")})
            return {"span_id": row["span_id"], "ok": True, "types": types, "reason": reason, "note": note,
                    "attempts": attempts}
        except Exception as e:  # invalid JSON, HTTP error, timeout: all retried
            attempts.append({"seed": seed + attempt, "error": f"{type(e).__name__}: {e}", "content": content,
                             "seconds": time.perf_counter() - started})
    return {"span_id": row["span_id"], "ok": False, "types": [], "reason": "", "note": "", "attempts": attempts}


def labelled_row(row: dict, record: dict, model: str) -> dict:
    out = {k: row.get(k, "") for k in EXPORT_FIELDS}
    for c in TYPE_COLUMNS:
        out[c] = "1" if c in record["types"] else ""
    if record["ok"]:
        comment = f"predloženo modelom ({model}): {record['reason']}"
        if record["note"]:
            comment += f" [{record['note']}]"
    else:
        comment = NO_ANSWER
    existing = (row.get(COMMENT_COLUMN) or "").strip()
    out[COMMENT_COLUMN] = f"{existing}; {comment}" if existing else comment
    return out


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in EXPORT_FIELDS if c not in (rows[0] if rows else {})]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return rows


def read_done(jsonl: Path, phash: str, digest: str) -> dict[str, dict]:
    """Records of an interrupted run with the same prompt and model (for --resume)."""
    done = {}
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("prompt_hash") == phash and r.get("model_digest") == digest:
                done[r["span_id"]] = r
    return done


# --- CLI --------------------------------------------------------------------------


def cmd_run(args, post: Callable[[str, dict], dict] = http_post, get: Callable[[str], dict] = http_get) -> int:
    log = Log(Path(args.log))
    src, out = Path(args.input), Path(args.out)
    jsonl = Path(args.raw or out.with_suffix(".jsonl"))
    if out.resolve() == src.resolve():
        log(f"refusing: output {out} is the input file")
        return 1
    if out.exists():
        log(f"refusing: {out} exists (it may already hold checked labels)")
        return 1
    if jsonl.exists() and not args.resume:
        log(f"refusing: {jsonl} exists; use --resume to continue an interrupted run")
        return 1
    rows = read_rows(src)
    if args.limit:
        rows = rows[: args.limit]
    system = system_prompt(Path(args.guidelines).read_text(encoding="utf-8"))
    digest = model_digest(args.host, args.model, get)
    phash = prompt_hash(system, args.model, args.seed, args.num_ctx)
    done = read_done(jsonl, phash, digest) if jsonl.exists() else {}
    log(f"A1 pre-annotation: {src} ({len(rows)} rows) -> {out}; model {args.model} (digest {digest[:12]}), "
        f"seed {args.seed}, num_ctx {args.num_ctx}, prompt {phash[:12]}, raw {jsonl}, resumed {len(done)}")
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = dict(done)
    failures = 0
    started = time.perf_counter()
    todo = [r for r in rows if r["span_id"] not in done]
    try:
        with open(jsonl, "a", encoding="utf-8") as f:
            for i, row in enumerate(todo, start=1):
                rec = ask(row, system=system, model=args.model, host=args.host, seed=args.seed,
                          num_ctx=args.num_ctx, post=post)
                rec.update({"model": args.model, "model_digest": digest, "prompt_hash": phash})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                records[row["span_id"]] = rec
                failures += not rec["ok"]
                elapsed = time.perf_counter() - started
                rate = i / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - i) / rate if rate else 0.0
                status = ",".join(rec["types"]) if rec["ok"] else f"FAILED ({rec['attempts'][-1].get('error')})"
                log(f"{i}/{len(todo)} {row['span_id']}: {status} | {rate * 60:.1f} rows/min, "
                    f"eta {eta / 60:.1f} min, failures {failures}, attempts {len(rec['attempts'])}")
    finally:
        try:
            unload(args.host, args.model, post)
            log(f"unloaded {args.model} (keep_alive 0)")
        except Exception as e:
            log(f"warning: could not unload {args.model}: {e}")
    write_annotator_file(out, [labelled_row(r, records[r["span_id"]], args.model) for r in rows])
    log(f"wrote {len(rows)} rows to {out}; {failures} without an answer; "
        f"{time.perf_counter() - started:.0f} s for {len(todo)} rows")
    log.close()
    return 0


def cmd_evaluate(args) -> int:
    """Per-type kappa between model labels and a human-labelled file, on spans both have."""
    log = Log(Path(args.log))
    model, human = read_annotations(Path(args.model_csv)), read_annotations(Path(args.human_csv))
    rows, info = agreement(model, human)
    log(f"model {args.model_csv} vs human {args.human_csv}: compared {info['compared']} spans "
        f"(only in one file {info['only_in_one']}, unfinished {info['unfinished']})")
    for r in rows:
        log(f"  {r['column']:16s} +model={r['positive_a']:3d} +human={r['positive_b']:3d} both={r['both']:3d} "
            f"agree={r['observed_agreement']:.3f} kappa={r['kappa']:.3f}")
    log(f"  exact match {info['exact_match']:.3f}, mean Jaccard {info['mean_jaccard']:.3f}, "
        f"mean kappa {info['mean_kappa']:.3f}")
    log(f"  disagreements: {', '.join(info['disagreements']) or 'none'}")
    if args.out:
        write_csv(Path(args.out), rows, list(rows[0]))
        log(f"wrote {args.out}")
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="propose types for every row of an annotator CSV")
    r.add_argument("input")
    r.add_argument("--out", required=True, help="new CSV; refused if it exists")
    r.add_argument("--raw", help="JSONL with raw responses (default: --out with .jsonl)")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--host", default=DEFAULT_HOST)
    r.add_argument("--guidelines", default=str(DEFAULT_GUIDELINES))
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    r.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    r.add_argument("--resume", action="store_true", help="skip rows already in the JSONL with the same prompt and model")
    r.add_argument("--log", default="runs/a1-preannotate.log")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("evaluate", help="per-type kappa between model labels and human labels")
    e.add_argument("model_csv")
    e.add_argument("human_csv")
    e.add_argument("--out")
    e.add_argument("--log", default="runs/a1-preannotate-eval.log")
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
