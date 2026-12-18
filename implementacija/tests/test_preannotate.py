import argparse
import csv
import json
from pathlib import Path

import pytest

from src.annotation import preannotate as pa
from src.annotation import span_types as st

GUIDELINES = Path(__file__).resolve().parents[1] / "annotations" / "a1" / "smernice.md"
DIGEST = "abc123" * 10


def write_input(path, n=3):
    rows = []
    for i in range(n):
        rows.append({"span_id": f"a1-{i:03d}", "dataset": "cuad", "source": "cuad", "category": "Insurance",
                     "question": "q?", "context_before": "before", "span_text": f"Party shall pay {i}.",
                     "context_after": "after", **{c: "" for c in st.TYPE_COLUMNS}, st.COMMENT_COLUMN: ""})
    st.write_annotator_file(path, rows)
    return rows


def fake_get(url):
    assert url.endswith("/api/tags")
    return {"models": [{"name": "m:1", "digest": DIGEST}]}


class FakePost:
    """Answers per span_id; a list of answers is consumed one per call."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, url, payload):
        self.calls.append((url, payload))
        if url.endswith("/api/generate"):
            return {}
        sid = next(k for k in self.answers if f"Party shall pay {k[-1]}." in payload["messages"][1]["content"])
        ans = self.answers[sid]
        content = ans.pop(0) if isinstance(ans, list) else ans
        if isinstance(content, Exception):
            raise content
        return {"message": {"content": content}, "eval_count": 10, "prompt_eval_count": 100}


def run_args(tmp_path, **kw):
    base = dict(input=str(tmp_path / "in.csv"), out=str(tmp_path / "out.csv"), raw=None, model="m:1",
                host="http://h", guidelines=str(GUIDELINES), seed=7, num_ctx=4096, limit=None, resume=False,
                log=str(tmp_path / "run.log"))
    base.update(kw)
    return argparse.Namespace(**base)


def test_guideline_section_is_verbatim():
    text = GUIDELINES.read_text(encoding="utf-8")
    sec = pa.guideline_section(text)
    assert sec.startswith("## Tipovi") and "## Pravila odlučivanja" in sec and "## Ocena slaganja" not in sec
    assert sec in pa.system_prompt(text)
    with pytest.raises(ValueError):
        pa.guideline_section("no sections")


def test_parse_answer():
    types, reason, note = pa.parse_answer('{"types": ["uslov", "obaveza"], "reason": " shall  pay "}')
    assert types == ["obaveza", "uslov"] and reason == "shall pay" and note == ""
    types, _, note = pa.parse_answer('{"types": ["ostalo", "definicija"], "reason": "x"}')
    assert types == ["definicija"] and note
    for bad in ["not json", '{"types": []}', '{"types": ["foo"]}', '{"reason": "x"}']:
        with pytest.raises(ValueError):
            pa.parse_answer(bad)


def test_run_writes_new_csv_jsonl_and_unloads(tmp_path):
    write_input(tmp_path / "in.csv")
    post = FakePost({
        "a1-000": '{"types": ["obaveza"], "reason": "shall pay"}',
        "a1-001": ["garbage", '{"types": ["obaveza", "rok_trajanje"], "reason": "r"}'],
        "a1-002": ["x", "y", "z", RuntimeError("down")],
    })
    assert pa.cmd_run(run_args(tmp_path), post=post, get=fake_get) == 0
    labels = st.read_annotations(tmp_path / "out.csv")
    assert labels["a1-000"]["obligation"] == 1 and labels["a1-000"]["done"]
    assert labels["a1-000"]["comment"] == "predloženo modelom (m:1): shall pay"
    assert labels["a1-001"]["deadline_duration"] == 1
    assert not labels["a1-002"]["done"] and labels["a1-002"]["comment"] == pa.NO_ANSWER
    recs = [json.loads(l) for l in open(tmp_path / "out.jsonl", encoding="utf-8")]
    assert [r["ok"] for r in recs] == [True, True, False]
    assert len(recs[2]["attempts"]) == pa.RETRIES + 1
    assert recs[1]["attempts"][-1]["seed"] == 8  # retry changes the seed
    assert all(r["model_digest"] == DIGEST and len(r["prompt_hash"]) == 64 for r in recs)
    chat = [p for u, p in post.calls if u.endswith("/api/chat")]
    assert all(p["options"]["temperature"] == 0 and p["think"] is False and p["format"] == pa.RESPONSE_SCHEMA
               for p in chat)
    assert post.calls[-1] == ("http://h/api/generate", {"model": "m:1", "keep_alive": 0})
    # text columns are copied unchanged
    with open(tmp_path / "out.csv", newline="", encoding="utf-8-sig") as f:
        out = list(csv.DictReader(f))
    assert list(out[0]) == st.EXPORT_FIELDS and out[2]["span_text"] == "Party shall pay 2."


def test_run_refuses_existing_output_and_input(tmp_path):
    write_input(tmp_path / "in.csv")
    (tmp_path / "out.csv").write_text("keep", encoding="utf-8")
    assert pa.cmd_run(run_args(tmp_path), post=FakePost({}), get=fake_get) == 1
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == "keep"
    assert pa.cmd_run(run_args(tmp_path, out=str(tmp_path / "in.csv")), post=FakePost({}), get=fake_get) == 1


def test_run_unknown_model(tmp_path):
    write_input(tmp_path / "in.csv")
    with pytest.raises(ValueError, match="not installed"):
        pa.cmd_run(run_args(tmp_path, model="other"), post=FakePost({}), get=fake_get)


def test_resume_skips_done_rows(tmp_path):
    write_input(tmp_path / "in.csv")
    ok = '{"types": ["obaveza"], "reason": "r"}'
    pa.cmd_run(run_args(tmp_path, limit=2), post=FakePost({"a1-000": ok, "a1-001": ok}), get=fake_get)
    (tmp_path / "out.csv").unlink()
    assert pa.cmd_run(run_args(tmp_path), post=FakePost({}), get=fake_get) == 1  # jsonl exists, no --resume
    post = FakePost({"a1-002": ok})
    assert pa.cmd_run(run_args(tmp_path, resume=True), post=post, get=fake_get) == 0
    assert len([c for c in post.calls if c[0].endswith("/api/chat")]) == 1
    assert all(v["done"] for v in st.read_annotations(tmp_path / "out.csv").values())


def test_evaluate_kappa(tmp_path):
    rows = write_input(tmp_path / "base.csv", n=4)
    def labelled(name, cols):
        out = [dict(r, **{c: ("1" if c == col else "") for c in st.TYPE_COLUMNS}) for r, col in zip(rows, cols)]
        (tmp_path / name).unlink(missing_ok=True)
        st.write_annotator_file(tmp_path / name, out)
    labelled("model.csv", ["obaveza", "obaveza", "uslov", "ostalo"])
    labelled("human.csv", ["obaveza", "uslov", "uslov", "ostalo"])
    args = argparse.Namespace(model_csv=str(tmp_path / "model.csv"), human_csv=str(tmp_path / "human.csv"),
                              out=str(tmp_path / "k.csv"), log=str(tmp_path / "e.log"))
    assert pa.cmd_evaluate(args) == 0
    with open(tmp_path / "k.csv", newline="", encoding="utf-8") as f:
        k = {r["column"]: r for r in csv.DictReader(f)}
    assert float(k["ostalo"]["kappa"]) == 1.0 and int(k["obaveza"]["positive_a"]) == 2
