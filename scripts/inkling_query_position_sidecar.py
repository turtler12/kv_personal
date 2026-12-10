"""Recover question/teacher-continuation token positions without changing frozen inputs."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm.inkling_transfer import digest, file_digest
from scripts.inkling_quality_tokens import content_span, render
from scripts.inkling_ridge_fit import atomic_save


def contained_positions(offsets, start, stop):
    return [i for i, (lo, hi) in enumerate(offsets) if start <= lo < hi <= stop]


def capture_positions(job, overrides):
    ids = job["boundary"]["input_ids"]
    if job["uid"] not in overrides:
        return list(range(max(job["prefix_length"], len(ids) - 32), len(ids)))
    override = overrides[job["uid"]]
    assert override["input_ids_sha256"] == digest(ids) and override["prompt_tokens"] == len(ids)
    positions = override["positions"]
    assert positions == sorted(set(positions)) and 0 < len(positions) <= 32
    assert all(type(p) is int and job["prefix_length"] <= p < len(ids) for p in positions)
    assert override["reason"]
    return positions


def run(a):
    manifest = json.loads(a.tokenizer_manifest.read_text())["tokenizer_manifest"]["models"]["small"]
    for name in ("tokenizer.json", "chat_template.jinja"):
        assert file_digest(a.tokenizer / name) == manifest["files"][name]["sha256"]
    tok = Tokenizer.from_file(str(a.tokenizer / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    template = (a.tokenizer / "chat_template.jinja").read_text()
    plan = json.loads((a.inputs / "capture-plan.json").read_text())
    overrides = {}
    if a.query_overrides:
        document = json.loads(a.query_overrides.read_text())
        assert document["format"] == "inkling-verified-query-position-overrides-v1"
        overrides = {row["uid"]: row for row in document["items"]}
        assert len(overrides) == len(document["items"]) and set(overrides).issubset({j["uid"] for j in plan["items"]})
    questions = {r["uid"]: r for r in map(json.loads, (a.inputs / "questions.jsonl").read_text().splitlines())}
    rows = []
    for job in plan["items"]:
        row = questions[job["uid"]]
        base = render(job["messages"], template)
        first, _ = content_span(job["messages"], 0, template, base)
        q_start = first + len(row["context"]) + 2
        q_stop = q_start + len(row["question"])
        assert base[q_start:q_stop] == row["question"]
        continuation = row["teacher_forced_continuation"]
        full = base + continuation
        encoded = tok.encode(full, add_special_tokens=False)
        assert encoded.ids == job["boundary"]["input_ids"]
        assert digest(encoded.ids) == row["input_ids_sha256"]
        assert tok.decode(encoded.ids, skip_special_tokens=False) == full
        question = contained_positions(encoded.offsets, q_start, q_stop)
        answer = contained_positions(encoded.offsets, len(base), len(full))
        captured = set(capture_positions(job, overrides))
        available_question = sorted(captured.intersection(question))
        available_answer = sorted(captured.intersection(answer))
        rows.append(
            dict(
                uid=job["uid"],
                input_ids_sha256=row["input_ids_sha256"],
                split=row["split"],
                question_char_span=[q_start, q_stop],
                continuation_char_span=[len(base), len(full)],
                question_positions=question,
                continuation_positions=answer,
                requested_capture_positions=sorted(captured),
                available_question_positions=available_question,
                available_continuation_positions=available_answer,
                has_teacher_continuation=bool(continuation),
                balanced_coverage=bool(available_question and available_answer),
                query_position_override=overrides.get(job["uid"]),
            )
        )
    totals = dict(
        examples=len(rows),
        teacher_continuations=sum(r["has_teacher_continuation"] for r in rows),
        both_query_types=sum(r["balanced_coverage"] for r in rows),
        question_query_positions=sum(len(r["available_question_positions"]) for r in rows),
        continuation_query_positions=sum(len(r["available_continuation_positions"]) for r in rows),
        no_question_positions=sum(not r["available_question_positions"] for r in rows),
    )
    atomic_save(
        a.output,
        dict(
            format="inkling-original-query-position-sidecar-v1",
            rows=rows,
            totals=totals,
            input_manifest_sha256=file_digest(a.inputs / "manifest.json"),
            plan_sha256=plan["plan_sha256"],
            questions_sha256=file_digest(a.inputs / "questions.jsonl"),
            tokenizer_pin=manifest,
            tokenizer_manifest_sha256=file_digest(a.tokenizer_manifest),
            source_sha256=file_digest(Path(__file__)),
            actual_captured_positions_verified=False,
            query_override_sha256=file_digest(a.query_overrides) if a.query_overrides else None,
            policy="fully contained original tokens; boundary-crossing tokens excluded; no input changes",
        ),
    )
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "tokenizer", "tokenizer-manifest", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--query-overrides", type=Path)
    run(p.parse_args())
