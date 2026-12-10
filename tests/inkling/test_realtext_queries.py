import json

import pytest

from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_realtext_collect import validate_inputs
from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_realtext_queries import query, screen


def test_input_screen_catches_short_questions_but_never_uses_answers(tmp_path):
    short = "Which river flows through the ancient city near the northern mountains"
    long = " ".join(f"different{i}" for i in range(36))
    hidden_answer = " ".join(f"answer{i}" for i in range(36))
    docs = [{"prompt": "before " + s + " after"} for s in (short.upper(), long, hidden_answer)]
    plan = {
        "quality": {
            "manifest": {
                "items": [
                    {"uid": "short", "question": short, "gold": hidden_answer},
                    {"uid": "long", "context": long},
                ]
            }
        }
    }
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(plan))
    collisions, pins = screen(docs, [path])
    assert collisions == {0: {"short"}, 1: {"long"}}
    assert pins[str(path)] == file_digest(path)


def test_grounded_sentence_preserves_decimal_and_offset():
    sentence = "The report measures exactly 12.5 units across the eastern basin during the first survey."
    context = "Padding without sentence punctuation " * 5 + "\n" + sentence + "\n" + "Trailing material " * 18
    question, gold, offset, kind = query(context, 0, "web")
    assert gold == sentence and context[offset : offset + len(gold)] == gold
    assert kind == "quote_sentence" and "quote" in question


def test_capture_validator_rejects_cross_split_groups_and_changed_payload(tmp_path):
    rows = [
        dict(uid=s, split=s, input_ids_sha256=s, gold_token_span=[14, 16], source_units=[dict(group=s)])
        for s in ("fit", "calibration")
    ]
    jobs = [
        dict(uid=r["uid"], prefix_length=20, boundary=dict(input_ids_sha256=r["uid"], native_head_tokens=12))
        for r in rows
    ]
    plan = freeze_plan(
        dict(
            kind="quality",
            synthetic=False,
            split="training_capture",
            items=jobs,
            training_queries=dict(format="inkling-realtext-queries-v3", fit=["fit"], calibration=["calibration"]),
        )
    )
    (tmp_path / "capture-plan.json").write_text(json.dumps(plan))
    gold = tmp_path / "questions.jsonl"
    gold.write_text("\n".join(json.dumps(r) for r in rows))
    manifest = dict(
        format="inkling-realtext-queries-v3",
        plan_sha256=plan["plan_sha256"],
        questions_sha256=file_digest(gold),
        fit=1,
        calibration=1,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert len(validate_inputs(tmp_path)[2]) == 2
    rows[1]["source_units"] = rows[0]["source_units"]
    gold.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(AssertionError):
        validate_inputs(tmp_path)
    manifest["questions_sha256"] = file_digest(gold)
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        validate_inputs(tmp_path)


def test_window_requires_explicit_idle_host_lease(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import inkling_realtext_window as window

    with pytest.raises(AssertionError, match="handoff"):
        window.run(SimpleNamespace(root=tmp_path))
    (tmp_path / "LEASE_GRANTED").touch()
    monkeypatch.setattr(window, "processes", lambda: "123 other_gpu_job")
    with pytest.raises(AssertionError, match="another GPU workload"):
        window.run(SimpleNamespace(root=tmp_path))


def test_deadline_cleanup_only_targets_owned_containers(monkeypatch):
    from scripts import inkling_realtext_window as window

    calls = []

    def inspect(command, **kwargs):
        assert command[-2:] == ["--filter", "label=" + window.OWNER]
        return "owned1\nowned2\n"

    monkeypatch.setattr(window.subprocess, "check_output", inspect)
    monkeypatch.setattr(window.subprocess, "run", lambda command, **kwargs: calls.append(command))
    window.stop_owned()
    assert calls == [[*window.DOCKER, "stop", "-t", "10", "owned1", "owned2"]]


def test_realtext_reader_binds_capture_attempt_to_original_prompt(tmp_path):
    from types import SimpleNamespace

    import torch

    from scripts.inkling_realtext_data import load_doc

    uid, capture = "inkling-realtext-v3/fit/example", "inkling-realtext-v3/fit/example/capture/unique"
    kv = dict(
        uid=uid,
        prompt_sha256="prompt",
        prefix_length=2,
        token_ids=torch.arange(3),
        x=torch.zeros(2, 8704),
        y=torch.zeros(3, 16, 1024),
    )
    q = dict(
        uid=capture,
        input_ids_sha256="prompt",
        rank=0,
        purpose="train",
        all_query_heads=True,
        visits={v: {} for v in range(5, 48, 6)},
    )
    torch.save(kv, tmp_path / "dense.pt")
    folder = tmp_path / "queries" / "attempt"
    folder.mkdir(parents=True)
    torch.save(q, folder / "query.pt")
    receipt = dict(
        uid=uid,
        split="fit",
        queries=dict(
            uid=capture,
            original_uid=uid,
            prompt_sha256="prompt",
            directory="/result/query-shards/attempt",
            ranks=[dict(rank=r, file="query.pt", sha256=file_digest(folder / "query.pt")) for r in range(8)],
        ),
    )
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    doc = dict(
        id=uid,
        split="fit",
        input_ids_sha256="prompt",
        receipts=dict(file="receipt.json", sha256=file_digest(tmp_path / "receipt.json")),
        dense=dict(file="dense.pt", sha256=file_digest(tmp_path / "dense.pt")),
    )
    args = SimpleNamespace(data=tmp_path, queries=tmp_path / "queries")
    assert load_doc(args, doc, 0)[1]["uid"] == capture
    q["input_ids_sha256"] = "different-prompt"
    torch.save(q, folder / "query.pt")
    with pytest.raises(AssertionError):
        load_doc(args, doc, 0, verify=False)
