from __future__ import annotations
import importlib.util
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

SCRIPT = Path(__file__).with_name("train_runner_v2.py")
SPEC = importlib.util.spec_from_file_location("train_runner_v2", SCRIPT)
assert SPEC and SPEC.loader
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)
DATA_SPEC = importlib.util.spec_from_file_location(
    "runner_data", Path(__file__).with_name("curriculum_data.py")
)
assert DATA_SPEC and DATA_SPEC.loader
DATA = importlib.util.module_from_spec(DATA_SPEC)
sys.modules[DATA_SPEC.name] = DATA
DATA_SPEC.loader.exec_module(DATA)


def schedule(per_bucket: int, label: str) -> list[dict[str, Any]]:
    cases = []
    for b in RUNNER.BUCKETS:
        for i in range(per_bucket):
            facts = [
                {"name": f"{label}-{i}-name-{j}", "color": f"color-{j}"}
                for j in range(8)
            ]
            pairs = sorted((fact["name"], fact["color"]) for fact in facts)
            cases.append(
                {
                    "id": f"{label}-{b}-{i}",
                    "base_id": f"{label}-{i}",
                    "base_facts_sha256": RUNNER.canonical_sha(pairs),
                    "facts": facts,
                    "bucket": b,
                    "answer": "red",
                    "wrong_answer": "blue",
                    "wrong_prefix": "wrong",
                }
            )
    return cases


def test_schedule_and_four_deterministic_permutations():
    train, dev = schedule(32, "train"), schedule(8, "dev")
    expanded = []
    for case in dev:
        for q in range(8):
            expanded.append(
                {
                    **case,
                    "id": f"{case['id']}-q{q}",
                    "evaluation_base_id": case["id"],
                    "evaluation_query_index": q,
                }
            )
    RUNNER.validate_case_schedule(train, dev, expanded)
    tampered = [dict(case) for case in train]
    tampered[0]["base_facts_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity hash"):
        RUNNER.validate_case_schedule(tampered, dev, expanded)
    order = RUNNER.make_epoch_order(128, 20261003)
    RUNNER.validate_epoch_order(order)
    assert (
        order == RUNNER.make_epoch_order(128, 20261003)
        and len({tuple(e) for e in order}) == 4
    )


def test_stage_timeouts_are_exactly_frozen():
    RUNNER.validate_stage_timeouts({"capture": 3600, "training": 43200})
    for invalid in (
        {"capture": 3599, "training": 43200},
        {"capture": 3600, "training": 43201},
        {"capture": 3600, "training": 43200, "extra": 1},
    ):
        with pytest.raises(ValueError, match="stage timeouts"):
            RUNNER.validate_stage_timeouts(invalid)


def test_selection_accuracy_nll_baseline_and_earliest_ties():
    rows = [
        {"step": 0, "accuracy": 0.5, "mean_gold_first_token_nll": 1.0},
        {"step": 128, "accuracy": 0.5, "mean_gold_first_token_nll": 1.0},
        {"step": 256, "accuracy": 0.5, "mean_gold_first_token_nll": 0.9},
        {"step": 384, "accuracy": 0.6, "mean_gold_first_token_nll": 2.0},
        {"step": 512, "accuracy": 0.6, "mean_gold_first_token_nll": 2.0},
    ]
    assert RUNNER.select_candidate(rows)["step"] == 384
    assert (
        RUNNER.select_candidate(
            [{**r, "accuracy": 0.5, "mean_gold_first_token_nll": 1.0} for r in rows]
        )["step"]
        == 0
    )
    for field, value in (
        ("accuracy", float("nan")),
        ("accuracy", float("inf")),
        ("accuracy", 1.01),
        ("mean_gold_first_token_nll", float("nan")),
        ("mean_gold_first_token_nll", -0.01),
    ):
        invalid = [dict(row) for row in rows]
        invalid[2][field] = value
        with pytest.raises(ValueError, match="metric"):
            RUNNER.select_candidate(invalid)


class FakeEval:
    def __init__(self, out, audit):
        self.args = SimpleNamespace(output=out)
        self.source_features = lambda *_: (torch.ones(1, 2, 3), 2, 2)
        self.calls = []
        self.audit = audit

    def evaluate(self, _cases, label, arms):
        arm = arms[0]
        maximum = float(self.source_features("x")[0].abs().max())
        self.calls.append((label, arm, maximum))
        if "sourcezero" in label:
            self.audit.append({"adapter_input_abs_max": maximum, "stage": "controls"})
        (self.args.output / f"{label}-rows.jsonl").write_text(
            json.dumps({"id": "dev-q0", "arm": arm, "answer": "red"}) + "\n"
        )
        return {arm: {"accuracy": 0.5, "mean_gold_first_token_nll": 1.0}}


def test_sourcezero_external_name_uses_internal_mapped(tmp_path):
    audit = [{"adapter_input_abs_max": 0.0, "stage": "x"}]
    exp = FakeEval(tmp_path, audit)
    state = {"stage": "", "arm": ""}
    cleanups = []
    result = RUNNER.evaluate_four_arms(exp, [{}], "controls", DATA, audit, state, cleanups.append)
    assert set(result) >= {"native", "mapped", "wrong_source", "sourcezero"}
    assert next(x for x in exp.calls if "sourcezero" in x[0])[1:] == ("mapped", 0.0)
    rows = [
        json.loads(line)
        for line in (tmp_path / "controls-combined-rows.jsonl").read_text().splitlines()
    ]
    sourcezero = next(row for row in rows if row["arm"] == "sourcezero")
    assert sourcezero["raw_arm"] == "mapped"
    assert cleanups == [f"controls-{arm}" for arm in ("native", "mapped", "wrong_source", "sourcezero")]


def test_capture_stage_records_verification_without_model_or_tensor_work(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    manifest = source / "capture-manifest.json"
    manifest.write_text('{"captures": []}\n')
    output = tmp_path / "new-stage"
    output.mkdir()
    receipt = {"verified": True, "captures": 128}
    def forbidden(*_args, **_kwargs):
        raise AssertionError("reuse stage must not construct models or write tensors")
    monkeypatch.setattr(RUNNER, "_experiment", forbidden)
    monkeypatch.setattr(torch, "save", forbidden)
    result = RUNNER.capture_stage({}, {"capture_reuse_root": source,
                                      "capture_reuse_receipt": receipt}, output)
    assert result["reused"] is True and result["gpu_used"] is False
    assert result["manifest_sha256"] == RUNNER.file_sha(manifest)
    assert result["receipt_sha256"] == RUNNER.file_sha(output / "capture-reuse-receipt.json")
    assert json.loads((output / "capture-reuse-receipt.json").read_text()) == receipt
    assert list(output.iterdir()) == [output / "capture-reuse-receipt.json"]


def test_target_forward_audit_requires_suffix_cache_and_batch_one():
    valid = [
        {
            "stage": "controls",
            "arm": "native",
            "batch_size": 1,
            "input_tokens": 100,
            "has_past_key_values": False,
            "cache_length": None,
        },
        {
            "stage": "update-00001",
            "arm": "mapped",
            "batch_size": 1,
            "input_tokens": 16,
            "has_past_key_values": True,
            "cache_length": 1027,
        },
    ]
    RUNNER.validate_target_forwards(valid)
    for change in (
        {"has_past_key_values": False, "cache_length": None},
        {"batch_size": 8},
        {"input_tokens": 1027},
    ):
        invalid = [valid[0], {**valid[1], **change}]
        with pytest.raises(ValueError, match="suffix/cache"):
            RUNNER.validate_target_forwards(invalid)

    RUNNER.validate_source_forwards(
        [{"stage": "update", "arm": "mapped", "batch_size": 1, "input_tokens": 1544}]
    )
    with pytest.raises(ValueError, match="source-only"):
        RUNNER.validate_source_forwards(
            [{"stage": "control", "arm": "native", "batch_size": 1, "input_tokens": 1}]
        )


def test_selection_evaluation_requires_declared_suffix_and_b1_cache(tmp_path):
    cases = [
        {
            "id": f"dev-{i}",
            "target_prefix_tokens": 90,
            "target_suffix_tokens": 2 + i % 2,
        }
        for i in range(256)
    ]
    rows = [
        {
            "case": case["id"],
            "arm": "mapped",
            "target_context_prefilled": False,
            "target_prefix_tokens": case["target_prefix_tokens"],
            "target_input_tokens": case["target_suffix_tokens"],
            "target_forward_lengths": [case["target_suffix_tokens"], 1],
        }
        for case in cases
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    forwards = [
        {
            "input_tokens": length,
            "batch_size": 1,
            "has_past_key_values": True,
            "cache_length": 90,
        }
        for row in rows
        for length in row["target_forward_lengths"]
    ]
    RUNNER.validate_selection_evaluation(cases, path, forwards)
    invalid_rows = [dict(row) for row in rows]
    invalid_rows[0]["target_input_tokens"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in invalid_rows))
    with pytest.raises(ValueError, match="suffix-only"):
        RUNNER.validate_selection_evaluation(cases, path, forwards)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    invalid_forwards = [dict(row) for row in forwards]
    invalid_forwards[0]["batch_size"] = 8
    with pytest.raises(ValueError, match="cache hook"):
        RUNNER.validate_selection_evaluation(cases, path, invalid_forwards)


def test_capture_shard_is_rehashed_on_every_access(tmp_path):
    shard = tmp_path / "shard.pt"
    shard.write_bytes(b"capture")
    entries = [
        {
            "path": "shard.pt",
            "bytes": shard.stat().st_size,
            "sha256": RUNNER.file_sha(shard),
        }
    ]
    assert RUNNER.load_verified_capture([{"ok": True}], entries, tmp_path, 0) == {
        "ok": True
    }
    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed on access"):
        RUNNER.load_verified_capture([{"ok": True}], entries, tmp_path, 0)


def test_capture_manifest_must_match_durable_capture_completion(tmp_path):
    RUNNER.json_write(tmp_path / "capture-manifest.json", {"captures": []})
    RUNNER.json_write(tmp_path / "DONE.json", {"manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="durable capture completion"):
        RUNNER._capture_sequence({"data_module": DATA}, tmp_path)


def test_seen_provenance_preserves_checkpoint_history_and_adds_swapped_variants():
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    exp = SimpleNamespace(
        seen_cases=["historical-case"], seen_prefixes=["historical-prefix"]
    )
    implementation = SimpleNamespace(digest=digest)
    case = {
        "prefix": "facts",
        "wrong_prefix": "swapped facts",
        "suffix": "question",
        "answer": "red",
        "wrong_answer": "blue",
    }
    RUNNER.merge_seen_provenance(exp, implementation, [case])
    assert {
        "historical-case",
        digest({"prefix": "facts", "suffix": "question", "answer": "red"}),
        digest({"prefix": "swapped facts", "suffix": "question", "answer": "blue"}),
    } <= set(exp.seen_cases)
    assert {"historical-prefix", digest("facts"), digest("swapped facts")} <= set(
        exp.seen_prefixes
    )


def test_two_stage_parent_aborts_and_requires_durable_records(tmp_path):
    calls = []
    admissions = []

    def child(stage, out, _fd):
        calls.append(stage)
        out.mkdir()
        if stage == "capture":
            RUNNER.json_write(out / "DONE.json", {})
            RUNNER.json_write(out / "exit.json", {"status": "done", "exit_code": 0})
            return 0
        return 7

    assert (
        RUNNER.orchestrate(
            tmp_path / "p.json",
            {"stage_timeouts_seconds": {"capture": 1, "training": 1}},
            tmp_path / "out",
            9,
            child,
            lambda _protocol, out: admissions.append(out.name)
            or {"disk_free_bytes": 1, "memory_free_percent": 100},
        )
        == 7
    )
    assert calls == ["capture", "training"] and (tmp_path / "out/FAILED.json").exists()
    assert admissions == ["capture", "training"]


def test_incremental_records_survive_later_failure(tmp_path):
    path = tmp_path / "records.jsonl"
    RUNNER.append_jsonl(path, {"step": 1})
    RUNNER.append_jsonl(path, {"step": 2})
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [
        1,
        2,
    ]
