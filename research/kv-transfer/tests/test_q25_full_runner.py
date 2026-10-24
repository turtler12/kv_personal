import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[3] / "campaign/q25-full-benchmark/runner.py"
SPEC = importlib.util.spec_from_file_location("q25_full_runner", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_four_frozen_arms_and_72b_can_run_last():
    arms = runner.select_arms(["native-72b", "native-3b", "transfer-3b-72b", "native-7b"])
    assert [arm.name for arm in arms] == list(runner.ARM_ORDER)
    transfer = arms[2]
    assert (transfer.source_model, transfer.model) == ("q25-3B", "q25-72B")
    assert (transfer.transfer_split, transfer.native_window, transfer.native_sink) == ("ctx", 128, 1)
    assert transfer.sweep == "sweeps/1018_g2n8_3b.json"
    assert runner.select_arms(["native-3b", "native-72b"])[-1].name == "native-72b"


def test_canonical_cases_smoke_and_duplicate_rejection(tmp_path):
    path = tmp_path / "cases.jsonl"
    write_jsonl(path, [
        {"exact_id": "a", "benchmark": "toy", "context": "ctx", "tail": "?", "label": 1},
        {"id": "b", "task": "toy", "prefix": "p", "probe": "q", "expected": "x"},
        {"id": "c", "prompt": "hello"},
    ])
    cases = runner.load_cases(path, smoke=2)
    assert [case["id"] for case in cases] == ["a", "b"]
    assert cases[0]["prefix"] + cases[0]["probe"] == "ctx?"
    assert cases[0]["schema_version"] == runner.CASE_SCHEMA
    assert "label" not in cases[0]["case_sha256"]
    write_jsonl(path, [{"id": "x", "prompt": "a"}, {"id": "x", "prompt": "b"}])
    with pytest.raises(ValueError, match="unique"):
        runner.load_cases(path)


def test_canonical_case_accepts_dataset_adapter_shape():
    case = runner.canonical_case({
        "case_id": "locomo:1", "dataset": "locomo", "context": "conversation",
        "query": "Who?", "expected_answer": "Alice", "answers": ["Alice"],
    }, 1)
    assert case["id"] == "locomo:1"
    assert case["expected"] == "Alice"


def test_atomic_resume_exact_pairing_and_no_reexecution(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    write_jsonl(cases_path, [{"id": "a", "prompt": "A"}, {"id": "b", "prompt": "B"}])
    cases = runner.load_cases(cases_path)
    arms = runner.select_arms(["native-3b", "native-7b"])
    calls = []

    def fake(name):
        def execute(case):
            calls.append((case["id"], name))
            return {"text": f"{name}:{case['id']}"}
        return execute

    runners = {arm.name: fake(arm.name) for arm in arms}
    output = tmp_path / "results.jsonl"
    rows = runner.run_campaign(cases, arms, output, runners, {"pin": "frozen"})
    expected = [("a", "native-3b"), ("b", "native-3b"), ("a", "native-7b"), ("b", "native-7b")]
    assert [(row["case_id"], row["arm"]) for row in rows] == expected
    assert calls == expected
    calls.clear()
    resumed = runner.run_campaign(cases, arms, output, runners, {"pin": "frozen"})
    assert resumed == rows
    assert calls == []
    assert all(row["provenance"]["pin"] == "frozen" for row in rows)


def test_resume_rejects_changed_case(tmp_path):
    case = runner.canonical_case({"id": "a", "prompt": "first"}, 1)
    arms = runner.select_arms(["native-3b"])
    output = tmp_path / "results.jsonl"
    runner.run_campaign([case], arms, output, {"native-3b": lambda _: {"ok": True}}, {})
    changed = runner.canonical_case({"id": "a", "prompt": "changed"}, 1)
    with pytest.raises(ValueError, match="case changed"):
        runner.run_campaign([changed], arms, output, {"native-3b": lambda _: {"ok": True}}, {})


def test_provenance_contains_immutable_model_and_artifact_pins(tmp_path):
    cases = tmp_path / "cases.jsonl"
    sweep = tmp_path / "sweep.json"
    cases.write_text('{}\n', encoding="utf-8")
    sweep.write_text('{"frozen":true}\n', encoding="utf-8")
    repo = Path(__file__).parents[3]
    prov = runner.provenance(repo, cases, sweep)
    assert len(prov["git_commit"]) == 40
    assert prov["cases_sha256"] == runner.sha256_file(cases)
    assert prov["sweep_sha256"] == runner.sha256_file(sweep)
    assert prov["no_test_label_tuning"] is True
    assert all(len(pin["revision"]) == 40 for pin in prov["models"].values())


def test_provenance_accepts_deployed_code_revision(tmp_path, monkeypatch):
    cases = tmp_path / "cases.jsonl"
    sweep = tmp_path / "sweep.json"
    cases.write_text('{}\n', encoding="utf-8")
    sweep.write_text('{"frozen":true}\n', encoding="utf-8")
    deployed = "a" * 40
    monkeypatch.setenv("Q25_FULL_CODE_REVISION", deployed)
    prov = runner.provenance(Path(__file__).parents[3], cases, sweep)
    assert prov["git_commit"] == deployed
    assert len(prov["repository_commit"]) == 40
