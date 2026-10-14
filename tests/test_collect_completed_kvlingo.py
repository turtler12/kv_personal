from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "results/paper-replication-20261008/collect_completed_kvlingo.py"
)
SPEC = spec_from_file_location("collect_completed_kvlingo", SCRIPT)
assert SPEC and SPEC.loader
COLLECT = module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECT)


def ready_snapshot():
    pipelines = {}
    jobs = {}
    for gpu in ("gpu0", "gpu1"):
        pipelines[gpu] = {
            "spec_sha256": COLLECT.PIPELINE_SPEC_SHA256[gpu], "complete": True,
            "phases": [{"name": name, "exit_code": 0, "missing_outputs": []}
                       for name in COLLECT.EXPECTED_PHASES[gpu]],
        }
        jobs[gpu] = {"exit": {"exit_code": 0}, "launch_error": None}
    return {"queue": {"spec_sha256": COLLECT.QUEUE_SPEC_SHA256,
                      "command": COLLECT.EXPECTED_QUEUE_COMMAND,
                      "phase": "complete", "exit_code": 0},
            "pipelines": pipelines, "jobs": jobs}


def test_terminal_state_requires_all_original_success_receipts() -> None:
    assert COLLECT.terminal_state(ready_snapshot()) == "ready"
    waiting = ready_snapshot()
    waiting["jobs"]["gpu1"]["exit"] = None
    assert COLLECT.terminal_state(waiting) == "waiting"
    failed = ready_snapshot()
    failed["jobs"]["gpu0"]["launch_error"] = {"error": "busy"}
    with pytest.raises(RuntimeError, match="admission/launch failed"):
        COLLECT.terminal_state(failed)
    failed = ready_snapshot()
    failed["queue"]["phase"] = "failed"
    failed["queue"]["exit_code"] = 1
    with pytest.raises(RuntimeError, match="aggregate queue failed"):
        COLLECT.terminal_state(failed)


def test_paired_summary_accepts_only_one_ulp_standard_error_drift() -> None:
    import math

    computed = {
        "item_mean": -0.17633674630261661,
        "item_standard_error": 0.016527604418921493,
        "paired_item_bootstrap_95_ci": [-0.20819112627986347, -0.14334470989761106],
    }
    remote = {**computed, "item_standard_error": 0.01652760441892149}
    COLLECT.compare_paired_summary(remote, computed)
    COLLECT.compare_paired_summary(computed, computed)
    two_ulps = math.nextafter(remote["item_standard_error"], -math.inf)
    with pytest.raises(ValueError, match="more than one ULP"):
        COLLECT.compare_paired_summary({**remote, "item_standard_error": two_ulps}, computed)
    with pytest.raises(ValueError, match="mean or bootstrap mismatch"):
        COLLECT.compare_paired_summary({**remote, "item_mean": 0.0}, computed)
    with pytest.raises(ValueError, match="mean or bootstrap mismatch"):
        COLLECT.compare_paired_summary({**remote, "paired_item_bootstrap_95_ci": [0.0, 0.0]}, computed)


class Bootstrap:
    @staticmethod
    def paired_bootstrap_ci(mapped, native, *, samples, seed):
        assert (samples, seed) == (10_000, 42)
        return [-0.5, 0.5]


def test_recompute_aggregate_uses_item_means_and_three_distinct_checkpoints(
    tmp_path: Path, monkeypatch,
) -> None:
    import json

    monkeypatch.setattr(COLLECT, "EXPECTED_ROWS", 2)
    runs = {}
    common = {"models": {"same": True}, "data": {"same": True},
              "code": {"same": True},
              "protocol": {"attention_backend": "sdpa", "decoding": "greedy",
                           "evaluation_seed": 42, "limit": None, "max_new_tokens": 1024,
                           "prompt_budget": 3072,
                           "prompt_version": "arc-challenge-zero-shot-label-v1"}}
    for seed, mapped in ((42, [0, 1]), (43, [1, 1]), (44, [1, 0])):
        run = tmp_path / str(seed)
        run.mkdir()
        runs[seed] = run
        identity = {**common, "checkpoint": {"sha256": f"sha-{seed}", "training_seed": seed}}
        (run / "arc-report.json").write_text(json.dumps(
            {"checkpoint_training_seed": seed, "identity": identity}))
        rows = [{"id": f"case-{i}", "case_sha256": f"hash-{i}", "answer_label": "A",
                 "correct": {"native": 1, "mapped": mapped[i]}} for i in range(2)]
        (run / "arc-predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
    result = COLLECT.recompute_aggregate(runs, Bootstrap)
    assert result["scores"]["mapped"]["per_seed_accuracy"] == {
        "42": 0.5, "43": 1.0, "44": 0.5}
    assert result["scores"]["mapped"]["item_mean_accuracy"] == pytest.approx(2 / 3)
    assert len(result["checkpoint_sha256s"]) == 3
    assert result["mapped_minus_native"]["paired_item_bootstrap_95_ci"] == [-0.5, 0.5]


def test_copied_evidence_rejects_mutated_launch_receipt(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import json

    snapshot = ready_snapshot()
    evidence = tmp_path / "evidence"
    aggregate_spec = b'{"aggregate":true}\n'
    aggregate_path = evidence / "specs/kvlingo-aggregate-after-v001.json"
    aggregate_path.parent.mkdir(parents=True)
    aggregate_path.write_bytes(aggregate_spec)
    monkeypatch.setattr(COLLECT, "QUEUE_SPEC_SHA256", hashlib.sha256(aggregate_spec).hexdigest())
    queue_path = evidence / "queues/kvlingo-aggregate-v001.json"
    queue_path.parent.mkdir(parents=True)
    queue_path.write_text(json.dumps(snapshot["queue"]))

    pipeline_hashes = {}
    for gpu in ("gpu0", "gpu1"):
        spec_bytes = f'{{"gpu":"{gpu}"}}\n'.encode()
        spec_path = evidence / f"specs/kvlingo-paper-{gpu}-v002.json"
        spec_path.write_bytes(spec_bytes)
        pipeline_hashes[gpu] = hashlib.sha256(spec_bytes).hexdigest()
        pipeline_path = evidence / f"runs/kvlingo-paper-{gpu}-v002/pipeline.json"
        pipeline_path.parent.mkdir(parents=True)
        pipeline_path.write_text(json.dumps(snapshot["pipelines"][gpu]))
        job = evidence / f"jobs/kvlingo-paper-{gpu}-v002"
        job.mkdir(parents=True)
        (job / "exit.json").write_text(json.dumps(snapshot["jobs"][gpu]["exit"]))
        command = list(COLLECT.EXPECTED_PIPELINE_COMMANDS[gpu])
        if gpu == "gpu1":
            command[-1] = "/tampered-output"
        (job / "launched.json").write_text(json.dumps({"command": command, "pid": 123}))
    monkeypatch.setattr(COLLECT, "PIPELINE_SPEC_SHA256", pipeline_hashes)

    with pytest.raises(ValueError, match="gpu1 launched command"):
        COLLECT.verify_copied_evidence(evidence, snapshot)
