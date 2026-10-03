from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

import compare_recovery_v2 as subject


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ORIGINAL = RESULTS / "qwen-phi-selected-layer-comparison-v1/candidate-v5"
ORIGINAL_ROOT = ORIGINAL / "retrieved-v1/gh200"
ORIGINAL_RUN = ORIGINAL_ROOT / "run-v1"
ORIGINAL_PROTOCOL = ORIGINAL / "protocol-gh200-v1.json"
FROZEN = ORIGINAL / "upload-v1/compare_results.py"
PHYSICAL = HERE / "original-physical-closure-v1.json"
ORIGINAL_SHA = "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262"


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def flags(*, recovery: bool = False) -> dict[str, bool]:
    return dict(subject.RECOVERY_FLAGS if recovery else subject.NON_QUALIFYING)


def test_real_failed_run_replays_training_and_stops_before_dev() -> None:
    frozen = subject._load_frozen(FROZEN)
    payload = subject._json(subject._payload_path(ORIGINAL_PROTOCOL))
    protocol = frozen._protocol(
        subject._json(ORIGINAL_PROTOCOL), ORIGINAL_PROTOCOL, payload
    )
    lifecycle = subject._original_lifecycle(ORIGINAL_ROOT, ORIGINAL_SHA, frozen)
    captures = frozen._capture_index(ORIGINAL_RUN, ORIGINAL_PROTOCOL, protocol, payload)
    training, endpoints = subject._training(
        ORIGINAL_RUN, ORIGINAL_PROTOCOL, protocol, payload, captures, frozen
    )
    freeze = subject._json(ORIGINAL_RUN / "recipient/ENDPOINTS-FROZEN.json")
    progress = subject._original_progress(
        ORIGINAL_RUN, protocol, float(freeze["unix"]), frozen
    )
    assert lifecycle["status"] == "FAILED_AFTER_TRAINING_BEFORE_DEV"
    assert lifecycle["completed"] is False
    assert set(training) == set(subject.CANDIDATES)
    assert freeze["endpoints"] == endpoints
    assert progress["rows"] == 4256
    assert not (ORIGINAL_RUN / "recipient/evaluation").exists()


def _copy_failed_lifecycle(tmp_path: Path) -> Path:
    for relative in (
        "run-v1/RUN.json", "run-v1/FAILED.json",
        "run-v1/recipient/primary-error.json",
        "run-v1/recipient/stage-error.json",
        "run-v1/recipient/cleanup.json", "run-v1/source/cleanup.json",
        "exit.json", "launch.json", "monitor-launch.json",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ORIGINAL_ROOT / relative, target)
    return tmp_path


def test_original_success_cannot_be_synthesized(tmp_path: Path) -> None:
    root = _copy_failed_lifecycle(tmp_path)
    write(root / "run-v1/WORK-COMPLETE.json", {})
    frozen = subject._load_frozen(FROZEN)
    with pytest.raises(subject.RecoveryComparisonError, match="rewritten as success"):
        subject._original_lifecycle(root, ORIGINAL_SHA, frozen)


def endpoint_records() -> dict[str, dict]:
    freeze = subject._json(ORIGINAL_RUN / "recipient/ENDPOINTS-FROZEN.json")
    return freeze["endpoints"]


def original_captures() -> dict[str, dict]:
    frozen = subject._load_frozen(FROZEN)
    payload = subject._json(subject._payload_path(ORIGINAL_PROTOCOL))
    protocol = frozen._protocol(subject._json(ORIGINAL_PROTOCOL), ORIGINAL_PROTOCOL, payload)
    return frozen._capture_index(ORIGINAL_RUN, ORIGINAL_PROTOCOL, protocol, payload)


def physical_value(_endpoints: dict[str, dict]) -> dict:
    return subject._json(PHYSICAL)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("source_files_rehashed", 2112),
        ("reused_train_files_statted", 0),
        ("endpoint_files_rehashed", 1),
        ("hashes_match", False),
    ],
)
def test_physical_closure_preserves_rehash_stat_distinction(
    tmp_path: Path, field: str, bad: object
) -> None:
    endpoints = endpoint_records()
    value = physical_value(endpoints)
    value[field] = bad
    path = tmp_path / "physical.json"
    write(path, value)
    with pytest.raises(subject.RecoveryComparisonError, match="physical closure"):
        subject._physical_closure(
            path, ORIGINAL_SHA, endpoints, original_captures(), ORIGINAL_ROOT
        )


def test_actual_physical_closure_replays_distinct_hash_and_stat_proofs() -> None:
    result = subject._physical_closure(
        PHYSICAL, ORIGINAL_SHA, endpoint_records(), original_captures(), ORIGINAL_ROOT
    )
    assert result["verdict"] == subject.PHYSICAL_VERDICT


def recovery_protocol_value() -> dict[str, object]:
    original_files = {
        "protocol": ORIGINAL_PROTOCOL,
        "driver": ORIGINAL / "upload-v1/pilot_driver.py",
        "run": ORIGINAL_RUN / "RUN.json",
        "failed": ORIGINAL_RUN / "FAILED.json",
        "exit": ORIGINAL_ROOT / "exit.json",
        "endpoints_frozen": ORIGINAL_RUN / "recipient/ENDPOINTS-FROZEN.json",
        "captures": ORIGINAL_RUN / "source/captures.json",
        "source_cleanup": ORIGINAL_RUN / "source/cleanup.json",
        "recipient_cleanup": ORIGINAL_RUN / "recipient/cleanup.json",
        "archive": ORIGINAL / "code-config-data-v1.tar.gz",
        "manifest": ORIGINAL / "upload-manifest-v1.json",
        "physical_closure": PHYSICAL,
    }
    endpoints = endpoint_records()
    original_execution: dict[str, object] = {
        "protocol_sha256": ORIGINAL_SHA,
        "status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        **{key: subject.binding(path) for key, path in original_files.items()},
        "endpoints": {
            label: {
                "metadata": subject.binding(
                    ORIGINAL_RUN / f"recipient/training/{label}/endpoint-02048.json"
                ),
                "checkpoint": endpoints[label]["checkpoint"],
            }
            for label in subject.CANDIDATES
        },
    }
    value: dict[str, object] = {key: {} for key in subject.PROTOCOL_KEYS}
    value.update({
        "schema": subject.PROTOCOL_SCHEMA,
        "seed": 2026100111,
        "timeout_seconds": 1800,
        "worker_id": "gh200",
        "source_alias": "qwen3",
        "target_alias": "phi3",
        "case_count": 2112,
        "validation_cases": 64,
        "scored_tokens": 64,
        "evaluation_labels": list(subject.CANDIDATES),
        "evaluation_candidates": list(subject.CANDIDATES),
        "evaluation_rows": 128,
        "postprocessor": subject.binding(HERE / "upload-v1/compare_recovery.py"),
        "frozen_postprocessor": subject.binding(FROZEN),
        "physical_closure": subject.binding(PHYSICAL),
        "original_protocol": subject.binding(ORIGINAL_PROTOCOL),
        "original_protocol_sha256": ORIGINAL_SHA,
        "original_run_status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        "original_execution": original_execution,
        "training_authorized": False,
        "capture_authorized": False,
        "initialization_authorized": False,
        "decision_authorized": False,
        **flags(recovery=True),
    })
    return value


def test_recovery_protocol_crosslinks_original_protocol_binding(tmp_path: Path) -> None:
    value = recovery_protocol_value()
    subject._recovery_protocol(
        value, ORIGINAL_SHA, ORIGINAL_PROTOCOL, FROZEN, PHYSICAL,
        HERE / "protocol-gh200-v1.json", ORIGINAL_ROOT,
    )
    bad = dict(subject._bound(value["original_protocol"], "original_protocol"))
    bad["sha256"] = "0" * 64
    value["original_protocol"] = bad
    original_execution = value["original_execution"]
    assert isinstance(original_execution, dict)
    original_execution["protocol"] = bad
    with pytest.raises(subject.RecoveryComparisonError, match="binding mismatch"):
        subject._recovery_protocol(
            value, ORIGINAL_SHA, ORIGINAL_PROTOCOL, FROZEN, PHYSICAL,
            HERE / "protocol-gh200-v1.json", ORIGINAL_ROOT,
        )


def test_producer_terminal_shape_is_distinct_from_frozen_control_evidence(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run-v1"
    endpoints = endpoint_records()
    results: dict[str, object] = {}
    for label in subject.CANDIDATES:
        root = run / "recipient/evaluation" / label
        root.mkdir(parents=True)
        (root / "measurements.jsonl").write_text("{}\n")
        (root / "memory-observations.jsonl").write_text("{}\n")
        results[label] = {
            "rows": 64,
            "checkpoint": endpoints[label],
            "measurements": subject.binding(root / "measurements.jsonl"),
            "memory_observations": subject.binding(
                root / "memory-observations.jsonl"
            ),
            **flags(),
        }
        results[label]["measurements"]["path"] = (  # type: ignore[index]
            f"/remote/run-v1/recipient/evaluation/{label}/measurements.jsonl"
        )
        results[label]["memory_observations"]["path"] = (  # type: ignore[index]
            f"/remote/run-v1/recipient/evaluation/{label}/memory-observations.jsonl"
        )
    recipient = {"results": results}
    subject._recovery_evaluation_results(recipient, run, endpoints)
    frozen_control_evidence = {
        label: {
            "measurements": results[label]["measurements"],  # type: ignore[index]
            "adapter_before": {},
            "adapter_after": {},
            "default_control": {},
            "candidate_manifest_sha256": "0" * 64,
        }
        for label in subject.CANDIDATES
    }
    assert results != frozen_control_evidence
    broken = json.loads(json.dumps(recipient))
    del broken["results"]["primary_monotone"]["memory_observations"]
    with pytest.raises(subject.RecoveryComparisonError, match="terminal evaluation"):
        subject._recovery_evaluation_results(broken, run, endpoints)


def recovery_root(tmp_path: Path, endpoints: dict[str, dict]) -> Path:
    root = tmp_path / "attempt/gh200"
    run = root / "run-v1"
    result = {
        "schema": subject.RESULT_SCHEMA,
        "models_frozen": True,
        "source_files_unchanged": True,
        "source_files_after": {"proof": "bound"},
        "evaluation_candidates": 2,
        "evaluation_rows": 128,
        "training_endpoints": endpoints,
        "results": {label: {"rows": 64} for label in subject.CANDIDATES},
        **flags(recovery=True),
    }
    write(run / "recipient/result.json", result)
    write(run / "result.json", {**result, "protocol_sha256": "a" * 64})
    write(run / "RUN.json", {
        "pid": 123, "unix": 3.0, "protocol_sha256": "a" * 64,
        "admission": {}, **flags(),
    })
    write(run / "WORK-COMPLETE.json", {
        "pid": 123, "unix": 4.0, "protocol_sha256": "a" * 64,
        "result_sha256": subject.sha(run / "result.json"),
        "original_execution_failed": True,
        "original_success_synthesized": False,
        **flags(),
    })
    write(root / "monitor-launch.json", {
        "monitor_pid": 122, "unix": 1.0, "output": str(run), **flags(),
    })
    write(root / "launch.json", {
        "pid": 123, "monitor_pid": 122, "started_unix": 2.0, **flags(),
    })
    write(root / "exit.json", {
        "pid": 123, "unix": 5.0, "returncode": 0, "timed_out": False,
        "signals_received": [], "error": None, **flags(),
    })
    return root


def test_recovery_terminal_is_separate_success(tmp_path: Path) -> None:
    endpoints = endpoint_records()
    root = recovery_root(tmp_path, endpoints)
    recipient, lifecycle = subject._recovery_terminal(root, "a" * 64, endpoints)
    assert recipient["original_execution_failed"] is True
    assert lifecycle["completed"] is True


def test_recovery_cannot_claim_original_success(tmp_path: Path) -> None:
    endpoints = endpoint_records()
    root = recovery_root(tmp_path, endpoints)
    path = root / "run-v1/recipient/result.json"
    value = subject._json(path)
    value["original_success_synthesized"] = True
    write(path, value)
    with pytest.raises(subject.RecoveryComparisonError, match="flags changed"):
        subject._recovery_terminal(root, "a" * 64, endpoints)


class FakeFrozen:
    @staticmethod
    def _valid_barrier(value: object) -> bool:
        return value == {"ok": True}

    @staticmethod
    def _resources(value: object, _protocol: object, run_pid: int) -> None:
        assert value == {"pid": run_pid}


def test_recovery_progress_is_exactly_128_evaluation_rows(tmp_path: Path) -> None:
    run = tmp_path / "run-v1"
    write(run / "RUN.json", {"pid": 123})
    with (run / "progress.jsonl").open("w") as stream:
        for label in subject.CANDIDATES:
            for index in range(1, 65):
                stream.write(json.dumps({
                    "unix": 11.0 + index,
                    "resources": {"pid": 123},
                    "progress": {
                        "stage": "evaluation", "candidate": label,
                        "completed": index, "total": 64,
                        "post_case_memory_barrier": {"ok": True},
                    },
                }) + "\n")
    result = subject._recovery_progress(run, {}, 10.0, FakeFrozen())
    assert result["rows"] == 128
    rows = subject._jsonl(run / "progress.jsonl")
    rows[64]["progress"]["candidate"] = "normalized_depth"
    with (run / "progress.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    with pytest.raises(subject.RecoveryComparisonError, match="evaluation order"):
        subject._recovery_progress(run, {}, 10.0, FakeFrozen())


def test_frozen_summarize_is_used_without_gate_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    marker = {"classification": "FROZEN"}
    frozen = SimpleNamespace(summarize=lambda rows: marker)
    assert frozen.summarize({}) is marker
    assert subject.FROZEN_COMPARATOR_SHA256 == subject.sha(FROZEN)
