from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "coverage_extension_collect_training_endpoint_stat",
    HERE / "collect_training_endpoint_stat.py",
)
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = collector
SPEC.loader.exec_module(collector)

PRODUCER_SPEC = importlib.util.spec_from_file_location(
    "coverage_extension_train_phase", HERE / "train_phase.py"
)
assert PRODUCER_SPEC and PRODUCER_SPEC.loader
producer = importlib.util.module_from_spec(PRODUCER_SPEC)
sys.modules[PRODUCER_SPEC.name] = producer
PRODUCER_SPEC.loader.exec_module(producer)


def _update() -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = [10, 11]
    suffix = list(range(100, 164))
    targets = [*suffix[1:], 164]
    target = {
        "prefix_ids": {"count": len(prefix), "sha256": collector.canonical(prefix)},
        "target_ids": {"sha256": collector.canonical(targets)},
        "continuation_ids": {"sha256": collector.canonical([*suffix, targets[-1]])},
    }

    def evidence(cached: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        consumed = suffix if cached else [*prefix, *suffix]
        digest = collector.canonical([consumed])
        proof = {
            "execution_kind": "cached_suffix" if cached else "native_full",
            "prefix_tokens": len(prefix),
            "cache_tokens_consumed": len(prefix) if cached else 0,
            "input_ids_sha256": digest,
            "consumed_input_ids": consumed,
            "target_ids": targets,
            "target_ids_sha256": collector.canonical([targets]),
        }
        trace = [{
            "model_id": "granite",
            "cache_present": cached,
            "input_ids_sha256": digest,
            "process_id": 42,
            "prefix_tokens_forwarded": 0 if cached else len(prefix),
            "used_native_prefix": not cached,
        }]
        return trace, proof

    teacher_trace, teacher_proof = evidence(False)
    mapped_trace, mapped_proof = evidence(True)
    row = {
        "step": 1,
        "epoch": 1,
        "case_id": "case-1",
        "phase_update": 1,
        "prior_updates": 2048,
        "cumulative_update": 2049,
        "objective": collector.OBJECTIVE,
        "ce": 1.0,
        "kl_native_to_mapped": 0.2,
        "normalized_prefix_cache_mse": 0.3,
        "loss": 0.2,
        "pre_clip_grad_norm": 1.0,
        "clip_norm": 1.0,
        "clip_applied": False,
        "clip_scale": 1.0,
        "input_cache_gradient_norm": 0.4,
        "input_cache_gradient_tensors": 80,
        "scored_tokens": 64,
        "target_ids_sha256": collector.canonical(targets),
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "teacher_forward_calls": 1,
        "mapped_forward_calls": 1,
        "source_mappings": 1,
        "optimizer_updates": 1,
        "source_frozen": True,
        "recipient_frozen": True,
        **collector.FLAGS,
    }
    return row, target


def test_update_contract_replays_new_phase_and_token_evidence() -> None:
    row, target = _update()
    collector.validate_training_update(
        row,
        {"step": 1, "epoch": 1, "case_id": "case-1", "render_checks": {"granite": target}},
    )


def test_actual_producer_update_serialization_roundtrips_consumer() -> None:
    expected, target = _update()
    measured = {
        key: value
        for key, value in expected.items()
        if key
        not in {
            "step",
            "epoch",
            "case_id",
            "phase_update",
            "prior_updates",
            "cumulative_update",
            *collector.FLAGS,
        }
    }
    observed = producer.training_update_row(
        {"step": 1, "epoch": 1, "case_id": "case-1"}, measured
    )
    assert observed == expected
    collector.validate_training_update(
        observed,
        {"step": 1, "epoch": 1, "case_id": "case-1", "render_checks": {"granite": target}},
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("phase_update", 2, "counters"),
        ("prior_updates", 0, "counters"),
        ("cumulative_update", 1, "counters"),
        ("input_cache_gradient_norm", 0.0, "gradients"),
    ],
)
def test_update_contract_rejects_phase_or_gradient_mutation(
    field: str, value: Any, message: str
) -> None:
    row, target = _update()
    row[field] = value
    with pytest.raises(ValueError, match=message):
        collector.validate_training_update(
            row,
            {"step": 1, "epoch": 1, "case_id": "case-1", "render_checks": {"granite": target}},
        )


def _source_view() -> tuple[dict[str, Any], list[dict[str, Any]], list[str], list[str], dict[str, Any]]:
    train_ids = [f"train-{index:04d}" for index in range(2048)]
    dev_ids = [f"dev-{index:02d}" for index in range(64)]
    records = [
        {
            "case_id": case_id,
            "study_split": "training",
            "file": {"path": f"/capture/train/{index:04d}.pt"},
        }
        for index, case_id in enumerate(train_ids)
    ] + [
        {
            "case_id": case_id,
            "study_split": "candidate_validation",
            "file": {"path": f"/capture/dev/{index:02d}.pt"},
        }
        for index, case_id in enumerate(dev_ids)
    ]
    binding = {"path": "/metadata/combined-manifest.json", "bytes": 9, "sha256": "a" * 64}
    operative = {
        "schema": "olmo-granite-coverage-extension-training-source-manifest/v1",
        "source_manifest": dict(binding),
        "records": records[:2048],
        "case_ids": train_ids,
        "cases": 2048,
        "dev_case_ids_excluded": dev_ids,
        "dev_paths_excluded": [row["file"]["path"] for row in records[2048:]],
        "source_only": True,
        **collector.FLAGS,
    }
    return operative, records, train_ids, dev_ids, binding


def test_training_source_view_excludes_all_dev_paths_without_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operative, records, train_ids, dev_ids, binding = _source_view()
    monkeypatch.setattr(Path, "stat", lambda _self: (_ for _ in ()).throw(AssertionError("I/O")))
    collector.validate_training_source_view(operative, records, train_ids, dev_ids, binding)

    operative["records"] = [*operative["records"][:-1], records[-1]]
    with pytest.raises(ValueError, match="operative TRAIN"):
        collector.validate_training_source_view(operative, records, train_ids, dev_ids, binding)


def test_remote_closure_is_metadata_first_and_hashes_only_new_endpoint() -> None:
    source = collector.REMOTE_CHECK
    compile(source, "<coverage-training-remote-check>", "exec")
    metadata = source.index("'phase':'prehash-metadata-validated'")
    source_stat = source.index("source_stats=[]")
    endpoint_hash = source.index("endpoint_binding=bind(endpoint_path)")
    assert metadata < source_stat < endpoint_hash
    assert "signal.alarm(600)" in source
    assert "new_endpoint_files_rehashed':1" in source
    assert "starting_checkpoint_rehashed':False" in source
    assert "source_files_rehashed':0" in source
    assert "dev_source_files_statted':0" in source
    assert "str(path) in dev_paths" in source
    assert "endpoint-04096" in source
    assert "endpoint-02048" in source
    assert "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE" in source
    assert "endpoint_stat_before=stat(endpoint_path)" in source
    assert "endpoint_stat_after=stat(endpoint_path)" in source
    assert "endpoint_stat_before!=endpoint_stat_after" in source
    assert "'endpoint_stat':endpoint_stat_after" in source


def test_endpoint_stat_closure_rejects_same_size_replacement(
    tmp_path: Path,
) -> None:
    endpoint = tmp_path / "endpoint.pt"
    endpoint.write_bytes(b"first")

    def identity(path: Path) -> dict[str, Any]:
        observed = path.stat()
        return {
            "path": str(path),
            "bytes": observed.st_size,
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "mtime_ns": observed.st_mtime_ns,
        }

    before = identity(endpoint)
    declared = {
        "path": str(endpoint),
        "bytes": 5,
        "sha256": collector.sha256(endpoint),
    }
    endpoint.unlink()
    endpoint.write_bytes(b"other")
    after = identity(endpoint)
    observed = {
        "path": str(endpoint),
        "bytes": 5,
        "sha256": collector.sha256(endpoint),
    }
    assert before["bytes"] == after["bytes"]
    assert (before["inode"], before["mtime_ns"]) != (
        after["inode"],
        after["mtime_ns"],
    )
    with pytest.raises(ValueError, match="endpoint identity changed"):
        collector.validate_endpoint_stat_closure(
            before, after, declared, observed
        )


def test_endpoint_stat_closure_accepts_unchanged_hashed_file(
    tmp_path: Path,
) -> None:
    endpoint = tmp_path / "endpoint.pt"
    endpoint.write_bytes(b"stable")
    observed_stat = endpoint.stat()
    identity = {
        "path": str(endpoint),
        "bytes": observed_stat.st_size,
        "device": observed_stat.st_dev,
        "inode": observed_stat.st_ino,
        "mtime_ns": observed_stat.st_mtime_ns,
    }
    binding = {
        "path": str(endpoint),
        "bytes": observed_stat.st_size,
        "sha256": collector.sha256(endpoint),
    }
    assert collector.validate_endpoint_stat_closure(
        identity, identity, binding, binding
    ) == identity


def test_main_uses_600_second_remote_bound_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "upload-manifest-v1.json").write_text('{"files": {}}')
    copied = tmp_path / "collect_training.py"
    copied.write_bytes((HERE / "collect_training_endpoint_stat.py").read_bytes())
    observed: dict[str, Any] = {}

    class Failure(RuntimeError):
        returncode = 7
        stdout = "out"
        stderr = "err"

    def remote(*args: Any, **kwargs: Any) -> Any:
        observed.update(args=args, kwargs=kwargs)
        raise Failure("remote failed")

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector, "__file__", str(copied))
    monkeypatch.setattr(
        collector.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=remote),
    )
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote/training-v1"))
    with pytest.raises(RuntimeError, match="remote closure failed"):
        collector.main()
    assert observed["kwargs"]["timeout"] == 600
    failure = json.loads((tmp_path / "training-collector-error-v2.json").read_text())
    assert failure["returncode"] == 7
    assert failure["stdout_tail"] == "out"
    assert failure["stderr_tail"] == "err"
