from __future__ import annotations

import importlib.util
import ast
import json
from pathlib import Path
import sys
import textwrap
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_training")
operate.ROOT = HERE  # type: ignore[attr-defined]
operate.REMOTE = Path("/remote/training-v1")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_training"] = operate
SPEC = importlib.util.spec_from_file_location(
    "coverage_extension_collect_training_endpoint_stat",
    HERE / "collect_training.py",
)
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = collector
SPEC.loader.exec_module(collector)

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
        "prior_updates": 1536,
        "cumulative_update": 1537,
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


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"clip_norm": 0.5}, "clip"),
        ({"clip_applied": "false"}, "clip"),
        ({"pre_clip_grad_norm": 2.0, "clip_applied": False, "clip_scale": 0.5}, "clip"),
        ({"pre_clip_grad_norm": 2.0, "clip_applied": True, "clip_scale": 1.0}, "clip"),
    ],
)
def test_update_contract_rejects_incoherent_clipping(
    changes: dict[str, Any], message: str
) -> None:
    row, target = _update()
    row.update(changes)
    with pytest.raises(ValueError, match=message):
        collector.validate_training_update(
            row,
            {"step": 1, "epoch": 1, "case_id": "case-1", "render_checks": {"granite": target}},
        )


def _source_view() -> tuple[dict[str, Any], list[dict[str, Any]], list[str], list[str], dict[str, Any]]:
    train_ids = [f"train-{index:04d}" for index in range(960)]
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
        "schema": "qwen-granite-coverage-960-training-source-manifest/v1",
        "source_manifest": dict(binding),
        "records": records[:960],
        "case_ids": train_ids,
        "cases": 960,
        "dev_case_ids_excluded": dev_ids,
        "dev_paths_excluded": [row["file"]["path"] for row in records[960:]],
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
    assert "endpoint-02496" in source
    assert "endpoint-01536" in source
    assert "seeded-untrained" in source
    assert "PASS_REPEAT_PASS_TRAINING_PHYSICAL_CLOSURE" in source
    assert "endpoint_stat_before=stat(endpoint_path)" in source
    assert "endpoint_stat_after=stat(endpoint_path)" in source
    assert "endpoint_stat_before!=endpoint_stat_after" in source
    assert "'endpoint_stat':endpoint_stat_after" in source
    assert "historical_checkpoint_files_rehashed':0" in source
    assert "endpoint_serialized_bytes_maximum" in source
    assert "any(end.get(k)!=launch.get(k) for k in launch)" in source
    assert "'alias':'qwen3'" in source
    assert "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553" in source
    assert "new_endpoint_files_rehashed')!=1" in source
    assert "qwen-granite-coverage-960-quartile-clarification/v1" in source
    assert "'group'" in source
    assert "'lr':1e-5" in source
    assert "'eps':1e-6" in source


def test_embedded_collector_top_keys_match_frozen_producer() -> None:
    producer_spec = importlib.util.spec_from_file_location(
        "repeat_pass_training_phase_contract", HERE / "training_phase.py"
    )
    assert producer_spec and producer_spec.loader
    producer = importlib.util.module_from_spec(producer_spec)
    producer_spec.loader.exec_module(producer)
    tree = ast.parse(collector.REMOTE_CHECK)
    top = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "top" for target in node.targets)
    )
    assert top == producer.TOP_KEYS
    assert {"prospective_inputs", "fresh_dev_cases", "fresh_dev_acceptance"} <= top


def test_embedded_prehash_identity_block_accepts_producer_schemas() -> None:
    source = collector.REMOTE_CHECK
    block = source[source.index("exact(identity,"):source.index("exact(tensor_inventory,")]
    stat = {
        "path": "/remote/endpoint.pt", "bytes": 7,
        "device": 1, "inode": 2, "mtime_ns": 3,
    }
    config = {
        "starting_checkpoint": {"path": stat["path"], "bytes": 7, "sha256": "a" * 64},
        "seeded_control_checkpoint": {"path": "/remote/seed.pt", "bytes": 8, "sha256": "b" * 64},
    }
    seed_stat = dict(stat, path="/remote/seed.pt", bytes=8, inode=4)
    seed_manifest = {"manifest_sha256": "c" * 64}
    identity = {
        "schema": "qwen-granite-repeat-pass-starting-checkpoint-identity/v1",
        "binding": config["starting_checkpoint"], "accepted": stat,
        "before": stat, "after": stat, "unchanged": True, **collector.FLAGS,
    }
    seed_identity = {
        "schema": "qwen-granite-repeat-pass-seeded-control-identity/v1",
        "binding": config["seeded_control_checkpoint"], "accepted": seed_stat,
        "before": seed_stat, "after": seed_stat, "adapter_manifest": seed_manifest,
        "unchanged": True, **collector.FLAGS,
    }
    namespace = {
        "identity": identity, "seed_identity": seed_identity, "config": config,
        "accepted_start_stat": stat, "accepted_seed_stat": seed_stat,
        "seed_manifest": seed_manifest, "FLAGS": collector.FLAGS,
        "exact": lambda *_args: None, "flags": lambda *_args: None,
        "RuntimeError": RuntimeError,
    }
    exec(compile(block, "<embedded-identity-block>", "exec"), namespace)
    identity["schema"] = "qwen-granite-coverage-960-starting-checkpoint-identity/v1"
    with pytest.raises(RuntimeError, match="starting checkpoint identity"):
        exec(compile(block, "<embedded-identity-block>", "exec"), namespace)


def test_embedded_training_block_enforces_clip_arithmetic() -> None:
    source = collector.REMOTE_CHECK
    block = textwrap.dedent(source[
        source.index(" applied=row.get('clip_applied')"):
        source.index(" case=indexed", source.index(" applied=row.get('clip_applied')"))
    ])
    row = {"pre_clip_grad_norm": 2.0, "clip_norm": 1.0, "clip_applied": True, "clip_scale": 0.5}
    namespace = {"row": row, "math": __import__("math"), "RuntimeError": RuntimeError}
    exec(compile(block, "<embedded-clip-block>", "exec"), namespace)
    row["clip_applied"] = False
    with pytest.raises(RuntimeError, match="clip evidence"):
        exec(compile(block, "<embedded-clip-block>", "exec"), namespace)


def test_collector_contract_matches_actual_accepted_prior_training() -> None:
    prior = HERE.parent.parent / "qwen-granite-coverage-960-v1/training-v1"
    acceptance = json.loads((prior / "training-independent-acceptance-v1.json").read_text())
    physical = json.loads((prior / "training-physical-closure-v1.json").read_text())
    endpoint = json.loads(
        (prior / "retrieved-training-v1/run-v1/training/adapter-endpoint-01536.json").read_text()
    )
    seeded = json.loads(
        (HERE.parent.parent / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/training/adapter-seeded-untrained.json").read_text()
    )
    assert acceptance["verdict"] == "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE"
    assert physical["new_endpoint_files_rehashed"] == 1
    assert endpoint["label"] == "endpoint-01536" and endpoint["step"] == 1536
    assert seeded["label"] == "seeded-untrained" and seeded["step"] == 0
    assert endpoint["checkpoint"] == physical["endpoint"]
    assert endpoint["checkpoint"]["path"] == physical["endpoint_stat"]["path"]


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


def test_historical_stat_closure_rejects_changed_inode_without_hashing() -> None:
    accepted = {
        "path": "/accepted/fit.pt",
        "bytes": 5,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    changed = {**accepted, "inode": 4}
    with pytest.raises(ValueError, match="historical tensor identity changed"):
        collector.validate_historical_stat_closure(accepted, changed, accepted)
    assert collector.validate_historical_stat_closure(
        accepted, accepted, accepted
    ) == accepted


def test_resource_row_requires_exact_child_owner_and_capacity() -> None:
    row = {
        "stage": "target-model-loaded",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": collector.CUDA["minimum_free_bytes"],
            "total_bytes": collector.CUDA["minimum_free_bytes"],
        },
        "host_memory": {
            "available_bytes": collector.CUDA["minimum_host_available_bytes"],
            "process_rss_bytes": 1,
        },
        "processes": [{"pid": 42, "used_bytes": 7}],
        "own_bytes": 7,
        "free_disk_bytes": collector.CUDA["disk_reserve_bytes"],
        "unix": 1.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 1,
    }
    collector.validate_resource_row(row, 42)
    row["processes"] = []
    row["own_bytes"] = 0
    with pytest.raises(ValueError, match="resource owners changed"):
        collector.validate_resource_row(row, 42)


def test_main_uses_600_second_remote_bound_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "upload-manifest-v1.json").write_text('{"files": {}}')
    copied = tmp_path / "collect_training.py"
    copied.write_bytes((HERE / "collect_training.py").read_bytes())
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
    with pytest.raises(RuntimeError, match="training closure failed"):
        collector.main()
    assert observed["kwargs"]["timeout"] == 600
    failure = json.loads((tmp_path / "training-collector-error-v1.json").read_text())
    assert failure["returncode"] == 7
    assert failure["stdout_tail"] == "out"
    assert failure["stderr_tail"] == "err"
