from __future__ import annotations

import importlib.util
import ast
import base64
import contextlib
import hashlib
import io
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
            "input_tokens": len(consumed),
            "scored_tokens": 64,
        }
        trace = [
            {
                "model_id": "granite",
                "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
                "cache_present": cached,
                "cache_seq_length": len(prefix) if cached else 0,
                "generated_native_prefix": not cached,
                "input_ids_sha256": digest,
                "input_tokens": len(consumed),
                "process_id": 42,
                "prefix_tokens_forwarded": 0 if cached else len(prefix),
                "purpose": (
                    "pure_kl_coverage_pure_kl_mapped"
                    if cached
                    else "pure_kl_coverage_pure_kl_teacher"
                ),
                "used_native_prefix": not cached,
            }
        ]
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
        {
            "step": 1,
            "epoch": 1,
            "case_id": "case-1",
            "render_checks": {"granite": target},
        },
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
            {
                "step": 1,
                "epoch": 1,
                "case_id": "case-1",
                "render_checks": {"granite": target},
            },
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
            {
                "step": 1,
                "epoch": 1,
                "case_id": "case-1",
                "render_checks": {"granite": target},
            },
        )


def test_update_contract_rejects_extra_or_incoherent_execution_proof() -> None:
    expected = {"step": 1, "epoch": 1, "case_id": "case-1"}
    row, target = _update()
    expected["render_checks"] = {"granite": target}
    row["teacher_full_prefix_proof"]["unreviewed"] = True
    with pytest.raises(ValueError, match="fields"):
        collector.validate_training_update(row, expected)

    row, target = _update()
    expected["render_checks"] = {"granite": target}
    row["mapped_forward_trace"][0]["cache_seq_length"] += 1
    with pytest.raises(ValueError, match="suffix"):
        collector.validate_training_update(row, expected)


def _source_view() -> tuple[
    dict[str, Any], list[dict[str, Any]], list[str], list[str], dict[str, Any]
]:
    train_ids = [f"train-{index:04d}" for index in range(960)]
    dev_ids = [f"dev-{index:02d}" for index in range(64)]
    records = [
        {
            "case_id": case_id,
            "study_split": "training",
            "provenance": "matched_fresh_new_source_capture",
            "file": {"path": f"/capture/train/{index:04d}.pt"},
        }
        for index, case_id in enumerate(train_ids)
    ] + [
        {
            "case_id": case_id,
            "study_split": "candidate_validation",
            "provenance": "matched_fresh_new_source_capture",
            "file": {"path": f"/capture/dev/{index:02d}.pt"},
        }
        for index, case_id in enumerate(dev_ids)
    ]
    binding = {
        "path": "/metadata/combined-manifest.json",
        "bytes": 9,
        "sha256": "a" * 64,
    }
    operative = {
        "schema": "qwen-granite-matched-fresh-coverage-training-source-manifest/v1",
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
    monkeypatch.setattr(
        Path, "stat", lambda _self: (_ for _ in ()).throw(AssertionError("I/O"))
    )
    collector.validate_training_source_view(
        operative, records, train_ids, dev_ids, binding
    )

    operative["records"] = [*operative["records"][:-1], records[-1]]
    with pytest.raises(ValueError, match="operative TRAIN"):
        collector.validate_training_source_view(
            operative, records, train_ids, dev_ids, binding
        )


def test_remote_closure_is_metadata_first_and_hashes_only_new_endpoint() -> None:
    source = collector.REMOTE_CHECK
    compile(source, "<coverage-training-remote-check>", "exec")
    metadata = source.index("'phase':'prehash-metadata-validated'")
    source_stat = source.index("source_stats=[]")
    endpoint_hash = source.index(
        "endpoint_binding,endpoint_stat_after=observe_new(endpoint_path)"
    )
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
    assert "PASS_MATCHED_FRESH_COVERAGE_TRAINING_PHYSICAL_CLOSURE" in source
    assert "endpoint_stat_before=stat(endpoint_path)" in source
    assert "def observe_new(path):" in source
    assert "endpoint_stat_before!=endpoint_stat_after" in source
    assert "'endpoint_stat':endpoint_stat_after" in source
    assert "historical_checkpoint_files_rehashed':0" in source
    assert "endpoint_serialized_bytes_maximum" in source
    assert "any(end.get(k)!=launch.get(k) for k in launch)" in source
    assert "'alias':'qwen3'" in source
    assert "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553" in source
    assert "new_endpoint_files_rehashed')!=1" in source
    assert (
        "qwen-granite-matched-fresh-coverage-data-independent-acceptance/v1" in source
    )
    assert "'group'" in source
    assert "'lr':1e-5" in source
    assert "'eps':1e-6" in source


def test_embedded_collector_top_keys_match_frozen_producer() -> None:
    producer_spec = importlib.util.spec_from_file_location(
        "matched_fresh_coverage_training_phase_contract", HERE / "training_phase.py"
    )
    assert producer_spec and producer_spec.loader
    producer = importlib.util.module_from_spec(producer_spec)
    producer_spec.loader.exec_module(producer)
    tree = ast.parse(collector.REMOTE_CHECK)
    top = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "top"
            for target in node.targets
        )
    )
    assert top == producer.TOP_KEYS
    assert {"prospective_inputs", "data", "data_acceptance"} <= top


def test_embedded_collector_requires_exact_six_field_tensor_budget() -> None:
    producer_spec = importlib.util.spec_from_file_location(
        "matched_fresh_budget_producer_contract", HERE / "training_phase.py"
    )
    assert producer_spec and producer_spec.loader
    producer = importlib.util.module_from_spec(producer_spec)
    producer_spec.loader.exec_module(producer)
    line = next(
        row
        for row in collector.REMOTE_CHECK.splitlines()
        if row.startswith("if config['models']!=")
    )
    config = {
        "models": {
            "source": {
                "alias": "qwen3",
                "identity": producer.SOURCE_IDENTITY,
                "artifact_manifest_sha256": producer.SOURCE_ARTIFACT,
                "load_dtype": "float16",
                "execution_dtype": "float32",
            },
            "target": {
                "alias": "granite",
                "identity": producer.TARGET_IDENTITY,
                "artifact_manifest_sha256": producer.TARGET_ARTIFACT,
                "load_dtype": "bfloat16",
                "execution_dtype": "float32",
            },
        },
        "dimensions": producer.DIMENSIONS,
        "training": {
            "updates": 960,
            "epochs": 1,
            "cases": 960,
            "objective": "pure_kl",
            "scored_tokens": 64,
            "prior_updates": 1536,
            "added_updates": 960,
            "cumulative_updates": 2496,
            "optimizer_steps": 960,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "endpoint_label": "fresh_coverage_endpoint_02496",
        },
        "tensor_budget": {
            "endpoint_bytes_maximum": 1 << 30,
            "endpoint_serialized_bytes_maximum": 308207968,
            "source_serialized_bytes_maximum": 140397055533,
            "study_serialized_bytes_maximum": 172609310253,
            "minimum_free_bytes": 172609310253,
            "disk_reserve_bytes": 30 << 30,
        },
    }
    namespace = {
        "config": config,
        "DIM": producer.DIMENSIONS,
        "training_contract": config["training"],
        "RuntimeError": RuntimeError,
    }
    exec(compile(line, "<embedded-budget-contract>", "exec"), namespace)
    del config["tensor_budget"]["source_serialized_bytes_maximum"]
    with pytest.raises(RuntimeError, match="training contract"):
        exec(compile(line, "<embedded-budget-contract>", "exec"), namespace)


def test_embedded_prehash_identity_block_accepts_producer_schemas() -> None:
    source = collector.REMOTE_CHECK
    block = source[
        source.index("exact(identity,") : source.index("exact(tensor_inventory,")
    ]
    stat = {
        "path": "/remote/endpoint.pt",
        "bytes": 7,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    config = {
        "starting_checkpoint": {"path": stat["path"], "bytes": 7, "sha256": "a" * 64},
        "seeded_control_checkpoint": {
            "path": "/remote/seed.pt",
            "bytes": 8,
            "sha256": "b" * 64,
        },
    }
    seed_stat = dict(stat, path="/remote/seed.pt", bytes=8, inode=4)
    seed_manifest = {"manifest_sha256": "c" * 64}
    identity = {
        "schema": "qwen-granite-matched-fresh-coverage-starting-checkpoint-identity/v1",
        "binding": config["starting_checkpoint"],
        "accepted": stat,
        "before": stat,
        "after": stat,
        "unchanged": True,
        **collector.FLAGS,
    }
    seed_identity = {
        "schema": "qwen-granite-matched-fresh-coverage-seeded-control-identity/v1",
        "binding": config["seeded_control_checkpoint"],
        "accepted": seed_stat,
        "before": seed_stat,
        "after": seed_stat,
        "adapter_manifest": seed_manifest,
        "unchanged": True,
        **collector.FLAGS,
    }
    namespace = {
        "identity": identity,
        "seed_identity": seed_identity,
        "config": config,
        "accepted_start_stat": stat,
        "accepted_seed_stat": seed_stat,
        "seed_manifest": seed_manifest,
        "FLAGS": collector.FLAGS,
        "exact": lambda *_args: None,
        "flags": lambda *_args: None,
        "RuntimeError": RuntimeError,
    }
    exec(compile(block, "<embedded-identity-block>", "exec"), namespace)
    identity["schema"] = "qwen-granite-coverage-960-starting-checkpoint-identity/v1"
    with pytest.raises(RuntimeError, match="starting checkpoint identity"):
        exec(compile(block, "<embedded-identity-block>", "exec"), namespace)


def test_embedded_training_block_enforces_clip_arithmetic() -> None:
    source = collector.REMOTE_CHECK
    block = textwrap.dedent(
        source[
            source.index(" applied=row.get('clip_applied')") : source.index(
                " case=indexed", source.index(" applied=row.get('clip_applied')")
            )
        ]
    )
    row = {
        "pre_clip_grad_norm": 2.0,
        "clip_norm": 1.0,
        "clip_applied": True,
        "clip_scale": 0.5,
    }
    namespace = {"row": row, "math": __import__("math"), "RuntimeError": RuntimeError}
    exec(compile(block, "<embedded-clip-block>", "exec"), namespace)
    row["clip_applied"] = False
    with pytest.raises(RuntimeError, match="clip evidence"):
        exec(compile(block, "<embedded-clip-block>", "exec"), namespace)


def test_embedded_optimizer_inventory_is_bound_to_accepted_manifest() -> None:
    source = collector.REMOTE_CHECK
    start = source.index("for label,value,step in (('optimizer step1'")
    end = source.index("exact(summary,", start)
    block = source[start:end]
    tensors = [
        {"name": "alpha", "shape": [40], "count": 40, "dtype": "float32"},
        {"name": "adapter.weight", "shape": [2, 3], "count": 6, "dtype": "float32"},
    ]

    def state(step: int) -> dict[str, Any]:
        return {
            "schema": "qwen-granite-matched-fresh-coverage-optimizer-state/v1",
            "parameters": 2,
            "expected_step": step,
            "rows": [
                {"name": row["name"], "shape": row["shape"], "step": float(step)}
                for row in tensors
            ],
            "group": {
                "lr": 1e-5,
                "eps": 1e-6,
                "weight_decay": 0.01,
                "foreach": False,
                "betas": [0.9, 0.999],
            },
            **collector.FLAGS,
        }

    namespace = {
        "optimizer": state(1),
        "optimizer_final": state(960),
        "start_manifest": {"tensors": tensors},
        "FLAGS": collector.FLAGS,
        "exact": lambda value, keys, _label: (
            None if set(value) == set(keys) else (_ for _ in ()).throw(RuntimeError())
        ),
        "flags": lambda *_args: None,
        "RuntimeError": RuntimeError,
    }
    exec(compile(block, "<embedded-optimizer-block>", "exec"), namespace)
    namespace["optimizer"]["rows"][0]["name"] = "coherently.wrong"
    namespace["optimizer_final"]["rows"][0]["name"] = "coherently.wrong"
    with pytest.raises(RuntimeError, match="optimizer step1"):
        exec(compile(block, "<embedded-optimizer-block>", "exec"), namespace)


def test_collector_contract_matches_actual_accepted_prior_training() -> None:
    prior = HERE.parent.parent / "qwen-granite-coverage-960-v1/training-v1"
    acceptance = json.loads(
        (prior / "training-independent-acceptance-v1.json").read_text()
    )
    physical = json.loads((prior / "training-physical-closure-v1.json").read_text())
    endpoint = json.loads(
        (
            prior / "retrieved-training-v1/run-v1/training/adapter-endpoint-01536.json"
        ).read_text()
    )
    seeded = json.loads(
        (
            HERE.parent.parent
            / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/training/adapter-seeded-untrained.json"
        ).read_text()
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
        collector.validate_endpoint_stat_closure(before, after, declared, observed)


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
    assert (
        collector.validate_endpoint_stat_closure(identity, identity, binding, binding)
        == identity
    )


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
    assert (
        collector.validate_historical_stat_closure(accepted, accepted, accepted)
        == accepted
    )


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
    negative = {**row, "processes": [{"pid": -42, "used_bytes": 7}]}
    with pytest.raises(ValueError, match="process rows"):
        collector.validate_resource_row(negative, -42)
    row["processes"] = []
    row["own_bytes"] = 0
    with pytest.raises(ValueError, match="resource owners changed"):
        collector.validate_resource_row(row, 42)


def test_main_uses_600_second_remote_bound_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    staged = tmp_path / "stage"
    staged.mkdir()
    files = {}
    for name in collector.EXPECTED_INSTALL_NAMES:
        path = staged / name
        path.write_bytes(
            (HERE / "collect_training.py").read_bytes()
            if name == "collect_training.py"
            else b"staged\n"
        )
        files[name] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": collector.sha256(path),
        }
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": "/remote/training-v1/code-v1",
                "contains_tensors": False,
                "files": files,
            }
        )
    )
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


def _remote_payload(
    remote_root: Path, installed: dict[str, str]
) -> tuple[bytes, dict[str, bytes]]:
    metadata = {
        name: (f"{name}\r\n".encode() if name.endswith(".log") else b"{}\r\n")
        for name in collector.METADATA_NAMES
    }

    def binding(path: Path, raw: bytes) -> dict[str, Any]:
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    attempt = remote_root / "attempt-v1"
    stat_identity = {
        "path": "/capture/source.pt",
        "bytes": 1,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    endpoint_raw = b"endpoint"
    endpoint_path = attempt / "run-v1/training/adapter-endpoint-02496.pt"
    endpoint = binding(endpoint_path, endpoint_raw)
    metadata["run-v1/training/adapter-endpoint-02496.json"] = (
        json.dumps({"checkpoint": endpoint}, sort_keys=True) + "\n"
    ).encode()
    endpoint_stat = {
        "path": str(endpoint_path),
        "bytes": len(endpoint_raw),
        "device": 1,
        "inode": 4,
        "mtime_ns": 5,
    }
    file_bindings = {
        name: binding(attempt / name, raw) for name, raw in metadata.items()
    }
    closure = {
        "schema": "qwen-granite-matched-fresh-coverage-training-physical-closure/v1",
        "verdict": "PASS_MATCHED_FRESH_COVERAGE_TRAINING_PHYSICAL_CLOSURE",
        "unix": 1.0,
        "config": {
            "path": str(remote_root / "code-v1/protocol-gh200-v1.json"),
            "bytes": 2,
            "sha256": installed["protocol-gh200-v1.json"],
        },
        "result": file_bindings["run-v1/result.json"],
        "work": file_bindings["run-v1/WORK-COMPLETE.json"],
        "exit": file_bindings["exit.json"],
        "installed": installed,
        "prehash_metadata_validated": True,
        "source_files_statted": 960,
        "dev_source_files_statted": 0,
        "source_stat_identities": [
            dict(
                stat_identity, path=f"/capture/source-{index:04d}.pt", inode=index + 10
            )
            for index in range(960)
        ],
        "source_files_rehashed": 0,
        "starting_checkpoint_statted": True,
        "starting_checkpoint_stat": dict(stat_identity, path="/checkpoints/start.pt"),
        "starting_checkpoint_rehashed": False,
        "seeded_control_statted": True,
        "seeded_control_stat": dict(stat_identity, path="/checkpoints/seed.pt"),
        "seeded_control_rehashed": False,
        "historical_checkpoint_files_rehashed": 0,
        "new_endpoint_files_rehashed": 1,
        "endpoint": endpoint,
        "endpoint_stat": endpoint_stat,
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "external_owner_baseline": [],
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": file_bindings,
        **collector.FLAGS,
    }
    response = {
        "files": {
            name: base64.b64encode(raw).decode("ascii")
            for name, raw in metadata.items()
        },
        "closure": closure,
    }
    return json.dumps(response, sort_keys=True).encode(), metadata


def _stage_manifest(tmp_path: Path) -> dict[str, str]:
    stage = tmp_path / "stage"
    stage.mkdir()
    files: dict[str, Any] = {}
    installed: dict[str, str] = {}
    for name in collector.EXPECTED_INSTALL_NAMES:
        path = stage / name
        raw = (
            (HERE / "collect_training.py").read_bytes()
            if name == "collect_training.py"
            else (name + "\n").encode()
        )
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        installed[name] = digest
        files[name] = {"path": str(path), "bytes": len(raw), "sha256": digest}
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": "/remote/training-v1/code-v1",
                "contains_tensors": False,
                "files": files,
            }
        )
    )
    return installed


def test_decoder_preserves_remote_attempt_relative_raw_bytes(tmp_path: Path) -> None:
    installed = {name: "a" * 64 for name in collector.EXPECTED_INSTALL_NAMES}
    response, expected = _remote_payload(Path("/remote/training-v1"), installed)
    decoded, closure = collector.decode_remote_payload(
        response, installed, Path("/remote/training-v1")
    )
    assert decoded == expected
    assert decoded["run.log"].endswith(b"\r\n")
    assert closure["files"]["run-v1/result.json"]["path"].endswith(
        "/attempt-v1/run-v1/result.json"
    )

    payload = json.loads(response)
    payload["closure"]["files"]["run-v1/result.json"]["path"] = (
        "/remote/training-v1/run-v1/result.json"
    )
    with pytest.raises(ValueError, match="metadata transport changed"):
        collector.decode_remote_payload(
            json.dumps(payload).encode(), installed, Path("/remote/training-v1")
        )


@pytest.mark.parametrize("binding", ["result", "work", "exit"])
def test_decoder_rejects_detached_metadata_binding(binding: str) -> None:
    installed = {name: "a" * 64 for name in collector.EXPECTED_INSTALL_NAMES}
    response, _ = _remote_payload(Path("/remote/training-v1"), installed)
    payload = json.loads(response)
    payload["closure"][binding]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="metadata binding"):
        collector.decode_remote_payload(
            json.dumps(payload).encode(), installed, Path("/remote/training-v1")
        )


def test_decoder_rejects_detached_endpoint_and_nonpositive_task_pid() -> None:
    installed = {name: "a" * 64 for name in collector.EXPECTED_INSTALL_NAMES}
    response, _ = _remote_payload(Path("/remote/training-v1"), installed)
    payload = json.loads(response)
    payload["closure"]["endpoint"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="endpoint closure binding"):
        collector.decode_remote_payload(
            json.dumps(payload).encode(), installed, Path("/remote/training-v1")
        )

    payload = json.loads(response)
    payload["closure"]["task_pids_absent"] = [-11, 12]
    with pytest.raises(ValueError, match="physical closure evidence"):
        collector.decode_remote_payload(
            json.dumps(payload).encode(), installed, Path("/remote/training-v1")
        )


def test_actual_remote_transport_suffix_round_trips_through_local_decoder(
    tmp_path: Path,
) -> None:
    remote_root = tmp_path / "remote-training"
    attempt = remote_root / "attempt-v1"
    run = attempt / "run-v1"
    code = remote_root / "code-v1"
    code.mkdir(parents=True)
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_bytes(b"{}\n")
    installed = {
        name: (
            hashlib.sha256(b"{}\n").hexdigest()
            if name == config_path.name
            else "a" * 64
        )
        for name in collector.EXPECTED_INSTALL_NAMES
    }
    for name in collector.METADATA_NAMES:
        path = attempt / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{name}\r\n".encode() if name.endswith(".log") else b"{}\r\n")
    endpoint_path = run / "training/adapter-endpoint-02496.pt"
    endpoint_path.parent.mkdir(parents=True, exist_ok=True)
    endpoint_path.write_bytes(b"new endpoint")

    def bind(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    endpoint_binding = bind(endpoint_path)
    (run / "training/adapter-endpoint-02496.json").write_text(
        json.dumps({"checkpoint": endpoint_binding}, sort_keys=True) + "\n"
    )

    def physical(path: Path, inode: int) -> dict[str, Any]:
        return {
            "path": str(path),
            "bytes": 1,
            "device": 1,
            "inode": inode,
            "mtime_ns": 3,
        }

    source_rows: dict[str, Any] = {}
    schedule: list[dict[str, Any]] = []
    observed: dict[str, dict[str, Any]] = {}
    for index in range(960):
        case_id = f"train-{index:04d}"
        path = Path(f"/capture/source-{index:04d}.pt")
        row = {"case_id": case_id, "file": {"path": str(path)}}
        source_rows[case_id] = row
        schedule.append({"case_id": case_id})
        observed[str(path)] = physical(path, index + 10)
        row["stat_identity"] = observed[str(path)]
    init_path, seed_path = Path("/checkpoints/start.pt"), Path("/checkpoints/seed.pt")
    init_stat, seed_stat = physical(init_path, 2000), physical(seed_path, 2001)
    observed[str(init_path)] = init_stat
    observed[str(seed_path)] = seed_stat

    def observe_new(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        current = path.stat()
        return bind(path), {
            "path": str(path),
            "bytes": current.st_size,
            "device": current.st_dev,
            "inode": current.st_ino,
            "mtime_ns": current.st_mtime_ns,
        }

    def stat_identity(path: Path) -> dict[str, Any]:
        if str(path) in observed:
            return observed[str(path)]
        current = path.stat()
        return {
            "path": str(path),
            "bytes": current.st_size,
            "device": current.st_dev,
            "inode": current.st_ino,
            "mtime_ns": current.st_mtime_ns,
        }

    source = collector.REMOTE_CHECK
    tail = source[source.index("metadata={};metadata_bindings={}") :]
    output = io.StringIO()
    namespace = {
        "base64": base64,
        "hashlib": hashlib,
        "json": json,
        "pathlib": __import__("pathlib"),
        "signal": __import__("signal"),
        "sys": sys,
        "time": __import__("time"),
        "parent": attempt,
        "run": run,
        "config_path": config_path,
        "installed": installed,
        "bind": bind,
        "stat": stat_identity,
        "observe_new": observe_new,
        "schedule": schedule,
        "source_rows": source_rows,
        "dev_paths": set(),
        "config": {
            "starting_checkpoint": {"path": str(init_path)},
            "seeded_control_checkpoint": {"path": str(seed_path)},
            "tensor_budget": {
                "endpoint_bytes_maximum": 1 << 20,
                "endpoint_serialized_bytes_maximum": 1 << 20,
            },
        },
        "accepted_start_stat": init_stat,
        "accepted_seed_stat": seed_stat,
        "identity": {"accepted": init_stat, "before": init_stat, "after": init_stat},
        "seed_identity": {
            "accepted": seed_stat,
            "before": seed_stat,
            "after": seed_stat,
        },
        "endpoint": {"checkpoint": endpoint_binding},
        "pids": {11, 12},
        "CUDA": {"external_owner_baseline": []},
        "FLAGS": collector.FLAGS,
        "snapshot": lambda path: path.read_bytes(),
    }
    with contextlib.redirect_stdout(output):
        exec(compile(tail, "<actual-remote-transport-suffix>", "exec"), namespace)
    raw_response = output.getvalue().encode()
    decoded, closure = collector.decode_remote_payload(
        raw_response, installed, remote_root
    )
    assert len(decoded) == 25
    assert decoded["run.log"].endswith(b"\r\n")
    assert closure["new_endpoint_files_rehashed"] == 1
    assert closure["source_files_rehashed"] == 0


def test_local_publication_retry_uses_persisted_response_without_remote_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installed = _stage_manifest(tmp_path)
    response, _ = _remote_payload(Path("/remote/training-v1"), installed)
    remote_calls = 0

    def remote(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal remote_calls
        remote_calls += 1
        return SimpleNamespace(stdout=response.decode())

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote/training-v1"))
    monkeypatch.setattr(
        collector.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    original_publish = collector.publish_exclusive
    failed = False

    def fail_receipt(path: Path, raw: bytes) -> None:
        nonlocal failed
        if path.name == "training-physical-closure-v1.json" and not failed:
            failed = True
            raise OSError("injected receipt failure")
        original_publish(path, raw)

    monkeypatch.setattr(collector, "publish_exclusive", fail_receipt)
    with pytest.raises(OSError, match="receipt failure"):
        collector._collect()
    assert remote_calls == 1
    assert (tmp_path / "training-collector-response-v1.json").is_file()
    assert not (tmp_path / "retrieved-training-v1").exists()

    monkeypatch.setattr(collector, "publish_exclusive", original_publish)
    collector._collect()
    assert remote_calls == 1
    assert len(list((tmp_path / "retrieved-training-v1").rglob("*.*"))) == 25
    assert (tmp_path / "training-physical-closure-v1.json").is_file()


def test_directory_publication_is_kernel_exclusive(tmp_path: Path) -> None:
    destination = tmp_path / "retrieved-training-v1"
    destination.mkdir()
    marker = destination / "other-publisher"
    marker.write_text("owned elsewhere")
    with pytest.raises(OSError):
        collector.publish_metadata_tree(destination, {"run.log": b"local\r\n"})
    assert marker.read_text() == "owned elsewhere"
    assert not list(tmp_path.glob(".training-metadata-*"))


def test_remote_snapshot_bytes_are_reused_after_same_size_replacement(
    tmp_path: Path,
) -> None:
    source = collector.REMOTE_CHECK
    block = source[source.index("snapshot_cache={}") : source.index("def exact(")]
    namespace = {
        "os": __import__("os"),
        "statmod": __import__("stat"),
        "json": json,
        "RuntimeError": RuntimeError,
    }
    exec(compile(block, "<deployed-snapshot-cache>", "exec"), namespace)
    path = tmp_path / "result.json"
    path.write_bytes(b'{"value":1}\n')
    original = namespace["snapshot"](path)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"value":2}\n')
    replacement.replace(path)
    assert namespace["snapshot"](path) == original
    assert path.read_bytes() != original
    assert "raw=snapshot(path)" in source
    assert "raw=path.read_bytes()" not in source


def test_actual_directory_publication_race_preserves_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "retrieved-training-v1"
    real_rename = collector.rename_directory_exclusive
    competitor: list[tuple[int, int]] = []

    def race_at_rename(source: Path, target: Path) -> None:
        target.mkdir()
        observed = target.stat()
        competitor.append((observed.st_dev, observed.st_ino))
        real_rename(source, target)

    monkeypatch.setattr(collector, "rename_directory_exclusive", race_at_rename)
    with pytest.raises(FileExistsError):
        collector.publish_metadata_tree(destination, {"run.log": b"new\n"})
    assert (destination.stat().st_dev, destination.stat().st_ino) == competitor[0]
    assert list(destination.iterdir()) == []


def test_publication_swap_is_not_owned_or_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "retrieved-training-v1"
    displaced = tmp_path / "displaced"
    real_rename = collector.rename_directory_exclusive

    def swap_after_rename(source: Path, target: Path) -> None:
        real_rename(source, target)
        target.rename(displaced)
        target.mkdir()

    monkeypatch.setattr(collector, "rename_directory_exclusive", swap_after_rename)
    with pytest.raises(RuntimeError, match="was replaced"):
        collector.publish_metadata_tree(destination, {"run.log": b"ours\n"})
    assert destination.is_dir() and list(destination.iterdir()) == []
    assert displaced.joinpath("run.log").read_bytes() == b"ours\n"


def test_rollback_preserves_replaced_directory(tmp_path: Path) -> None:
    destination = tmp_path / "retrieved-training-v1"
    owned = collector.publish_metadata_tree(destination, {"run.log": b"ours\n"})
    displaced = tmp_path / "displaced"
    destination.rename(displaced)
    destination.mkdir()
    competitor = destination.stat()
    with pytest.raises(RuntimeError, match="unowned"):
        collector.rollback_published_tree(destination, owned)
    observed = destination.stat()
    assert (observed.st_dev, observed.st_ino) == (
        competitor.st_dev,
        competitor.st_ino,
    )
    assert displaced.joinpath("run.log").read_bytes() == b"ours\n"


def test_embedded_resource_validators_reject_capacity_and_owner_tampering() -> None:
    source = collector.REMOTE_CHECK
    block = source[source.index("def exact(") : source.index("def canonical(")]
    namespace = {
        "CUDA": collector.CUDA,
        "math": __import__("math"),
        "RuntimeError": RuntimeError,
    }
    exec(compile(block, "<deployed-resource-validators>", "exec"), namespace)
    admission = {
        "schema": "qwen-granite-matched-fresh-coverage-training-admission/v1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": collector.CUDA["minimum_free_bytes"],
            "total_bytes": collector.CUDA["minimum_free_bytes"] + 1,
        },
        "host_memory": {
            "available_bytes": collector.CUDA["minimum_host_available_bytes"],
            "process_rss_bytes": 1,
        },
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 200 << 30,
        "unix": 2.0,
    }
    namespace["admissionproof"](admission, 100 << 30)
    row = {
        "stage": "target-model-loaded",
        "gpu": dict(admission["gpu"]),
        "host_memory": dict(admission["host_memory"]),
        "processes": [{"pid": 42, "used_bytes": 2}],
        "own_bytes": 2,
        "free_disk_bytes": collector.CUDA["disk_reserve_bytes"],
        "unix": 3.0,
        "allocated_bytes": 1,
        "reserved_bytes": 2,
        "peak_allocated_bytes": 2,
        "peak_reserved_bytes": 2,
    }
    namespace["resourceproof"](row, 42, admission["gpu"]["total_bytes"])
    row["processes"].append({"pid": 42, "used_bytes": 0})
    with pytest.raises(RuntimeError, match="owners"):
        namespace["resourceproof"](row, 42, admission["gpu"]["total_bytes"])
    row["processes"] = [{"pid": 42, "used_bytes": 2}]
    row["reserved_bytes"] = 0
    with pytest.raises(RuntimeError, match="capacity"):
        namespace["resourceproof"](row, 42, admission["gpu"]["total_bytes"])
    row["reserved_bytes"] = 2
    row["processes"] = [{"pid": -42, "used_bytes": 2}]
    with pytest.raises(RuntimeError, match="owners"):
        namespace["resourceproof"](row, -42, admission["gpu"]["total_bytes"])
    admission["gpu"]["free_bytes"] = admission["gpu"]["total_bytes"] + 1
    with pytest.raises(RuntimeError, match="admission"):
        namespace["admissionproof"](admission, 100 << 30)


def test_embedded_lifecycle_requires_dispatch_before_launch() -> None:
    source = collector.REMOTE_CHECK
    start = source.index("times=[dispatch['unix']")
    end = source.index("for name in ('FAILED.json'", start)
    block = source[start:end]
    namespace = {
        "dispatch": {"unix": 3.0},
        "monitor": {"unix": 3.0},
        "launch": {"started_unix": 2.0},
        "runrow": {"started_unix": 4.0},
        "work": {"completed_unix": 5.0},
        "end": {"finished_unix": 6.0},
        "finite": lambda value: isinstance(value, (int, float)),
        "RuntimeError": RuntimeError,
    }
    with pytest.raises(RuntimeError, match="chronology"):
        exec(compile(block, "<deployed-lifecycle-chronology>", "exec"), namespace)


def test_embedded_lifecycle_rejects_coherent_negative_pids() -> None:
    source = collector.REMOTE_CHECK
    start = source.index("if type(launch.get('pid')) is not int")
    end = source.index("if dispatch['output']", start)
    block = source[start:end]
    namespace = {
        "launch": {"pid": -7, "monitor_pid": -8},
        "RuntimeError": RuntimeError,
    }
    with pytest.raises(RuntimeError, match="PID"):
        exec(compile(block, "<deployed-lifecycle-pids>", "exec"), namespace)
