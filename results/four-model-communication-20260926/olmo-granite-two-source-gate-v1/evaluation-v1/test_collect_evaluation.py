from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str = "collector_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "collect_evaluation.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def stat_row(path: str, index: int) -> dict[str, Any]:
    return {"path": path, "bytes": 1, "device": 1, "inode": index + 1, "mtime_ns": 1}


def adapter_manifest(module: ModuleType, treatment: bool) -> dict[str, Any]:
    names = set(module.BASE_ADAPTER_TENSORS) | ({"alpha"} if treatment else set())
    rows = [
        {
            "name": name,
            "shape": [1],
            "dtype": "torch.float32",
            "device": "cuda",
            "count": 1,
            "finite": True,
            "native_sha256": f"{index + 1:064x}",
        }
        for index, name in enumerate(sorted(names))
    ]
    return {
        "finite": True,
        "manifest_sha256": "a" * 64,
        "tensor_count": len(rows),
        "tensors": rows,
    }


def test_adapter_manifest_requires_exact_float_inventory() -> None:
    module = load("manifest")
    module.validate_adapter_manifest(adapter_manifest(module, False), module.LABELS[0])
    module.validate_adapter_manifest(adapter_manifest(module, True), module.LABELS[1])
    value = adapter_manifest(module, True)
    value["tensors"].append(
        {**value["tensors"][0], "name": "secondary_selected", "dtype": "torch.int64"}
    )
    value["tensor_count"] += 1
    with pytest.raises(ValueError, match="floating manifest"):
        module.validate_adapter_manifest(value, module.LABELS[1])


def test_dev_contract_requires_64_balanced_article_disjoint_cases() -> None:
    module = load("dev")
    cases: list[dict[str, Any]] = []
    donors: dict[str, str] = {}
    evidence: list[dict[str, Any]] = []
    for bucket in ("approximately-256", "approximately-512"):
        bucket_cases = []
        for quartile in ("q1", "q2", "q3", "q4"):
            for index in range(8):
                case = {
                    "id": f"{bucket}-{quartile}-{index}",
                    "article_sha256": f"{len(cases) + 1:064x}",
                    "prefix_bucket": bucket,
                    "granite_prefix_quantile_stratum": quartile,
                    "study_split": "candidate_validation",
                }
                cases.append(case)
                bucket_cases.append(case)
        for index, case in enumerate(bucket_cases):
            donor = bucket_cases[(index + 1) % len(bucket_cases)]
            donors[case["id"]] = donor["id"]
            evidence.append(
                {
                    "case_id": case["id"],
                    "donor_case_id": donor["id"],
                    "method": "cyclic_next_within_bucket_in_frozen_dev_order",
                    "prefix_bucket": bucket,
                    "case_article_sha256": case["article_sha256"],
                    "donor_article_sha256": donor["article_sha256"],
                }
            )
    ids = [case["id"] for case in cases]
    value = {
        "cases": cases,
        "case_ids": ids,
        "case_ids_sha256": module.canonical(ids),
        "wrong_source_ids": donors,
        "wrong_source_evidence": evidence,
    }
    observed, plan = module.validate_dev_contract(value)
    assert len(observed) == 64 and plan == donors
    value["wrong_source_evidence"][0]["method"] = "changed"
    with pytest.raises(ValueError, match="wrong-source"):
        module.validate_dev_contract(value)


def test_native_and_historical_stat_closures_are_distinct(tmp_path: Path) -> None:
    module = load("stats")
    path = tmp_path / "tensor.pt"
    path.write_bytes(b"x")
    value = path.stat()
    identity = {
        "path": str(path),
        "bytes": 1,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }
    declared = {
        "path": str(path),
        "bytes": 1,
        "sha256": hashlib.sha256(b"x").hexdigest(),
    }
    assert (
        module.validate_native_stat_closure(identity, identity, declared, declared)
        == identity
    )
    assert (
        module.validate_historical_stat_closure(identity, identity, identity)
        == identity
    )
    with pytest.raises(ValueError, match="historical"):
        module.validate_historical_stat_closure(
            identity, {**identity, "inode": identity["inode"] + 1}, identity
        )


def runtime_fixture(module: ModuleType) -> dict[str, Any]:
    gib = 1 << 30
    protected = 68068
    child = 70001
    cuda = {
        "gpu_uuid": "GPU-test",
        "protected_pid": protected,
        "minimum_free_bytes": 50 * gib,
        "allocator_limit_bytes": 44 * gib,
        "process_ceiling_bytes": 43 * gib,
        "minimum_host_available_bytes": 64 * gib,
        "process_rss_ceiling_bytes": 64 * gib,
        "disk_reserve_bytes": 30 * gib,
    }
    config = {
        "cuda": cuda,
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 * gib,
            "metadata_bytes_maximum": 256 << 20,
            "disk_reserve_bytes": 30 * gib,
        },
    }
    controls = {
        "schema": "olmo-granite-two-source-gate-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": "GPU-test",
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    admission = {
        "schema": "olmo-granite-two-source-gate-evaluation-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 60 * gib, "total_bytes": 96 * gib},
        "host_memory": {"available_bytes": 80 * gib, "process_rss_bytes": gib},
        "processes": [{"pid": protected, "used_bytes": gib}],
        "own_bytes": 0,
        "free_disk_bytes": 100 * gib,
        "unix": 1.0,
    }
    resource = {
        "gpu": {"uuid": "GPU-test", "free_bytes": 50 * gib, "total_bytes": 96 * gib},
        "host_memory": {"available_bytes": 80 * gib, "process_rss_bytes": 2 * gib},
        "processes": [
            {"pid": protected, "used_bytes": gib},
            {"pid": child, "used_bytes": gib},
        ],
        "own_bytes": gib,
        "free_disk_bytes": 40 * gib,
        "unix": 2.0,
        "allocated_bytes": gib,
        "reserved_bytes": gib,
        "peak_allocated_bytes": 2 * gib,
        "peak_reserved_bytes": 2 * gib,
    }
    resources = [
        {"stage": stage, **resource} for stage in module.expected_resource_stages()
    ]
    records = [
        {
            "case_id": f"case-{i}",
            "file": {"path": f"/{i}.pt", "bytes": 1, "sha256": f"{i + 1:064x}"},
        }
        for i in range(64)
    ]
    native = {
        "schema": "olmo-granite-two-source-gate-native-reference-manifest/v1",
        "records": records,
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    freeze = {
        "schema": "olmo-granite-two-source-gate-native-references-frozen/v1",
        "manifest": {"bytes": 1, "sha256": "a" * 64},
        "cases": 64,
        "bytes": 64,
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    inventory = {
        "schema": "olmo-granite-two-source-gate-evaluation-tensor-inventory/v1",
        "records": [
            {"case_id": row["case_id"], "file": row["file"]} for row in records
        ],
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    return {
        "admission": admission,
        "controls": controls,
        "resources": resources,
        "launch_pid": child,
        "config": config,
        "result": {"seeded_control": {"frozen": True}},
        "native_manifest": native,
        "native_freeze": freeze,
        "tensor_inventory": inventory,
        "seeded_before": {"weights": "same"},
        "seeded_after": {"weights": "same"},
        "run_started_unix": 0.5,
        "work_completed_unix": 300.0,
    }


def test_runtime_proof_validates_and_hostiles_fail() -> None:
    module = load("runtime")
    proof = runtime_fixture(module)
    module.validate_runtime_evidence(**proof)
    assert len(proof["resources"]) == 199
    for mutate, match in (
        (lambda x: x["resources"].pop(), "resource stages"),
        (
            lambda x: x["resources"][0]["processes"].append(
                {"pid": x["launch_pid"], "used_bytes": 0}
            ),
            "resource evidence",
        ),
        (lambda x: x["resources"][0].update(allocated_bytes=-1), "resource evidence"),
        (lambda x: x["controls"].pop("deterministic_algorithms"), "runtime controls"),
        (lambda x: x.update(seeded_after={"weights": "changed"}), "seeded control"),
    ):
        changed = deepcopy(proof)
        mutate(changed)
        with pytest.raises(ValueError, match=match):
            module.validate_runtime_evidence(**changed)


def test_inventory_stages_and_remote_order_are_exact() -> None:
    module = load("contracts")
    assert len(module.expected_metadata_inventory()) == 27
    assert len(module.expected_resource_stages()) == 199
    assert module.expected_resource_stages()[0] == "target-model-loaded"
    assert module.expected_resource_stages()[-1] == "completed"
    source = module.REMOTE_CHECK
    assert "signal.alarm(600)" in source
    assert "PASS_TWO_SOURCE_GATE_EVALUATION_PHYSICAL_CLOSURE" in source
    assert source.index("collector.validate_metadata_inventory") < source.index(
        "native_bindings=[]"
    )
    assert source.index("prehash_metadata_validated") > source.index(
        "native_bindings=[]"
    )
    compile(source, "<remote-check>", "exec")


def remote_payload(
    module: ModuleType, remote: Path, installed: dict[str, str]
) -> bytes:
    attempt = remote / "attempt-v1"
    metadata = {
        name: (name + "\r\n").encode() for name in module.expected_metadata_inventory()
    }
    files = {name: binding(attempt / name, raw) for name, raw in metadata.items()}
    sources = [stat_row(f"/source/{i}.pt", i) for i in range(64)]
    checkpoints = [stat_row(f"/checkpoint/{i}.pt", i) for i in range(3)]
    native_stats = [stat_row(f"/native/{i}.pt", i) for i in range(64)]
    natives = [
        {"path": row["path"], "bytes": 1, "sha256": f"{i + 1:064x}"}
        for i, row in enumerate(native_stats)
    ]
    closure = {
        "schema": "olmo-granite-two-source-gate-evaluation-physical-closure/v1",
        "verdict": "PASS_TWO_SOURCE_GATE_EVALUATION_PHYSICAL_CLOSURE",
        "unix": 10.0,
        "config": {
            "path": str(remote / "code-v1/protocol-h100-v1.json"),
            "bytes": 1,
            "sha256": installed["protocol-h100-v1.json"],
        },
        "result": files["run-v1/result.json"],
        "work": files["run-v1/WORK-COMPLETE.json"],
        "exit": files["exit.json"],
        "installed": installed,
        "prehash_metadata_validated": True,
        "source_files_statted": 64,
        "source_stat_identities": sources,
        "historical_source_files_rehashed": 0,
        "checkpoint_files_statted": 3,
        "checkpoint_stat_identities": checkpoints,
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "new_native_reference_bytes_rehashed": 64,
        "native_reference_bindings": natives,
        "native_reference_stat_identities": native_stats,
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "protected_pid_preserved": 68068,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": files,
        **module.FLAGS,
    }
    return json.dumps(
        {
            "files": {
                name: base64.b64encode(raw).decode() for name, raw in metadata.items()
            },
            "closure": closure,
        },
        sort_keys=True,
    ).encode()


def test_transport_decoder_round_trip_and_tamper() -> None:
    module = load("decoder")
    remote = Path("/remote/evaluation-v1")
    installed = {
        "protocol-h100-v1.json": "a" * 64,
        "evaluate_phase.py": "b" * 64,
        "collect_evaluation.py": "c" * 64,
    }
    raw = remote_payload(module, remote, installed)
    decoded, closure = module.decode_remote_payload(raw, installed, remote)
    assert len(decoded) == 27 and decoded["run.log"].endswith(b"\r\n")
    assert closure["new_native_reference_files_rehashed"] == 64
    value = json.loads(raw)
    value["closure"]["protected_pid_preserved"] = 7
    with pytest.raises(ValueError, match="transport inventory"):
        module.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    value["closure"]["result"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="binding"):
        module.decode_remote_payload(json.dumps(value).encode(), installed, remote)


def test_manifest_and_raw_response_publication_are_exact(tmp_path: Path) -> None:
    module = load("publication")
    builder_spec = importlib.util.spec_from_file_location(
        "evaluation_builder_contract", HERE / "build_bundle.py"
    )
    assert builder_spec and builder_spec.loader
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)
    assert builder.FLAGS == module.FLAGS
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    remote = Path("/remote/code-v1")
    names = ("evaluate_phase.py", "collect_evaluation.py", "protocol-h100-v1.json")
    files = {}
    for name in names:
        raw = (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = binding(remote / name, raw)
    manifest = json.dumps(
        {
            "schema": "selected-layer-upload/v1",
            "remote_directory": str(remote),
            "contains_tensors": False,
            "files": files,
            **builder.FLAGS,
        }
    ).encode()
    assert module.validate_upload_manifest(manifest, stage, remote) == {
        name: files[name]["sha256"] for name in names
    }
    response = tmp_path / "response.json"
    module.publish_exclusive(response, b"raw")
    with pytest.raises(FileExistsError):
        module.publish_exclusive(response, b"changed")
    assert response.read_bytes() == b"raw"
    changed = json.loads(manifest)
    changed["quality_certified"] = True
    with pytest.raises(ValueError, match="upload manifest inventory"):
        module.validate_upload_manifest(json.dumps(changed).encode(), stage, remote)


def test_metadata_publication_is_exclusive_and_owned_rollback(tmp_path: Path) -> None:
    module = load("tree")
    destination = tmp_path / "retrieved-evaluation-v1"
    identity = module.publish_metadata_tree(destination, {"run.log": b"raw\r\n"})
    with pytest.raises(FileExistsError):
        module.publish_metadata_tree(destination, {"run.log": b"other"})
    module.rollback_published_tree(destination, identity)
    assert not destination.exists()


def test_decode_failure_reuses_persisted_response_without_remote_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("recovery")
    remote = Path("/remote/evaluation-v1")
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    names = ("evaluate_phase.py", "collect_evaluation.py", "protocol-h100-v1.json")
    files = {}
    remote_code = remote / "code-v1"
    for name in names:
        raw = (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = binding(remote_code / name, raw)
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": str(remote_code),
                "contains_tensors": False,
                "files": files,
                **module.FLAGS,
            }
        )
    )
    installed = {name: value["sha256"] for name, value in files.items()}
    response = remote_payload(module, remote, installed)
    calls = 0

    def remote_call(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return type("Response", (), {"stdout": response.decode()})()

    fake = type(
        "Operate",
        (),
        {
            "REMOTE": remote,
            "transport": staticmethod(
                lambda: type(
                    "Transport", (), {"_remote_python": staticmethod(remote_call)}
                )()
            ),
        },
    )
    monkeypatch.setitem(sys.modules, "operate", fake)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    original = module.decode_remote_payload
    attempts = 0

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("injected decode failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "decode_remote_payload", fail_once)
    with pytest.raises(ValueError, match="decode failure"):
        module._collect()
    assert (
        tmp_path / "evaluation-collector-response-v1.json"
    ).read_bytes() == response and calls == 1
    module._collect()
    assert calls == 1 and (tmp_path / "evaluation-physical-closure-v1.json").is_file()


def test_failure_stdout_is_persisted_before_error_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("failure")
    remote = Path("/remote/evaluation-v1")
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    remote_code = remote / "code-v1"
    files = {}
    for name in ("evaluate_phase.py", "collect_evaluation.py", "protocol-h100-v1.json"):
        raw = (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = binding(remote_code / name, raw)
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": str(remote_code),
                "contains_tensors": False,
                "files": files,
                **module.FLAGS,
            }
        )
    )

    class Failure(RuntimeError):
        stdout = b"partial remote stdout"
        stderr = b"remote error"
        returncode = 1

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise Failure("failed")

    fake = type(
        "Operate",
        (),
        {
            "REMOTE": remote,
            "transport": staticmethod(
                lambda: type("Transport", (), {"_remote_python": staticmethod(fail)})()
            ),
        },
    )
    monkeypatch.setitem(sys.modules, "operate", fake)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="closure failed"):
        module._collect()
    assert (
        tmp_path / "evaluation-collector-response-v1.json"
    ).read_bytes() == Failure.stdout
    assert (
        json.loads((tmp_path / "evaluation-collector-error-v1.json").read_text())[
            "returncode"
        ]
        == 1
    )
