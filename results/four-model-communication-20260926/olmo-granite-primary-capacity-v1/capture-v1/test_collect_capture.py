from __future__ import annotations

import ast
import base64
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE / "capture-v1"  # type: ignore[attr-defined]
operate.REMOTE = Path("/remote/coverage/capture-v1")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate
SPEC = importlib.util.spec_from_file_location(
    "coverage_capture_collect", HERE / "collect_capture.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def combined_manifest() -> tuple[dict[str, Any], list[str]]:
    ids = [f"case-{index:04d}" for index in range(64)]
    records = [
        {
            "case_id": case_id,
            "order_index": index,
            "provenance": "primary_capacity_fresh_dev_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    return (
        {
            "schema": "olmo-granite-primary-capacity-source-combined-manifest/v1",
            "records": records,
            "case_ids_sha256": subject.canonical(ids),
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "new_bytes": 1,
            "historical_files_rehashed": 0,
            "new_file_hashes_computed_once": 64,
            "source_model": {"alias": "olmo2"},
            "content_dtype": "float32",
            "source_only": True,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            **subject.FLAGS,
        },
        ids,
    )


def test_all_new_manifest_has_no_historical_branch() -> None:
    combined, ids = combined_manifest()
    new = subject.validate_combined_manifest(combined, ids)
    assert len(new) == 64
    assert [row["case_id"] for row in new] == ids

    combined["records"][0]["provenance"] = "accepted_fit_reuse"
    with pytest.raises(ValueError, match="provenance"):
        subject.validate_combined_manifest(combined, ids)
    combined, ids = combined_manifest()
    combined["reused_cases"] = 1
    with pytest.raises(ValueError, match="manifest"):
        subject.validate_combined_manifest(combined, ids)


def test_hashes_only_new_files_once_and_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = []
    for index in range(6):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(bytes([index]) * (index + 1))
        paths.append(path)
    records = [{"file": file_binding(path)} for path in paths]
    original = subject.sha256
    calls: dict[Path, int] = {}

    def counted(path: Path) -> str:
        calls[path] = calls.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "sha256", counted)
    observed = subject.hash_new_files(records)
    assert [row["path"] for row in observed] == [str(path) for path in paths]
    assert calls == {path: 1 for path in paths}
    with pytest.raises(ValueError, match="worker bound"):
        subject.hash_new_files(records, maximum_workers=5)


def test_source_trace_closes_flat_and_batched_digest_domains() -> None:
    consumed = [7, 8, 9]
    proof = {
        "consumed_input_ids": consumed,
        "input_ids_sha256": subject.canonical([consumed]),
    }
    trace = {"input_ids_sha256": subject.canonical([consumed])}
    subject.validate_source_trace_hashes(trace, proof, subject.canonical(consumed))
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(
            trace,
            {**proof, "input_ids_sha256": subject.canonical(consumed)},
            subject.canonical(consumed),
        )
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(trace, proof, "f" * 64)


def test_endpoint_stat_anchor_rejects_same_size_replacement(tmp_path: Path) -> None:
    endpoint_path = tmp_path / "endpoint.pt"
    endpoint_path.write_bytes(b"original")
    endpoint = file_binding(endpoint_path)
    accepted = subject.stat_identity(endpoint_path)
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"replaced")
    replacement.replace(endpoint_path)
    observed = subject.stat_identity(endpoint_path)
    assert observed["bytes"] == accepted["bytes"]
    with pytest.raises(ValueError, match="endpoint stat"):
        subject.validate_endpoint_stat_anchor(endpoint, accepted, observed)


def test_remote_checker_is_metadata_first_and_all_fresh() -> None:
    source = subject.REMOTE_CHECK
    compile(source, "<coverage-capture-remote-check>", "exec")
    assert "signal.alarm(600)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert "'new_tensor_files_rehashed':64" in source
    assert "'training_endpoints_statted':2" in source
    assert "'training_endpoints_rehashed':0" in source
    assert "observed!=accepted_endpoint_stat" in source
    assert "new-tensor-hash-progress" in source
    assert "accepted_fit_reuse" not in source
    assert "fit_physical" not in source
    assert "primary_capacity_fresh_dev_source_capture" in source
    assert "fresh DEV bucket/quartile balance changed" in source
    assert "range(1,65)" in source
    assert "canonical([proof['consumed_input_ids']])" in source
    assert (
        "canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']"
        in source
    )


def test_embedded_checker_delegates_actual_lineage_to_producer() -> None:
    tree = ast.parse(subject.REMOTE_CHECK)
    wanted = {"exact", "flags", "same_content"}
    functions = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    }
    assert functions == wanted
    assert (
        "phase.validate_config(config);phase_inputs=phase.load_inputs(config)"
        in subject.REMOTE_CHECK
    )
    assert "fresh=phase_inputs['fresh_dev_acceptance']" in subject.REMOTE_CHECK
    assert "physical=phase_inputs['training_physical_closure']" in subject.REMOTE_CHECK


def test_cuda_contract_is_exact() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key, value in (
        ("minimum_free_bytes", (50 << 30) - 1),
        ("minimum_host_available_bytes", (64 << 30) - 1),
        ("protected_pid", 1),
        ("device", "cuda:1"),
    ):
        with pytest.raises(ValueError, match="CUDA contract"):
            subject.validate_cuda_contract({**subject.CUDA_CONTRACT, key: value})


def staged_upload(root: Path, remote: Path) -> dict[str, str]:
    stage = root / "upload-v1"
    stage.mkdir()
    files: dict[str, Any] = {}
    for name in ("capture_phase.py", "launch_capture.py", "protocol-h100-v1.json"):
        raw = (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = {
            "path": str(remote / "code-v1" / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    (root / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": str(remote / "code-v1"),
                "contains_tensors": False,
                "files": files,
            }
        )
    )
    return {name: value["sha256"] for name, value in files.items()}


def remote_payload(remote: Path, installed: dict[str, str]) -> bytes:
    attempt = remote / "attempt-v1"
    new = [
        {
            "path": str(attempt / f"run-v1/source/new/{index:04d}.pt"),
            "bytes": index + 1,
            "sha256": f"{index + 1:064x}",
        }
        for index in range(64)
    ]
    tensor_stats = [
        {
            "path": row["path"],
            "bytes": row["bytes"],
            "device": 1,
            "inode": 1000 + index,
            "mtime_ns": 2000 + index,
        }
        for index, row in enumerate(new)
    ]
    records = [
        {
            "case_id": f"case-{index:02d}",
            "order_index": index,
            "provenance": "primary_capacity_fresh_dev_source_capture",
            "file": binding,
            "stat_identity": tensor_stats[index],
            "render_check": {
                "prefix_tokens": 1,
                "prefix_ids": {"count": 1, "sha256": subject.canonical([index])},
            },
            "prefix_ids_sha256": subject.canonical([index]),
            "source_only_trace": [
                {
                    "purpose": "source-prefix-capture",
                    "process_id": 11,
                    "cache_present": False,
                    "generated_native_prefix": True,
                    "used_native_prefix": True,
                    "input_ids_sha256": subject.canonical([[index]]),
                }
            ],
            "prefill_proof": {
                "consumed_input_ids": [index],
                "input_ids_sha256": subject.canonical([[index]]),
                "input_tokens": 1,
                "resulting_cache_tokens": 1,
            },
            "content_hash_computed_once_at_finalization": True,
        }
        for index, binding in enumerate(new)
    ]
    metadata = {
        name: json.dumps({"schema": "fixture/v1"}, sort_keys=True).encode() + b"\n"
        for name in subject.expected_metadata_inventory()
        if name.endswith(".json")
    }
    metadata.update(
        {
            "run.log": b"capture complete\r\n",
            "monitor.log": b"monitor complete\r\n",
            "run-v1/resources.jsonl": b'{"stage":"fixture"}\n',
            "run-v1/source/new-captures.jsonl": b"".join(
                json.dumps(row, sort_keys=True).encode() + b"\n" for row in records
            ),
            "run-v1/source/combined-manifest.json": json.dumps(
                {
                    "schema": "olmo-granite-primary-capacity-source-combined-manifest/v1",
                    "records": records,
                    "case_ids_sha256": subject.canonical(
                        [row["case_id"] for row in records]
                    ),
                    "total_cases": 64,
                    "training_cases": 0,
                    "dev_cases": 64,
                    "reused_cases": 0,
                    "new_cases": 64,
                    "new_bytes": sum(row["bytes"] for row in new),
                    "historical_files_rehashed": 0,
                    "new_file_hashes_computed_once": 64,
                    "source_model": {"alias": "olmo2"},
                    "content_dtype": "float32",
                    "source_only": True,
                    "dev_continuation_or_target_forward_performed": False,
                    "recipient_forward_performed": False,
                    **subject.FLAGS,
                },
                sort_keys=True,
            ).encode()
            + b"\n",
            "run-v1/tensor-inventory.json": json.dumps(
                {
                    "records": [
                        {"case_id": row["case_id"], "file": row["file"]}
                        for row in records
                    ],
                    "files": 64,
                    "bytes": sum(row["bytes"] for row in new),
                },
                sort_keys=True,
            ).encode()
            + b"\n",
            "launch.json": json.dumps(
                {"pid": 11, "monitor_pid": 12}, sort_keys=True
            ).encode()
            + b"\n",
            "exit.json": json.dumps(
                {"pid": 11, "monitor_pid": 12}, sort_keys=True
            ).encode()
            + b"\n",
            "run-v1/result.json": json.dumps(
                {
                    "schema": "olmo-granite-primary-capacity-source-capture-result/v1",
                    "total_cases": 64,
                    "training_cases": 0,
                    "dev_cases": 64,
                    "reused_cases": 0,
                    "new_cases": 64,
                    "source_only": True,
                    "training_performed": False,
                    "dev_continuation_or_target_forward_performed": False,
                    "recipient_forward_performed": False,
                    "strict_zero": True,
                    **subject.FLAGS,
                },
                sort_keys=True,
            ).encode()
            + b"\n",
            "run-v1/source/SOURCE-CAPTURES-FROZEN.json": json.dumps(
                {
                    "new_files": 64,
                    "new_bytes": sum(row["bytes"] for row in new),
                    "source_only": True,
                    **subject.FLAGS,
                },
                sort_keys=True,
            ).encode()
            + b"\n",
            "run-v1/source-cleanup.json": b'{"allocated_bytes":0,"reserved_bytes":0,"strict_zero":true}\n',
        }
    )
    assert set(metadata) == subject.expected_metadata_inventory()
    bindings = {
        name: {
            "path": str(attempt / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        for name, raw in metadata.items()
    }
    endpoint_stats = {
        arm: {
            "path": f"/historical/{arm}.pt",
            "bytes": 10,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
        }
        for index, arm in enumerate(
            (
                "fixed_primary_control",
                "independent_rank64_treatment",
            )
        )
    }
    closure = {
        "schema": "olmo-granite-primary-capacity-source-capture-physical-closure/v1",
        "verdict": "PASS_PRIMARY_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "unix": 1.0,
        "config": {
            "path": str(remote / "code-v1/protocol-h100-v1.json"),
            "bytes": len(b"protocol-h100-v1.json\n"),
            "sha256": installed["protocol-h100-v1.json"],
        },
        "result": bindings["run-v1/result.json"],
        "work": bindings["run-v1/WORK-COMPLETE.json"],
        "exit": bindings["exit.json"],
        "installed": installed,
        "collection_claim": {
            "path": str(remote / "capture-collector-once.claim"),
            "bytes": 1,
            "sha256": "c" * 64,
        },
        "prehash_metadata_validated": True,
        "new_tensor_files_rehashed": 64,
        "new_tensor_bytes_rehashed": sum(row["bytes"] for row in new),
        "new_tensor_bindings": new,
        "new_tensor_stat_identities": tensor_stats,
        "training_endpoints_statted": 2,
        "training_endpoint_stats": endpoint_stats,
        "training_endpoints_rehashed": 0,
        "historical_files_rehashed": 0,
        "historical_files_copied": 0,
        "historical_files_transported": 0,
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "protected_pid_present": 68068,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": bindings,
        **subject.FLAGS,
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


def test_raw_remote_response_is_persisted_before_decode_and_reused_locally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    remote = Path("/remote/primary-capacity/capture-v1")
    installed = staged_upload(root, remote)
    response = remote_payload(remote, installed)
    calls = 0

    def remote_call(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return SimpleNamespace(stdout=response.decode())

    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "CLAIM", root / "capture-collector-once.claim")
    monkeypatch.setattr(subject.operate, "REMOTE", remote)
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=remote_call),
    )
    original_decode = subject.decode_remote_payload
    attempts = 0

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("injected decoder failure")
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(subject, "decode_remote_payload", fail_once)
    monkeypatch.setattr(subject, "validate_decoded_metadata", lambda *_args: None)
    with pytest.raises(ValueError, match="decoder failure"):
        subject._collect()
    assert (root / "capture-collector-response-v1.json").read_bytes() == response
    assert calls == 1
    subject._collect()
    assert calls == 1
    assert (root / "retrieved-capture-v1/run.log").read_bytes().endswith(b"\r\n")
    assert (root / "capture-physical-closure-v1.json").is_file()


def test_claim_without_durable_response_forbids_remote_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    remote = Path("/remote/primary-capacity/capture-v1")
    staged_upload(root, remote)
    (root / "capture-collector-once.claim").write_text(
        json.dumps(
            {
                "schema": "olmo-granite-primary-capacity-source-capture-collector-claim/v1",
                "pid": 123,
                "started_unix": 1.0,
                "collector_sha256": subject.sha256(HERE / "collect_capture.py"),
                **subject.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    )
    calls = 0

    def forbidden() -> Any:
        nonlocal calls
        calls += 1
        raise AssertionError("remote retry attempted")

    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "CLAIM", root / "capture-collector-once.claim")
    monkeypatch.setattr(subject.operate, "REMOTE", remote)
    monkeypatch.setattr(subject.operate, "transport", forbidden)
    with pytest.raises(RuntimeError, match="refusing remote retry"):
        subject._collect()
    assert calls == 0


def test_decoder_rejects_historical_or_new_tensor_closure_tamper() -> None:
    remote = Path("/remote/primary-capacity/capture-v1")
    installed = {
        "capture_phase.py": "a" * 64,
        "launch_capture.py": "b" * 64,
        "protocol-h100-v1.json": "c" * 64,
    }
    raw = remote_payload(remote, installed)
    decoded, receipt = subject.decode_remote_payload(raw, installed, remote)
    assert set(decoded) == subject.expected_metadata_inventory()
    assert receipt["training_endpoints_rehashed"] == 0
    value = json.loads(raw)
    value["closure"]["historical_files_transported"] = 1
    with pytest.raises(ValueError, match="physical closure"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    value["closure"]["new_tensor_files_rehashed"] = 63
    with pytest.raises(ValueError, match="physical closure"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    value["closure"]["new_tensor_stat_identities"][0]["inode"] = -1
    with pytest.raises(ValueError, match="new source tensor closure"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    name = "run-v1/source/combined-manifest.json"
    combined_raw = base64.b64decode(value["files"][name])
    combined = json.loads(combined_raw)
    combined["records"][0]["file"]["sha256"] = "f" * 64
    replacement = json.dumps(combined, sort_keys=True).encode()
    value["files"][name] = base64.b64encode(replacement).decode()
    value["closure"]["files"][name] = {
        "path": str(remote / "attempt-v1" / name),
        "bytes": len(replacement),
        "sha256": hashlib.sha256(replacement).hexdigest(),
    }
    with pytest.raises(ValueError, match="evidence crosslink"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    name = "run-v1/source/combined-manifest.json"
    combined = json.loads(base64.b64decode(value["files"][name]))
    combined["records"][0]["source_only_trace"][0]["purpose"] = "recipient-forward"
    replacement = json.dumps(combined, sort_keys=True).encode()
    value["files"][name] = base64.b64encode(replacement).decode()
    value["closure"]["files"][name] = {
        "path": str(remote / "attempt-v1" / name),
        "bytes": len(replacement),
        "sha256": hashlib.sha256(replacement).hexdigest(),
    }
    journal_name = "run-v1/source/new-captures.jsonl"
    journal = b"".join(
        json.dumps(row, sort_keys=True).encode() + b"\n" for row in combined["records"]
    )
    value["files"][journal_name] = base64.b64encode(journal).decode()
    value["closure"]["files"][journal_name] = {
        "path": str(remote / "attempt-v1" / journal_name),
        "bytes": len(journal),
        "sha256": hashlib.sha256(journal).hexdigest(),
    }
    with pytest.raises(ValueError, match="source-only proof"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)
    value = json.loads(raw)
    name = "exit.json"
    exit_raw = json.loads(base64.b64decode(value["files"][name]))
    exit_raw["monitor_pid"] = 13
    replacement = json.dumps(exit_raw, sort_keys=True).encode()
    value["files"][name] = base64.b64encode(replacement).decode()
    rebound = {
        "path": str(remote / "attempt-v1" / name),
        "bytes": len(replacement),
        "sha256": hashlib.sha256(replacement).hexdigest(),
    }
    value["closure"]["files"][name] = rebound
    value["closure"]["exit"] = rebound
    with pytest.raises(ValueError, match="evidence crosslink"):
        subject.decode_remote_payload(json.dumps(value).encode(), installed, remote)


def test_metadata_tree_publication_is_exclusive_and_owned(tmp_path: Path) -> None:
    destination = tmp_path / "retrieved-capture-v1"
    identity = subject.publish_metadata_tree(
        destination, {"run-v1/result.json": b"{}\n", "exit.json": b"{}\n"}
    )
    assert (destination / "run-v1/result.json").read_bytes() == b"{}\n"
    with pytest.raises(FileExistsError):
        subject.publish_metadata_tree(destination, {"other.json": b"{}\n"})
    subject.rollback_published_tree(destination, identity)
    assert not destination.exists()


def test_publication_completes_partial_os_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination = tmp_path / "retrieved-capture-v1"
    original = os.write

    def partial(descriptor: int, raw: Any) -> int:
        return original(descriptor, bytes(raw[:3]))

    monkeypatch.setattr(subject.os, "write", partial)
    subject.publish_metadata_tree(destination, {"run.log": b"0123456789"})
    assert (destination / "run.log").read_bytes() == b"0123456789"


def test_actual_embedded_remote_hash_suffix_round_trips_through_decoder(
    tmp_path: Path,
) -> None:
    remote = tmp_path / "remote-capture"
    parent = remote / "attempt-v1"
    run = parent / "run-v1"
    code = remote / "code-v1"
    code.mkdir(parents=True)
    config_path = code / "protocol-h100-v1.json"
    config_path.write_bytes(b"protocol-h100-v1.json\n")
    for name in subject.expected_metadata_inventory():
        path = parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "\r\n").encode())
    new = []
    for index in range(64):
        path = run / f"source/new/{index:04d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"source-{index}".encode())
        new.append(
            {
                "file": file_binding(path),
                "stat_identity": subject.stat_identity(path),
            }
        )
    records = [
        {
            "case_id": f"case-{index:02d}",
            "order_index": index,
            "provenance": "primary_capacity_fresh_dev_source_capture",
            "file": row["file"],
            "stat_identity": row["stat_identity"],
            "render_check": {
                "prefix_tokens": 1,
                "prefix_ids": {"count": 1, "sha256": subject.canonical([index])},
            },
            "prefix_ids_sha256": subject.canonical([index]),
            "source_only_trace": [
                {
                    "purpose": "source-prefix-capture",
                    "process_id": 999991,
                    "cache_present": False,
                    "generated_native_prefix": True,
                    "used_native_prefix": True,
                    "input_ids_sha256": subject.canonical([[index]]),
                }
            ],
            "prefill_proof": {
                "consumed_input_ids": [index],
                "input_ids_sha256": subject.canonical([[index]]),
                "input_tokens": 1,
                "resulting_cache_tokens": 1,
            },
            "content_hash_computed_once_at_finalization": True,
        }
        for index, row in enumerate(new)
    ]
    for name in subject.expected_metadata_inventory():
        path = parent / name
        if name.endswith(".json"):
            path.write_text(json.dumps({"schema": "fixture/v1"}, sort_keys=True) + "\n")
    (parent / "launch.json").write_text(
        json.dumps({"pid": 999991, "monitor_pid": 999992})
    )
    (parent / "exit.json").write_text(
        json.dumps({"pid": 999991, "monitor_pid": 999992})
    )
    (run / "source/new-captures.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records)
    )
    (run / "source/combined-manifest.json").write_text(
        json.dumps(
            {
                "schema": "olmo-granite-primary-capacity-source-combined-manifest/v1",
                "records": records,
                "case_ids_sha256": subject.canonical(
                    [row["case_id"] for row in records]
                ),
                "total_cases": 64,
                "training_cases": 0,
                "dev_cases": 64,
                "reused_cases": 0,
                "new_cases": 64,
                "new_bytes": sum(row["file"]["bytes"] for row in new),
                "historical_files_rehashed": 0,
                "new_file_hashes_computed_once": 64,
                "source_model": {"alias": "olmo2"},
                "content_dtype": "float32",
                "source_only": True,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                **subject.FLAGS,
            },
            sort_keys=True,
        )
    )
    (run / "tensor-inventory.json").write_text(
        json.dumps(
            {
                "records": [
                    {"case_id": row["case_id"], "file": row["file"]} for row in records
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in new),
            },
            sort_keys=True,
        )
    )
    (run / "result.json").write_text(
        json.dumps(
            {
                "schema": "olmo-granite-primary-capacity-source-capture-result/v1",
                "total_cases": 64,
                "training_cases": 0,
                "dev_cases": 64,
                "reused_cases": 0,
                "new_cases": 64,
                "source_only": True,
                "training_performed": False,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                "strict_zero": True,
                **subject.FLAGS,
            },
            sort_keys=True,
        )
    )
    (run / "source/SOURCE-CAPTURES-FROZEN.json").write_text(
        json.dumps(
            {
                "new_files": 64,
                "new_bytes": sum(row["file"]["bytes"] for row in new),
                "source_only": True,
                **subject.FLAGS,
            },
            sort_keys=True,
        )
    )
    (run / "source-cleanup.json").write_text(
        json.dumps({"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    )
    arms = (
        "fixed_primary_control",
        "independent_rank64_treatment",
    )
    endpoints = {}
    endpoint_stats = {}
    for arm in arms:
        path = tmp_path / f"{arm}.pt"
        path.write_bytes(arm.encode())
        endpoints[arm] = file_binding(path)
        endpoint_stats[arm] = subject.stat_identity(path)
    lock = tmp_path / "gpu.lock"
    lock.touch()
    lock_stat = lock.stat()
    physical = {"endpoints": endpoints, "endpoint_stats": endpoint_stats}
    inventory = {"bytes": sum(row["file"]["bytes"] for row in new)}
    installed = {
        "protocol-h100-v1.json": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "collect_capture.py": "d" * 64,
    }
    source = subject.REMOTE_CHECK
    tail = source[source.index("metadata={};metadata_bindings={}") :]
    snapshots: dict[Path, bytes] = {}

    def snapshot(path: Path) -> bytes:
        if path not in snapshots:
            snapshots[path] = path.read_bytes()
        return snapshots[path]

    def bind(path: Path) -> dict[str, Any]:
        return file_binding(path)

    class FakeSubprocess:
        @staticmethod
        def check_output(*_args: Any, **_kwargs: Any) -> str:
            return "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e, 68068, 1\n"

    namespace = {
        "base64": base64,
        "fcntl": __import__("fcntl"),
        "hashlib": hashlib,
        "json": json,
        "os": __import__("os"),
        "pathlib": __import__("pathlib"),
        "signal": __import__("signal"),
        "subprocess": FakeSubprocess,
        "sys": sys,
        "time": __import__("time"),
        "snapshot": snapshot,
        "bind": bind,
        "bind_live": bind,
        "stat": subject.stat_identity,
        "parent": parent,
        "root": remote,
        "run": run,
        "config_path": config_path,
        "config_sha": installed["protocol-h100-v1.json"],
        "physical": physical,
        "new": new,
        "inventory": inventory,
        "config": {
            "lock": {
                "path": str(lock),
                "device": lock_stat.st_dev,
                "inode": lock_stat.st_ino,
            }
        },
        "launch": {"pid": 999991, "monitor_pid": 999992},
        "pids": {999991, 999992},
        "cuda": {
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
        },
        "installed": installed,
        "FLAGS": subject.FLAGS,
        "ThreadPoolExecutor": ThreadPoolExecutor,
    }
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(
            compile(tail, "<primary-capacity-capture-remote-suffix>", "exec"), namespace
        )
    decoded, closure = subject.decode_remote_payload(
        output.getvalue().encode(), installed, remote
    )
    assert set(decoded) == subject.expected_metadata_inventory()
    assert closure["new_tensor_files_rehashed"] == 64
    assert closure["training_endpoints_rehashed"] == 0


def test_actual_producer_and_remote_contracts_share_top_keys_and_schemas() -> None:
    phase_spec = importlib.util.spec_from_file_location(
        "primary_capacity_capture_phase_contract", HERE / "capture_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    phase_spec.loader.exec_module(phase)
    source = subject.REMOTE_CHECK
    assert (
        "phase.validate_config(config);phase_inputs=phase.load_inputs(config)" in source
    )
    assert (
        "'schema':'olmo-granite-primary-capacity-source-capture-physical-closure/v1'"
        in source
    )
    assert "'verdict':'PASS_PRIMARY_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE'" in source
    assert "'training_endpoints_statted':2" in source
    assert "'training_endpoints_rehashed':0" in source
    assert "case-dev" not in source
    assert phase.TOP_KEYS == {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "training_config",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "manifest",
        "proposal_review",
        "proposal",
        "code",
        "cuda",
        "lock",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "model",
        "capture",
        "tensor_budget",
        "flags",
    }


def test_actual_embedded_lifecycle_rejects_exit_launch_mismatch(tmp_path: Path) -> None:
    source = subject.REMOTE_CHECK
    block = source[
        source.index("dispatch=read(parent/'dispatch.json')") : source.index(
            "input_keys=("
        )
    ]
    parent = tmp_path / "attempt-v1"
    run = parent / "run-v1"
    run.mkdir(parents=True)
    result_path = run / "result.json"
    result_path.write_text("{}")
    config_sha = "a" * 64
    launch = {
        "pid": 11,
        "monitor_pid": 12,
        "started_unix": 2.0,
        "timeout_seconds": 600,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **subject.FLAGS,
    }
    rows = {
        "dispatch.json": {
            "schema": "olmo-granite-primary-capacity-source-capture-dispatch/v1",
            "monitor_pid": 12,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": str(run),
            **subject.FLAGS,
        },
        "monitor-launch.json": {
            "schema": "olmo-granite-primary-capacity-source-capture-monitor-launch/v1",
            "monitor_pid": 12,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": str(run),
            "arguments": [],
            **subject.FLAGS,
        },
        "launch.json": launch,
        "exit.json": {
            **launch,
            "finished_unix": 6.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
        "run-v1/RUN.json": {
            "schema": "olmo-granite-primary-capacity-source-capture-run/v1",
            "pid": 11,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "run-v1/WORK-COMPLETE.json": {
            "schema": "olmo-granite-primary-capacity-source-capture-work-complete/v1",
            "pid": 11,
            "completed_unix": 5.0,
            "config_sha256": config_sha,
            "result": file_binding(result_path),
            **subject.FLAGS,
        },
        "run-v1/result.json": dict(subject.FLAGS),
    }

    def execute(values: dict[str, dict[str, Any]]) -> None:
        namespace = {
            "parent": parent,
            "run": run,
            "config_sha": config_sha,
            "read": lambda path: values[str(Path(path).relative_to(parent))],
            "bind": file_binding,
            "exact": lambda value, keys, label: (
                None
                if set(value) == set(keys)
                else (_ for _ in ()).throw(RuntimeError(label + " keys changed"))
            ),
            "flags": lambda value, label: (
                None
                if all(
                    value.get(key) is expected
                    for key, expected in subject.FLAGS.items()
                )
                else (_ for _ in ()).throw(RuntimeError(label + " flags changed"))
            ),
            "finite": lambda value: (
                not isinstance(value, bool) and isinstance(value, (int, float))
            ),
            "FLAGS": subject.FLAGS,
        }
        exec(compile(block, "<capture-lifecycle-contract>", "exec"), namespace)

    execute(rows)
    bad = json.loads(json.dumps(rows))
    bad["exit.json"]["config_sha256"] = "b" * 64
    with pytest.raises(RuntimeError, match="lifecycle"):
        execute(bad)


def test_actual_embedded_resource_contract_rejects_stage_and_counter_tamper(
    tmp_path: Path,
) -> None:
    source = subject.REMOTE_CHECK
    block = source[
        source.index("cuda=config['cuda']; admission=") : source.index(
            "timings=read(run/'source/timings.json')"
        )
    ]
    run = tmp_path / "run-v1"
    run.mkdir()
    cuda = dict(subject.CUDA_CONTRACT)
    launch_pid = 12345
    admission = {
        "schema": "olmo-granite-primary-capacity-source-capture-admission/v1",
        "gpu": {
            "uuid": cuda["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 80 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [
            {"pid": cuda["protected_pid"], "used_bytes": 1},
            {"pid": launch_pid, "used_bytes": 2},
        ],
        "own_bytes": 2,
        "free_disk_bytes": 100 << 30,
        "unix": 2.0,
    }
    stages = [
        "source-model-loaded",
        *(f"source-{value}-before-write" for value in range(1, 65)),
        "source-captures-frozen",
    ]
    resources = [
        {
            "stage": stage,
            "gpu": dict(admission["gpu"]),
            "host_memory": dict(admission["host_memory"]),
            "processes": [dict(value) for value in admission["processes"]],
            "own_bytes": 2,
            "free_disk_bytes": 100 << 30,
            "unix": 3.0 + index / 100,
            "allocated_bytes": 1,
            "reserved_bytes": 2,
            "peak_allocated_bytes": 2,
            "peak_reserved_bytes": 3,
        }
        for index, stage in enumerate(stages)
    ]
    storage = {
        "schema": "olmo-granite-primary-capacity-source-capture-storage-admission/v1",
        "new_bytes_maximum": 29_351_844_250,
        "reserve_bytes": 30 << 30,
        "free_bytes": 100 << 30,
        "passed": True,
        **subject.FLAGS,
    }

    def execute(rows: list[dict[str, Any]]) -> None:
        values = {
            str(run / "admission.json"): admission,
            str(run / "storage-admission.json"): storage,
        }
        namespace = {
            "config": {
                "cuda": cuda,
                "tensor_budget": {
                    "serialized_bytes_maximum": 29_351_844_250,
                    "disk_reserve_bytes": 30 << 30,
                },
            },
            "run": run,
            "runrow": {"started_unix": 1.0},
            "work": {"completed_unix": 10.0},
            "launch": {"pid": launch_pid},
            "FLAGS": subject.FLAGS,
            "read": lambda path: values[str(path)],
            "lines": lambda _path: rows,
            "exact": lambda value, keys, label: (
                None
                if set(value) == set(keys)
                else (_ for _ in ()).throw(RuntimeError(label + " keys changed"))
            ),
            "flags": lambda value, label: (
                None
                if all(
                    value.get(key) is expected
                    for key, expected in subject.FLAGS.items()
                )
                else (_ for _ in ()).throw(RuntimeError(label + " flags changed"))
            ),
            "finite": lambda value: (
                not isinstance(value, bool) and isinstance(value, (int, float))
            ),
        }
        exec(compile(block, "<capture-resource-contract>", "exec"), namespace)

    execute(resources)
    bad = json.loads(json.dumps(resources))
    bad[1]["stage"] = "wrong"
    with pytest.raises(RuntimeError, match="stages"):
        execute(bad)
    bad = json.loads(json.dumps(resources))
    bad[1]["allocated_bytes"] = -1
    with pytest.raises(RuntimeError, match="resource cap"):
        execute(bad)


def test_full_decoded_semantic_replay_accepts_and_rejects_resource_tamper(
    tmp_path: Path,
) -> None:
    remote = Path("/remote/primary-capacity/capture-v1")
    parent = remote / "attempt-v1"
    run = parent / "run-v1"
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    flags = dict(subject.FLAGS)
    ids = [f"case-{index:02d}" for index in range(64)]
    rows = []
    records = []
    tensor_bindings = []
    tensor_stats = []
    for index, case_id in enumerate(ids):
        count = 446 if index == 63 else 395
        prefix = list(range(count))
        prefix_sha = subject.canonical(prefix)
        render = {
            "prefix_tokens": count,
            "prefix_ids": {"count": count, "sha256": prefix_sha},
        }
        rows.append(
            {
                "id": case_id,
                "study_split": "candidate_validation",
                "article_sha256": f"{index + 1:064x}",
                "prefix_bucket": ("approximately-256", "approximately-512")[
                    index // 32
                ],
                "granite_prefix_quantile_stratum": ("q1", "q2", "q3", "q4")[
                    (index % 32) // 8
                ],
                "render_checks": {"olmo2": render},
            }
        )
        tensor = {
            "path": str(run / f"source/new/{index:04d}.pt"),
            "bytes": index + 1,
            "sha256": f"{index + 2:064x}",
        }
        tensor_stat = {
            "path": tensor["path"],
            "bytes": tensor["bytes"],
            "device": 1,
            "inode": index + 10,
            "mtime_ns": index + 20,
        }
        tensor_bindings.append(tensor)
        tensor_stats.append(tensor_stat)
        trace = {
            "model_id": "olmo2",
            "purpose": "source-prefix-capture",
            "process_id": 11,
            "input_tokens": count,
            "input_ids_sha256": subject.canonical([prefix]),
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": count,
            "generated_native_prefix": True,
            "used_native_prefix": True,
            "model_artifacts_sha256": "4" * 64,
        }
        records.append(
            {
                "case_id": case_id,
                "order_index": index,
                "study_split": "candidate_validation",
                "provenance": "primary_capacity_fresh_dev_source_capture",
                "file": tensor,
                "stat_identity": tensor_stat,
                "shape": [32, count, 8192],
                "dtype": "torch.float32",
                "article_sha256": f"{index + 1:064x}",
                "source_model_identity": "source-identity",
                "source_artifact_manifest_sha256": "4" * 64,
                "source_geometry": {
                    "schema_version": "mesh-render-geometry/v1",
                    "token_count": count,
                    "character_count": count,
                    "region_count": 1,
                    "regions": [
                        {
                            "kind": "semantic",
                            "name": "document",
                            "char_start": 0,
                            "char_end": count,
                            "added_points": [],
                            "token_pieces": [
                                {"token": token} for token in range(count)
                            ],
                        }
                    ],
                },
                "render_check": render,
                "prefix_ids_sha256": prefix_sha,
                "source_only_trace": [trace],
                "prefill_proof": {
                    "consumed_input_ids": prefix,
                    "input_ids_sha256": subject.canonical([prefix]),
                    "input_tokens": count,
                    "resulting_cache_tokens": count,
                },
                "content_hash_computed_once_at_finalization": True,
                **flags,
            }
        )
    data = {
        "schema": "olmo-granite-primary-capacity-cases/v1",
        "validation_ids": ids,
        "validation_cases": rows,
        "validation_order_sha256": subject.canonical(ids),
        "source_prefix_tokens_total": 25_331,
        "projected_source_capture_raw_bytes": 26_561_478_656,
        "storage_projection": {
            "source_capture_files": 64,
            "source_serialized_bytes_maximum": 29_351_844_250,
        },
    }

    def stage_object(name: str, value: Any) -> dict[str, Any]:
        path = stage / name
        raw = (json.dumps(value, sort_keys=True) + "\n").encode()
        path.write_bytes(raw)
        return {
            "path": str(remote / "code-v1" / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    fresh_cases = stage_object("fresh-dev-cases-v1.json", data)
    fresh_acceptance = stage_object("fresh-dev-independent-acceptance-v1.json", flags)
    training_acceptance = stage_object("training-independent-acceptance-v1.json", flags)
    training_result = stage_object("training-result.json", flags)
    training_physical = stage_object("training-physical-closure-v1.json", flags)
    config = {
        "fresh_dev_cases": fresh_cases,
        "fresh_dev_acceptance": fresh_acceptance,
        "training_acceptance": training_acceptance,
        "training_result": training_result,
        "training_physical_closure": training_physical,
        "training_config": {"path": "training", "bytes": 1, "sha256": "3" * 64},
        "proposal": {"path": "proposal", "bytes": 1, "sha256": "1" * 64},
        "proposal_review": {"path": "review", "bytes": 1, "sha256": "2" * 64},
        "model": {
            "identity": "source-identity",
            "artifact_manifest_sha256": "4" * 64,
        },
        "capture": {"total_source_tokens": 25_331, "total_raw_bytes": 26_561_478_656},
        "tensor_budget": {
            "serialized_bytes_maximum": 29_351_844_250,
            "new_bytes_maximum": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": dict(subject.CUDA_CONTRACT),
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    decoded: dict[str, bytes] = {
        "run.log": b"complete\n",
        "monitor.log": b"complete\n",
    }

    def put(name: str, value: Any) -> dict[str, Any]:
        raw = (json.dumps(value, sort_keys=True) + "\n").encode()
        decoded[name] = raw
        return {
            "path": str(parent / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    put(
        "dispatch.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-dispatch/v1",
            "monitor_pid": 12,
            "unix": 1.0,
            "config_sha256": hashlib.sha256(config_raw).hexdigest(),
            "output": str(run),
            **flags,
        },
    )
    put(
        "monitor-launch.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-monitor-launch/v1",
            "monitor_pid": 12,
            "unix": 1.0,
            "config_sha256": hashlib.sha256(config_raw).hexdigest(),
            "output": str(run),
            "arguments": [],
            **flags,
        },
    )
    launch = {
        "pid": 11,
        "monitor_pid": 12,
        "started_unix": 2.0,
        "timeout_seconds": 600,
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    put("launch.json", launch)
    put(
        "exit.json",
        {
            **launch,
            "finished_unix": 7.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    put(
        "run-v1/RUN.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-run/v1",
            "pid": 11,
            "started_unix": 3.0,
            "config_sha256": hashlib.sha256(config_raw).hexdigest(),
            **flags,
        },
    )
    combined = {
        "schema": "olmo-granite-primary-capacity-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": subject.canonical(ids),
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": sum(row["bytes"] for row in tensor_bindings),
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 64,
        "source_model": config["model"],
        "content_dtype": "float32",
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **flags,
    }
    new_manifest = put("run-v1/source/new-captures.jsonl", {})
    decoded["run-v1/source/new-captures.jsonl"] = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode() for row in records
    )
    new_manifest = {
        "path": str(run / "source/new-captures.jsonl"),
        "bytes": len(decoded["run-v1/source/new-captures.jsonl"]),
        "sha256": hashlib.sha256(
            decoded["run-v1/source/new-captures.jsonl"]
        ).hexdigest(),
    }
    combined_binding = put("run-v1/source/combined-manifest.json", combined)
    frozen_binding = put(
        "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
        {
            "schema": "olmo-granite-primary-capacity-source-captures-frozen/v1",
            "manifest": combined_binding,
            "new_manifest": new_manifest,
            "new_files": 64,
            "new_bytes": combined["new_bytes"],
            "source_only": True,
            "target_model_loaded": False,
            "training_performed": False,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            "frozen_unix": 5.0,
            **flags,
        },
    )
    inventory_binding = put(
        "run-v1/tensor-inventory.json",
        {
            "schema": "olmo-granite-primary-capacity-source-tensor-inventory/v1",
            "records": [
                {"case_id": row["case_id"], "file": row["file"]} for row in records
            ],
            "files": 64,
            "bytes": combined["new_bytes"],
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **flags,
        },
    )
    manifest_value = {"tensor_count": 0, "finite": True, "tensors": []}
    manifest_value["manifest_sha256"] = subject.canonical(manifest_value)
    before_binding = put("run-v1/parameter-before.json", manifest_value)
    after_binding = put("run-v1/parameter-after.json", manifest_value)
    cleanup_binding = put(
        "run-v1/source-cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    admission = {
        "schema": "olmo-granite-primary-capacity-source-capture-admission/v1",
        "gpu": {
            "uuid": subject.CUDA_CONTRACT["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 80 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1},
        "processes": [{"pid": 68068, "used_bytes": 1}, {"pid": 11, "used_bytes": 2}],
        "own_bytes": 2,
        "free_disk_bytes": 100 << 30,
        "unix": 3.0,
    }
    admission_binding = put("run-v1/admission.json", admission)
    storage_binding = put(
        "run-v1/storage-admission.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-storage-admission/v1",
            "new_bytes_maximum": 29_351_844_250,
            "reserve_bytes": 30 << 30,
            "free_bytes": 100 << 30,
            "passed": True,
            **flags,
        },
    )
    controls_binding = put(
        "run-v1/runtime-controls.json",
        {
            "schema": "olmo-granite-primary-capacity-source-runtime-controls/v1",
            "seed": 2026100222,
            "cuda_seeded": True,
            "cublas_workspace_config": ":4096:8",
            "cuda_visible_devices": subject.CUDA_CONTRACT["gpu_uuid"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 42 << 30,
            "device_total_memory": 80 << 30,
            **flags,
        },
    )
    stages = [
        "source-model-loaded",
        *(f"source-{value}-before-write" for value in range(1, 65)),
        "source-captures-frozen",
    ]
    resource_rows = [
        {
            "stage": stage_name,
            "gpu": dict(admission["gpu"]),
            "host_memory": dict(admission["host_memory"]),
            "processes": list(admission["processes"]),
            "own_bytes": 2,
            "free_disk_bytes": 100 << 30,
            "unix": 3.1 + index / 100,
            "allocated_bytes": 1,
            "reserved_bytes": 2,
            "peak_allocated_bytes": 2,
            "peak_reserved_bytes": 3,
        }
        for index, stage_name in enumerate(stages)
    ]
    decoded["run-v1/resources.jsonl"] = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode() for row in resource_rows
    )
    resources_binding = {
        "path": str(run / "resources.jsonl"),
        "bytes": len(decoded["run-v1/resources.jsonl"]),
        "sha256": hashlib.sha256(decoded["run-v1/resources.jsonl"]).hexdigest(),
    }
    timings_binding = put(
        "run-v1/source/timings.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-timings/v1",
            "model_load_seconds": 1.0,
            "parameter_manifest_before_seconds": 0.0,
            "capture_seconds": 2.0,
            "parameter_manifest_after_seconds": 0.0,
            "total_seconds": 3.0,
            **flags,
        },
    )
    result = {
        "schema": "olmo-granite-primary-capacity-source-capture-result/v1",
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": combined["new_bytes"],
        "runtime_seconds": 3.0,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{
            key: config[key]
            for key in (
                "fresh_dev_cases",
                "fresh_dev_acceptance",
                "training_acceptance",
                "training_result",
                "training_physical_closure",
                "proposal",
                "proposal_review",
            )
        },
        "training_config": {"path": "training", "bytes": 1, "sha256": "3" * 64},
        "admission": admission_binding,
        "storage_admission": storage_binding,
        "runtime_controls": controls_binding,
        "parameter_before": before_binding,
        "parameter_after": after_binding,
        "resources": resources_binding,
        "timings": timings_binding,
        "new_captures": new_manifest,
        "combined_manifest": combined_binding,
        "captures_frozen": frozen_binding,
        "tensor_inventory": inventory_binding,
        "cleanup": cleanup_binding,
        "strict_zero": True,
        **flags,
    }
    result_binding = put("run-v1/result.json", result)
    put(
        "run-v1/WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-primary-capacity-source-capture-work-complete/v1",
            "pid": 11,
            "completed_unix": 6.0,
            "config_sha256": hashlib.sha256(config_raw).hexdigest(),
            "result": result_binding,
            **flags,
        },
    )
    subject.validate_decoded_metadata(decoded, config_raw, stage, remote)
    bad = dict(decoded)
    bad_rows = json.loads(decoded["run-v1/resources.jsonl"].splitlines()[0])
    bad_rows["allocated_bytes"] = -1
    bad["run-v1/resources.jsonl"] = (
        (json.dumps(bad_rows) + "\n").encode()
        + b"\n".join(decoded["run-v1/resources.jsonl"].splitlines()[1:])
        + b"\n"
    )
    with pytest.raises(ValueError, match="semantic replay"):
        subject.validate_decoded_metadata(bad, config_raw, stage, remote)
