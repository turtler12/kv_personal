from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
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
    "coverage_capture_collect", HERE / "collect_capture_device_total_contract.py"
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
            "provenance": "latent_capacity_fresh_dev_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    return (
        {
            "schema": "qwen-granite-latent-capacity-source-combined-manifest/v1",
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
            "source_model": {"alias": "qwen3"},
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


def test_actual_frozen_upload_manifest_uses_code_v1_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = HERE / "upload-manifest-v1.json"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "aa2cf08ae2dafe6e4e637f912ba80b469cabde7752455302cd39f9da65cde0a6"
    )
    manifest = json.loads(raw)
    code = Path(manifest["remote_directory"])
    assert code.name == "code-v1"
    monkeypatch.setattr(subject, "REMOTE", code.parent)
    installed = subject.validate_upload_manifest(raw)
    assert set(installed) == subject.EXPECTED_INSTALLED
    assert all(
        record["path"] == str(code / name) for name, record in manifest["files"].items()
    )

    legacy = dict(manifest)
    legacy["remote_directory"] = str(code.parent)
    with pytest.raises(ValueError, match="upload manifest contract changed"):
        subject.validate_upload_manifest(
            (json.dumps(legacy, sort_keys=True) + "\n").encode()
        )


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


def test_remote_checker_is_metadata_first_and_all_fresh() -> None:
    source = subject.REMOTE_CHECK
    compile(source, "<coverage-capture-remote-check>", "exec")
    assert "signal.alarm(900)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert "'new_tensor_files_rehashed':64" in source
    assert "'feasibility_evidence_bound':True" in source
    assert "training_endpoint" not in source
    assert "endpoint_path" not in source
    assert "new-tensor-hash-progress" in source
    assert "accepted_fit_reuse" not in source
    assert "fit_physical" not in source
    assert "latent_capacity_fresh_dev_source_capture" in source
    assert "fresh DEV bucket/quartile balance changed" in source
    assert "range(1,65)" in source
    assert "canonical([proof['consumed_input_ids']])" in source
    assert (
        "canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']"
        in source
    )


def test_embedded_checker_binds_proposal_cohort_and_feasibility() -> None:
    source = subject.REMOTE_CHECK
    assert "qwen-granite-latent-capacity-proposal-independent-review/v1" in source
    assert "APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY" in source
    assert "qwen-granite-latent-capacity-cohort-independent-acceptance/v1" in source
    assert "ACCEPT_FROZEN_LATENT_CAPACITY_DEV64_COHORT" in source
    assert (
        "qwen-granite-latent-capacity-feasibility-independent-acceptance/v1" in source
    )
    assert "ACCEPT_VALID_LATENT_CAPACITY_FEASIBILITY" in source
    assert "PASS_LATENT_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE" in source
    assert "c3f6ab2cf3533d33572630d271f995247b2ce2ae56e4d3aad54f98d5ed8942b4" in source


def test_embedded_feasibility_validator_rejects_detached_evidence() -> None:
    tree = ast.parse(subject.REMOTE_CHECK)
    wanted = {"same_content", "validate_feasibility_evidence_remote"}
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in nodes if isinstance(node, ast.FunctionDef)} == wanted
    namespace: dict[str, Any] = {}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<feasibility>", "exec"),
        namespace,
    )
    config_binding = {
        "path": "/config",
        "bytes": 1,
        "sha256": "c3f6ab2cf3533d33572630d271f995247b2ce2ae56e4d3aad54f98d5ed8942b4",
    }
    result_binding = {"path": "/result", "bytes": 2, "sha256": "a" * 64}
    physical_binding = {"path": "/physical", "bytes": 3, "sha256": "b" * 64}
    config = {
        "feasibility_config": config_binding,
        "feasibility_result": result_binding,
        "feasibility_physical_closure": physical_binding,
    }
    accepted = {
        "schema": "qwen-granite-latent-capacity-feasibility-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_LATENT_CAPACITY_FEASIBILITY",
        "approved": True,
        "config_sha256": config_binding["sha256"],
        "config": config_binding,
        "result": result_binding,
        "physical_closure": physical_binding,
        "probes": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "strict_zero_cleanups": 4,
    }
    result = {
        "schema": "qwen-granite-latent-capacity-feasibility-result/v1",
        "config_sha256": config_binding["sha256"],
        "probes": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 4,
    }
    physical = {
        "schema": "qwen-granite-latent-capacity-feasibility-physical-closure/v1",
        "verdict": "PASS_LATENT_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE",
        "config_sha256": config_binding["sha256"],
        "result": result_binding,
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "strict_zero_cleanup": True,
        "task_pids_absent": [101, 102],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "contains_tensors": False,
    }
    validate = namespace["validate_feasibility_evidence_remote"]
    validate(accepted, result, physical, config)
    for target, key, value in (
        (result, "config_sha256", "f" * 64),
        (physical, "result", {"path": "/other", "bytes": 2, "sha256": "c" * 64}),
        (result, "endpoints_written", 1),
        (result, "tensor_values_written", 1),
    ):
        previous = target[key]
        target[key] = value
        with pytest.raises(RuntimeError, match="feasibility acceptance"):
            validate(accepted, result, physical, config)
        target[key] = previous


def test_cuda_contract_is_exact() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key, value in (
        ("minimum_free_bytes", (50 << 30) - 1),
        ("minimum_host_available_bytes", (64 << 30) - 1),
        ("external_owner_baseline", [{"pid": 1, "used_bytes": 1}]),
        ("device", "cuda:1"),
    ):
        with pytest.raises(ValueError, match="CUDA contract"):
            subject.validate_cuda_contract({**subject.CUDA_CONTRACT, key: value})


def configure_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "RAW_RESPONSE", root / "collector-response-v1.json")
    monkeypatch.setattr(subject, "CLAIM", root / "collector-once.claim")
    monkeypatch.setattr(subject, "DESTINATION", root / "retrieved-capture-v1")
    monkeypatch.setattr(subject, "PHYSICAL", root / "capture-physical-closure-v1.json")
    monkeypatch.setattr(subject, "ERROR", root / "collector-error-v1.json")
    monkeypatch.setattr(subject, "LOCAL_ERROR", root / "collector-local-error-v1.json")
    monkeypatch.setattr(subject, "PREHASH_RESPONSE", root / "prehash-response-v1.json")
    monkeypatch.setattr(subject, "PREHASH_RECEIPT", root / "prehash-receipt-v1.json")
    monkeypatch.setattr(subject, "PREHASH_CLAIM", root / "prehash-once.claim")
    monkeypatch.setattr(subject, "PREHASH_ERROR", root / "prehash-error-v1.json")
    monkeypatch.setattr(subject, "PREHASH_REVIEW", root / "prehash-review-v1.json")


def write_prehash_review(root: Path) -> None:
    module_file = subject.__file__
    assert module_file is not None
    for name in (
        "DEVICE-TOTAL-CONTRACT-AMENDMENT.md",
        "collect_capture.py",
        "test_collect_capture.py",
        "collect_capture_path_contract.py",
        "test_collect_capture_path_contract.py",
        "capture-collector-error-v1.json",
        "test_collect_capture_device_total_contract.py",
    ):
        path = root / name
        if not path.exists():
            path.write_bytes((HERE / name).read_bytes())
    paths = {
        "amendment": root / "DEVICE-TOTAL-CONTRACT-AMENDMENT.md",
        "original_collector": root / "collect_capture.py",
        "original_test": root / "test_collect_capture.py",
        "path_contract_collector": root / "collect_capture_path_contract.py",
        "path_contract_test": root / "test_collect_capture_path_contract.py",
        "failure": root / "capture-collector-error-v1.json",
        "prehash_claim": subject.PREHASH_CLAIM,
        "prehash_response": subject.PREHASH_RESPONSE,
        "prehash_receipt": subject.PREHASH_RECEIPT,
        "collector": Path(module_file).resolve(),
        "test": root / "test_collect_capture_device_total_contract.py",
    }
    review = {
        "schema": "qwen-granite-latent-capacity-source-capture-prehash-independent-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_PREHASH_FOR_SINGLE_PHYSICAL_VERIFICATION",
        "approved": True,
        "reviewed_by": "independent-test-reviewer",
        **{
            name: subject.bytes_binding(path.read_bytes(), path)
            for name, path in paths.items()
        },
        **subject.FLAGS,
    }
    subject.PREHASH_REVIEW.write_text(json.dumps(review))


def installed_inventory() -> dict[str, str]:
    return {
        name: hashlib.sha256(name.encode()).hexdigest()
        for name in subject.EXPECTED_INSTALLED
    }


def prehash_wire(
    installed: dict[str, str],
    *,
    nvml_total: int = 102_625_181_696,
    torch_total: int = 101_468_602_368,
) -> bytes:
    files = {
        name: {
            "path": str(subject.ATTEMPT / name),
            "bytes": 1,
            "sha256": hashlib.sha256(name.encode()).hexdigest(),
        }
        for name in subject.EXPECTED_METADATA
    }
    return (
        json.dumps(
            {
                "prehash": {
                    "schema": "qwen-granite-latent-capacity-source-capture-prehash-validation/v1",
                    "verdict": "PASS_METADATA_ONLY_PREHASH_VALIDATION",
                    "unix": 1.0,
                    "config": {
                        "path": str(
                            subject.REMOTE / "code-v1" / "protocol-gh200-v1.json"
                        ),
                        "bytes": 1,
                        "sha256": installed["protocol-gh200-v1.json"],
                    },
                    "installed": installed,
                    "prehash_metadata_validated": True,
                    "physical_tensor_files_observed": 64,
                    "declared_tensor_bytes": 64,
                    "nvml_total_bytes": nvml_total,
                    "torch_device_total_memory": torch_total,
                    "allocator_limit_bytes": 44 << 30,
                    "historical_files_rehashed": 0,
                    "new_tensor_files_rehashed": 0,
                    "tensor_values_loaded": 0,
                    "files": files,
                    **subject.FLAGS,
                }
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()


def test_prehash_receipt_separates_nvml_and_torch_capacity_domains() -> None:
    installed = installed_inventory()
    receipt = subject.decode_prehash_response(prehash_wire(installed), installed)
    assert receipt["nvml_total_bytes"] == 102_625_181_696
    assert receipt["torch_device_total_memory"] == 101_468_602_368
    assert receipt["new_tensor_files_rehashed"] == 0
    assert receipt["tensor_values_loaded"] == 0
    exact_allocator = subject.decode_prehash_response(
        prehash_wire(installed, torch_total=44 << 30), installed
    )
    assert exact_allocator["nvml_total_bytes"] == 102_625_181_696
    assert exact_allocator["torch_device_total_memory"] == 44 << 30
    with pytest.raises(ValueError, match="device capacity"):
        subject.decode_prehash_response(
            prehash_wire(installed, nvml_total=(44 << 30) - 1), installed
        )


def test_prehash_persists_raw_before_validation_and_never_requests_hash_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(subject.REMOTE / "code-v1"),
        "contains_tensors": False,
        "files": {
            name: {
                "path": str(subject.REMOTE / "code-v1" / name),
                "bytes": 1,
                "sha256": digest,
            }
            for name, digest in installed.items()
        },
    }
    (root / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    wire = prehash_wire(installed)
    calls: list[list[str]] = []

    def remote(_host: str, _script: str, arguments: list[str], **_kwargs: Any) -> Any:
        calls.append(arguments)
        return SimpleNamespace(stdout=wire.decode())

    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    receipt = subject.prehash()
    assert calls == [[str(subject.REMOTE), json.dumps(installed), "prehash"]]
    assert subject.PREHASH_RESPONSE.read_bytes() == wire
    assert json.loads(subject.PREHASH_RECEIPT.read_bytes()) == receipt
    assert receipt["new_tensor_files_rehashed"] == 0
    assert not subject.RAW_RESPONSE.exists()


def wire_payload(installed: dict[str, str]) -> bytes:
    config_sha = installed["protocol-gh200-v1.json"]
    rows: dict[str, bytes] = {name: b"{}\n" for name in subject.EXPECTED_METADATA}
    tensor_bindings = [
        {
            "path": str(subject.RUN / f"source/new/{index:04d}.pt"),
            "bytes": 1,
            "sha256": "a" * 64,
        }
        for index in range(64)
    ]
    combined_records = [
        {"case_id": f"case-{index:02d}", "order_index": index, "file": binding}
        for index, binding in enumerate(tensor_bindings)
    ]
    rows["run-v1/source/combined-manifest.json"] = (
        json.dumps({"records": combined_records, "new_bytes": 64}) + "\n"
    ).encode()
    rows["run-v1/tensor-inventory.json"] = (
        json.dumps(
            {
                "records": [
                    {"case_id": record["case_id"], "file": record["file"]}
                    for record in combined_records
                ],
                "files": 64,
                "bytes": 64,
            }
        )
        + "\n"
    ).encode()
    lifecycle = {
        "dispatch.json": {
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "monitor-launch.json": {
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "launch.json": {
            "pid": 10,
            "monitor_pid": 11,
            "started_unix": 2.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "run-v1/RUN.json": {
            "pid": 10,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "run-v1/result.json": {
            "schema": "qwen-granite-latent-capacity-source-capture-result/v1",
            "config_sha256": config_sha,
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "new_bytes": 64,
            "source_only": True,
            "training_performed": False,
            "target_model_loaded": False,
            "strict_zero": True,
            **subject.FLAGS,
        },
    }
    rows.update(
        {name: (json.dumps(value) + "\n").encode() for name, value in lifecycle.items()}
    )
    result_binding = {
        "path": str(subject.RUN / "result.json"),
        "bytes": len(rows["run-v1/result.json"]),
        "sha256": hashlib.sha256(rows["run-v1/result.json"]).hexdigest(),
    }
    work = {
        "pid": 10,
        "completed_unix": 4.0,
        "config_sha256": config_sha,
        "result": result_binding,
        **subject.FLAGS,
    }
    end = {
        "pid": 10,
        "monitor_pid": 11,
        "finished_unix": 5.0,
        "config_sha256": config_sha,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
        **subject.FLAGS,
    }
    rows["run-v1/WORK-COMPLETE.json"] = (json.dumps(work) + "\n").encode()
    rows["exit.json"] = (json.dumps(end) + "\n").encode()

    def remote_binding(name: str) -> dict[str, Any]:
        return {
            "path": str(subject.ATTEMPT / name),
            "bytes": len(rows[name]),
            "sha256": hashlib.sha256(rows[name]).hexdigest(),
        }

    closure = {
        "schema": "qwen-granite-latent-capacity-source-capture-physical-closure/v1",
        "verdict": "PASS_LATENT_CAPACITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "unix": 6.0,
        "config": {
            "path": str(subject.REMOTE / "code-v1" / "protocol-gh200-v1.json"),
            "bytes": 1,
            "sha256": config_sha,
        },
        "result": remote_binding("run-v1/result.json"),
        "work": remote_binding("run-v1/WORK-COMPLETE.json"),
        "exit": remote_binding("exit.json"),
        "installed": installed,
        "prehash_metadata_validated": True,
        "new_tensor_files_rehashed": 64,
        "new_tensor_bytes_rehashed": 64,
        "new_tensor_bindings": tensor_bindings,
        "feasibility_evidence_bound": True,
        "historical_files_rehashed": 0,
        "task_pids_absent": [10, 11],
        "original_lock_released": True,
        "external_owner_baseline": [],
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": {name: remote_binding(name) for name in rows},
        **subject.FLAGS,
    }
    return json.dumps(
        {
            "files": {
                name: base64.b64encode(value).decode() for name, value in rows.items()
            },
            "closure": closure,
        },
        sort_keys=True,
    ).encode()


def test_decode_publish_and_recovery_use_exact_raw_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    raw = wire_payload(installed)
    receipt = subject.finish(raw, installed)
    assert receipt["contains_tensors"] is False
    assert set(receipt["files"]) == subject.EXPECTED_METADATA
    assert (subject.DESTINATION / "run.log").read_bytes() == b"{}\n"


def test_raw_response_survives_decode_failure_and_recover_never_calls_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(subject.REMOTE / "code-v1"),
        "contains_tensors": False,
        "files": {
            name: {
                "path": str(subject.REMOTE / "code-v1" / name),
                "bytes": 1,
                "sha256": digest,
            }
            for name, digest in installed.items()
        },
    }
    (root / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    prehash_raw = prehash_wire(installed)
    subject.PREHASH_CLAIM.write_text("claim\n")
    subject.PREHASH_RESPONSE.write_bytes(prehash_raw)
    subject.PREHASH_RECEIPT.write_text(
        json.dumps(subject.decode_prehash_response(prehash_raw, installed))
    )
    write_prehash_review(root)
    raw = wire_payload(installed)
    calls = 0
    arguments_seen: list[list[str]] = []

    def remote(_host: str, _script: str, arguments: list[str], **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        arguments_seen.append(arguments)
        return SimpleNamespace(stdout=raw.decode())

    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    changed_receipt = json.loads(subject.PREHASH_RECEIPT.read_bytes())
    changed_receipt["nvml_total_bytes"] += 1
    subject.PREHASH_RECEIPT.write_text(json.dumps(changed_receipt))
    with pytest.raises(ValueError, match="independent review"):
        subject.collect()
    assert calls == 0
    subject.PREHASH_RECEIPT.write_text(
        json.dumps(subject.decode_prehash_response(prehash_raw, installed))
    )
    write_prehash_review(root)
    original = subject.finish
    monkeypatch.setattr(
        subject, "finish", lambda *_args: (_ for _ in ()).throw(ValueError("decode"))
    )
    with pytest.raises(ValueError, match="decode"):
        subject.collect()
    assert subject.RAW_RESPONSE.read_bytes() == raw
    assert subject.LOCAL_ERROR.exists()
    assert calls == 1
    assert arguments_seen == [[str(subject.REMOTE), json.dumps(installed), "collect"]]
    monkeypatch.setattr(subject, "finish", original)
    assert subject.main(["--recover"]) == 0
    assert calls == 1


def test_prehash_review_is_required_and_identity_stable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    prehash_raw = prehash_wire(installed)
    subject.PREHASH_CLAIM.write_text("claim\n")
    subject.PREHASH_RESPONSE.write_bytes(prehash_raw)
    subject.PREHASH_RECEIPT.write_text(
        json.dumps(subject.decode_prehash_response(prehash_raw, installed))
    )
    with pytest.raises(FileNotFoundError):
        subject.validate_prehash_review()
    write_prehash_review(root)
    artifacts, snapshots = subject.validate_prehash_review()
    assert artifacts["prehash_response"] == prehash_raw

    amendment = root / "DEVICE-TOTAL-CONTRACT-AMENDMENT.md"
    replacement = root / "replacement.md"
    replacement.write_bytes(amendment.read_bytes())
    os.replace(replacement, amendment)
    with pytest.raises(ValueError, match="changed before collection"):
        subject.revalidate_snapshots(snapshots)

    write_prehash_review(root)
    review = json.loads(subject.PREHASH_REVIEW.read_bytes())
    review["collector"]["sha256"] = "0" * 64
    subject.PREHASH_REVIEW.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="independent review"):
        subject.validate_prehash_review()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("pid", "physical"),
        ("result", "execution"),
        ("inventory", "physical"),
        ("tensor", "execution"),
        ("config", "execution"),
        ("config_path", "execution"),
    ],
)
def test_decoder_rejects_hostile_closure(kind: str, message: str) -> None:
    installed = installed_inventory()
    value = json.loads(wire_payload(installed))
    if kind == "pid":
        value["closure"]["task_pids_absent"] = [-1, 11]
    elif kind == "inventory":
        value["files"].pop("run.log")
    elif kind == "tensor":
        value["closure"]["new_tensor_bindings"][0]["sha256"] = "b" * 64
    elif kind == "config":
        value["closure"]["config"]["sha256"] = "b" * 64
    elif kind == "config_path":
        value["closure"]["config"]["path"] = str(
            subject.REMOTE / "protocol-gh200-v1.json"
        )
    else:
        name = "run-v1/result.json"
        result = json.loads(base64.b64decode(value["files"][name]))
        result["total_cases"] = 63
        raw = (json.dumps(result) + "\n").encode()
        value["files"][name] = base64.b64encode(raw).decode()
        record = value["closure"]["files"][name]
        record["bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        value["closure"]["result"] = dict(record)
    with pytest.raises(ValueError, match=message):
        subject.decode_response(json.dumps(value).encode(), installed)


def test_remote_checker_enforces_lifecycle_resources_and_stable_reads() -> None:
    source = subject.REMOTE_CHECK
    for needle in (
        "launch['pid']<=0",
        "launch['pid']==launch['monitor_pid']",
        "dispatch['unix']>launch['started_unix']",
        "row['gpu']['total_bytes']!=admission['gpu']['total_bytes']",
        "row['allocated_bytes']>row['reserved_bytes']",
        "row['unix']<last_unix",
        "mode=='prehash'",
        "getattr(os,'O_NOFOLLOW',0)",
        "new source tensor changed during hash",
        "monitor['arguments']!=['/home/ubuntu/model-mesh-20260926/runtime/bin/python'",
    ):
        assert needle in source


def test_write_all_handles_partial_os_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "value"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    original = os.write

    def partial(fd: int, raw: Any) -> int:
        return original(fd, bytes(raw[:3]))

    monkeypatch.setattr(subject.os, "write", partial)
    try:
        subject.write_all(descriptor, b"0123456789")
    finally:
        os.close(descriptor)
    assert path.read_bytes() == b"0123456789"


def test_publish_completes_and_verifies_partial_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    original = os.write

    def partial(descriptor: int, raw: Any) -> int:
        return original(descriptor, bytes(raw[:3]))

    monkeypatch.setattr(subject.os, "write", partial)
    subject.publish({"run.log": b"0123456789"})
    assert (subject.DESTINATION / "run.log").read_bytes() == b"0123456789"


def test_publish_refuses_competing_destination_at_atomic_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    original = subject._rename_noreplace

    def race(source: Path, destination: Path) -> None:
        destination.mkdir()
        original(source, destination)

    monkeypatch.setattr(subject, "_rename_noreplace", race)
    with pytest.raises(OSError):
        subject.publish({"run.log": b"value"})
    assert subject.DESTINATION.is_dir()
    assert list(subject.DESTINATION.iterdir()) == []


def test_receipt_failure_rolls_back_only_owned_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    monkeypatch.setattr(
        subject.os,
        "link",
        lambda *_args: (_ for _ in ()).throw(OSError("receipt failure")),
    )
    with pytest.raises(OSError, match="receipt failure"):
        subject.finish(wire_payload(installed), installed)
    assert not subject.DESTINATION.exists()
    assert not subject.PHYSICAL.exists()


def test_actual_embedded_remote_checker_reaches_local_decoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    study = tmp_path / "study"
    code = study / "code-v1"
    attempt = study / "attempt-v1"
    run = attempt / "run-v1"
    source_dir = run / "source"
    new_dir = source_dir / "new"
    monkeypatch.setattr(subject, "REMOTE", study)
    monkeypatch.setattr(subject, "ATTEMPT", attempt)
    monkeypatch.setattr(subject, "RUN", run)
    code.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    installed = installed_inventory()
    for name in subject.EXPECTED_INSTALLED:
        (code / name).write_text("# reviewed fixture\n")

    flags = dict(subject.FLAGS)
    ids = [f"case-{index:02d}" for index in range(64)]
    token_total = 64
    raw_total = token_total * 36 * 2048 * 4
    serialized_maximum = raw_total + (1 << 20)
    cases = []
    for index, case_id in enumerate(ids):
        prefix = [index]
        bucket = ("approximately-256", "approximately-512")[index // 32]
        quartile = ("q1", "q2", "q3", "q4")[(index % 32) // 8]
        cases.append(
            {
                "id": case_id,
                "article_sha256": hashlib.sha256(
                    f"article-{index}".encode()
                ).hexdigest(),
                "study_split": "candidate_validation",
                "prefix_bucket": bucket,
                "granite_prefix_quantile_stratum": quartile,
                "render_checks": {
                    "qwen3": {
                        "prefix_tokens": 1,
                        "prefix_ids": {
                            "count": 1,
                            "sha256": subject.canonical(prefix),
                        },
                    }
                },
            }
        )
    order_sha = subject.canonical(ids)
    data = {
        "schema": "qwen-granite-latent-capacity-cases/v1",
        "validation_ids": ids,
        "validation_cases": cases,
        "validation_order_sha256": order_sha,
        "source_prefix_tokens_total": token_total,
        "projected_source_capture_raw_bytes": raw_total,
        "storage_projection": {"source_serialized_bytes_maximum": serialized_maximum},
    }

    external = tmp_path / "inputs"
    external.mkdir()

    def dump(name: str, value: Any) -> dict[str, Any]:
        path = external / name
        raw = (
            value.encode()
            if isinstance(value, str)
            else (json.dumps(value, sort_keys=True) + "\n").encode()
        )
        path.write_bytes(raw)
        return file_binding(path)

    proposal = dump("PROPOSAL.md", "proposal\n")
    proposal_review = dump(
        "proposal-review.json",
        {
            "schema": "qwen-granite-latent-capacity-proposal-independent-review/v1",
            "verdict": "APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY",
            "approved": True,
            "proposal": proposal,
            **flags,
        },
    )
    data_binding = dump("cases.json", data)
    fresh = dump(
        "fresh.json",
        {
            "schema": "qwen-granite-latent-capacity-cohort-independent-acceptance/v1",
            "verdict": "ACCEPT_FROZEN_LATENT_CAPACITY_DEV64_COHORT",
            "approved": True,
            "unique_cases": 64,
            "unique_articles": 64,
            "wrong_source_donors_verified": 64,
            "order_sha256": order_sha,
            "source_prefix_tokens_total": token_total,
            "source_raw_bytes": raw_total,
            "source_serialized_maximum": serialized_maximum,
            "data": data_binding,
            **flags,
        },
    )
    feasibility_config = dump(
        "feasibility-config.json",
        {"schema": "qwen-granite-latent-capacity-feasibility-config/v1"},
    )
    feasibility_result_value = {
        "schema": "qwen-granite-latent-capacity-feasibility-result/v1",
        "config_sha256": feasibility_config["sha256"],
        "probes": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 4,
        **flags,
    }
    feasibility_result = dump("feasibility-result.json", feasibility_result_value)
    feasibility_physical_value = {
        "schema": "qwen-granite-latent-capacity-feasibility-physical-closure/v1",
        "verdict": "PASS_LATENT_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE",
        "config_sha256": feasibility_config["sha256"],
        "result": feasibility_result,
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "strict_zero_cleanup": True,
        "task_pids_absent": [700000001, 700000002],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "contains_tensors": False,
        **flags,
    }
    feasibility_physical = dump("feasibility-physical.json", feasibility_physical_value)
    feasibility_acceptance = dump(
        "feasibility-acceptance.json",
        {
            "schema": "qwen-granite-latent-capacity-feasibility-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_LATENT_CAPACITY_FEASIBILITY",
            "approved": True,
            "config_sha256": feasibility_config["sha256"],
            "config": feasibility_config,
            "result": feasibility_result,
            "physical_closure": feasibility_physical,
            "probes": 4,
            "forward_backward_passes": 8,
            "optimizer_steps": 4,
            "strict_zero_cleanups": 4,
            **flags,
        },
    )
    model_manifest = dump("model.json", {"schema": "model/v1"})
    helper_bindings = {
        name: dump(f"{name}.py", "VALUE = 1\n")
        for name in (
            "roster_runtime",
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "transfer_runtime",
        )
    }
    code_bindings = {
        "driver": file_binding(code / "capture_phase.py"),
        "launcher": file_binding(code / "launch_capture.py"),
    }
    config = {
        "schema": "qwen-granite-latent-capacity-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helper_bindings,
        "code": code_bindings,
        "manifest": model_manifest,
        "proposal": proposal,
        "proposal_review": proposal_review,
        "feasibility_config": feasibility_config,
        "fresh_dev_cases": data_binding,
        "fresh_dev_acceptance": fresh,
        "feasibility_acceptance": feasibility_acceptance,
        "feasibility_result": feasibility_result,
        "feasibility_physical_closure": feasibility_physical,
        "model": {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": token_total,
            "total_raw_bytes": raw_total,
            "new_source_tokens": token_total,
            "new_raw_bytes": raw_total,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": serialized_maximum,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": dict(subject.CUDA_CONTRACT),
        "lock": {
            "path": "/fixture/lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": str(attempt),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": flags,
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_sha = hashlib.sha256(config_raw).hexdigest()
    (code / "protocol-gh200-v1.json").write_bytes(config_raw)
    installed = {
        name: hashlib.sha256((code / name).read_bytes()).hexdigest()
        for name in subject.EXPECTED_INSTALLED
    }
    child, monitor_pid = 700000011, 700000012

    def write_json(relative: str, value: Any) -> None:
        path = attempt / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n")

    dispatch = {
        "schema": "qwen-granite-latent-capacity-source-capture-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": 1.0,
        "config_sha256": config_sha,
        "output": str(run),
        **flags,
    }
    write_json("dispatch.json", dispatch)
    write_json(
        "monitor-launch.json",
        {
            **dispatch,
            "schema": "qwen-granite-latent-capacity-source-capture-monitor-launch/v1",
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(code / "launch_capture.py"),
                "--config",
                str(code / "protocol-gh200-v1.json"),
                "--config-sha256",
                config_sha,
                "--monitor",
            ],
        },
    )
    launch = {
        "pid": child,
        "monitor_pid": monitor_pid,
        "started_unix": 2.0,
        "timeout_seconds": 900,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    write_json("launch.json", launch)
    write_json(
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
    write_json(
        "run-v1/RUN.json",
        {
            "schema": "qwen-granite-latent-capacity-source-capture-run/v1",
            "pid": child,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            **flags,
        },
    )
    records = []
    for index, (case_id, case) in enumerate(zip(ids, cases, strict=True)):
        tensor = new_dir / f"{index:04d}.pt"
        tensor.write_bytes(bytes([index % 251 + 1]))
        tensor_binding = file_binding(tensor)
        observed = tensor.stat()
        consumed = [index]
        geometry = {
            "schema_version": "mesh-render-geometry/v1",
            "token_count": 1,
            "character_count": 1,
            "region_count": 1,
            "regions": [
                {
                    "kind": "semantic",
                    "name": "document",
                    "char_start": 0,
                    "char_end": 1,
                    "added_points": [],
                    "token_pieces": [{"token": 0}],
                }
            ],
        }
        proof = {
            "consumed_input_ids": consumed,
            "input_ids_sha256": subject.canonical([consumed]),
            "input_tokens": 1,
            "resulting_cache_tokens": 1,
        }
        trace = {
            "model_id": "qwen3",
            "purpose": "source-prefix-capture",
            "process_id": child,
            "input_tokens": 1,
            "input_ids_sha256": proof["input_ids_sha256"],
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": 1,
            "generated_native_prefix": True,
            "used_native_prefix": True,
            "model_artifacts_sha256": config["model"]["artifact_manifest_sha256"],
        }
        records.append(
            {
                "case_id": case_id,
                "order_index": index,
                "study_split": "candidate_validation",
                "provenance": "latent_capacity_fresh_dev_source_capture",
                "file": tensor_binding,
                "stat_identity": {
                    "path": str(tensor),
                    "bytes": observed.st_size,
                    "device": observed.st_dev,
                    "inode": observed.st_ino,
                    "mtime_ns": observed.st_mtime_ns,
                },
                "shape": [36, 1, 2048],
                "dtype": "torch.float32",
                "article_sha256": case["article_sha256"],
                "source_model_identity": config["model"]["identity"],
                "source_artifact_manifest_sha256": config["model"][
                    "artifact_manifest_sha256"
                ],
                "source_geometry": geometry,
                "render_check": case["render_checks"]["qwen3"],
                "prefix_ids_sha256": subject.canonical(consumed),
                "source_only_trace": [trace],
                "prefill_proof": proof,
                "content_hash_computed_once_at_finalization": True,
                **flags,
            }
        )
    new_bytes = sum(row["file"]["bytes"] for row in records)
    journal = "".join(json.dumps(row, sort_keys=True) + "\n" for row in records)
    (source_dir / "new-captures.jsonl").write_text(journal)
    combined = {
        "schema": "qwen-granite-latent-capacity-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": subject.canonical(ids),
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": new_bytes,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 64,
        "source_model": config["model"],
        "content_dtype": "float32",
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **flags,
    }
    write_json("run-v1/source/combined-manifest.json", combined)
    write_json(
        "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
        {
            "schema": "qwen-granite-latent-capacity-source-captures-frozen/v1",
            "manifest": file_binding(source_dir / "combined-manifest.json"),
            "new_manifest": file_binding(source_dir / "new-captures.jsonl"),
            "new_files": 64,
            "new_bytes": new_bytes,
            "source_only": True,
            "target_model_loaded": False,
            "training_performed": False,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            "frozen_unix": 5.0,
            **flags,
        },
    )
    write_json(
        "run-v1/tensor-inventory.json",
        {
            "schema": "qwen-granite-latent-capacity-source-tensor-inventory/v1",
            "records": [
                {"case_id": row["case_id"], "file": row["file"]} for row in records
            ],
            "files": 64,
            "bytes": new_bytes,
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **flags,
        },
    )
    manifest_value = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [
            {
                "name": "weight",
                "shape": [1],
                "count": 1,
                "dtype": "torch.float32",
                "device": "cuda:0",
                "native_sha256": "a" * 64,
                "finite": True,
            }
        ],
    }
    manifest_value["manifest_sha256"] = subject.canonical(
        {key: manifest_value[key] for key in ("tensor_count", "finite", "tensors")}
    )
    write_json("run-v1/parameter-before.json", manifest_value)
    write_json("run-v1/parameter-after.json", manifest_value)
    write_json(
        "run-v1/source-cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    write_json(
        "run-v1/runtime-controls.json",
        {
            "schema": "qwen-granite-latent-capacity-source-runtime-controls/v1",
            "seed": 2026100222,
            "cuda_seeded": True,
            "cublas_workspace_config": ":4096:8",
            "cuda_visible_devices": config["cuda"]["gpu_uuid"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 44 << 30,
            "device_total_memory": 101_468_602_368,
            **flags,
        },
    )
    admission = {
        "schema": "qwen-granite-latent-capacity-source-capture-admission/v1",
        "gpu": {
            "uuid": config["cuda"]["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 102_625_181_696,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 100 << 30,
        "unix": 3.1,
    }
    write_json("run-v1/admission.json", admission)
    write_json(
        "run-v1/storage-admission.json",
        {
            "schema": "qwen-granite-latent-capacity-source-capture-storage-admission/v1",
            "new_bytes_maximum": serialized_maximum,
            "reserve_bytes": 30 << 30,
            "free_bytes": 100 << 30,
            "passed": True,
            **flags,
        },
    )
    resource_rows = []
    stages = [
        "source-model-loaded",
        *[f"source-{index}-before-write" for index in range(1, 65)],
        "source-captures-frozen",
    ]
    for offset, stage_name in enumerate(stages):
        resource_rows.append(
            {
                "stage": stage_name,
                "gpu": admission["gpu"],
                "host_memory": admission["host_memory"],
                "processes": [{"pid": child, "used_bytes": 1 << 30}],
                "own_bytes": 1 << 30,
                "free_disk_bytes": 90 << 30,
                "unix": 3.2 + offset / 100,
                "allocated_bytes": 1,
                "reserved_bytes": 2,
                "peak_allocated_bytes": 2,
                "peak_reserved_bytes": 3,
            }
        )
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in resource_rows)
    )
    write_json(
        "run-v1/source/timings.json",
        {
            "schema": "qwen-granite-latent-capacity-source-capture-timings/v1",
            "model_load_seconds": 1.0,
            "parameter_manifest_before_seconds": 0.0,
            "capture_seconds": 1.0,
            "parameter_manifest_after_seconds": 0.0,
            "total_seconds": 2.0,
            **flags,
        },
    )
    input_keys = (
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "feasibility_acceptance",
        "feasibility_result",
        "feasibility_physical_closure",
        "proposal",
        "proposal_review",
        "feasibility_config",
    )
    bound = {
        "admission": "admission.json",
        "storage_admission": "storage-admission.json",
        "runtime_controls": "runtime-controls.json",
        "parameter_before": "parameter-before.json",
        "parameter_after": "parameter-after.json",
        "resources": "resources.jsonl",
        "timings": "source/timings.json",
        "new_captures": "source/new-captures.jsonl",
        "combined_manifest": "source/combined-manifest.json",
        "captures_frozen": "source/SOURCE-CAPTURES-FROZEN.json",
        "tensor_inventory": "tensor-inventory.json",
        "cleanup": "source-cleanup.json",
    }
    result = {
        "schema": "qwen-granite-latent-capacity-source-capture-result/v1",
        "config_sha256": config_sha,
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": new_bytes,
        "runtime_seconds": 2.0,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{name: config[name] for name in input_keys},
        **{name: file_binding(run / filename) for name, filename in bound.items()},
        "strict_zero": True,
        **flags,
    }
    write_json("run-v1/result.json", result)
    write_json(
        "run-v1/WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-latent-capacity-source-capture-work-complete/v1",
            "pid": child,
            "completed_unix": 6.0,
            "config_sha256": config_sha,
            "result": file_binding(run / "result.json"),
            **flags,
        },
    )
    (attempt / "run.log").write_text("run\n")
    (attempt / "monitor.log").write_text("monitor\n")
    script = (
        subject.REMOTE_CHECK.replace(
            "'2bf09f61fd4f01396cdd93a65e6096e7d6e73ea4237b9af75dbab7b009ca3050'",
            repr(order_sha),
        )
        .replace("25949", str(token_total))
        .replace("7652671488", str(raw_total))
        .replace("8552156365", str(serialized_maximum))
        .replace(
            "'c3f6ab2cf3533d33572630d271f995247b2ce2ae56e4d3aad54f98d5ed8942b4'",
            repr(feasibility_config["sha256"]),
        )
    )
    lock_start = script.index(
        "with pathlib.Path(config['lock']['path']).open('r') as lock:"
    )
    lock_end = script.index("owner_text=subprocess.check_output", lock_start)
    script = script[:lock_start] + "\n" + script[lock_end:]
    script = script.replace(
        "or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}",
        "or config['lock']!=config['lock']",
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(nvidia.stat().st_mode | stat.S_IXUSR)
    completed = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "prehash"],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert completed.returncode == 0, completed.stderr
    prehash = subject.decode_prehash_response(completed.stdout.encode(), installed)
    assert prehash["new_tensor_files_rehashed"] == 0
    assert prehash["nvml_total_bytes"] == 102_625_181_696
    assert prehash["torch_device_total_memory"] == 101_468_602_368
    assert "new-tensor-hash-progress" not in completed.stderr
    completed = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "collect"],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert completed.returncode == 0, completed.stderr
    decoded, closure = subject.decode_response(completed.stdout.encode(), installed)
    assert set(decoded) == subject.EXPECTED_METADATA
    assert closure["new_tensor_files_rehashed"] == 64
    controls_path = run / "runtime-controls.json"
    controls = json.loads(controls_path.read_text())
    controls["device_total_memory"] = 44 << 30
    write_json("run-v1/runtime-controls.json", controls)
    exact_result = json.loads((run / "result.json").read_text())
    exact_result["runtime_controls"] = file_binding(controls_path)
    write_json("run-v1/result.json", exact_result)
    exact_work = json.loads((run / "WORK-COMPLETE.json").read_text())
    exact_work["result"] = file_binding(run / "result.json")
    write_json("run-v1/WORK-COMPLETE.json", exact_work)
    exact_capacity = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "prehash"],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert exact_capacity.returncode == 0, exact_capacity.stderr
    exact_receipt = subject.decode_prehash_response(
        exact_capacity.stdout.encode(), installed
    )
    assert exact_receipt["nvml_total_bytes"] == 102_625_181_696
    assert exact_receipt["torch_device_total_memory"] == 44 << 30
    extra_tensor = run / "source" / "unmanifested.pt"
    extra_tensor.write_bytes(b"extra")
    extra = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "collect"],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert extra.returncode != 0
    assert "physical tensor inventory changed" in extra.stderr
    extra_tensor.unlink()
    replacement_script = script.replace(
        "metadata={};metadata_bindings={}",
        "replacement=run/'result.replacement'\n"
        "replacement.write_bytes(raw(run/'result.json'))\n"
        "os.replace(replacement,run/'result.json')\n"
        "metadata={};metadata_bindings={}",
        1,
    )
    replaced = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "collect"],
        input=replacement_script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert replaced.returncode != 0
    assert "remote metadata replaced after snapshot" in replaced.stderr
    hostile_rows = [
        json.loads(line) for line in (run / "resources.jsonl").read_text().splitlines()
    ]
    hostile_rows[0]["allocated_bytes"] = hostile_rows[0]["reserved_bytes"] + 1
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in hostile_rows)
    )
    hostile_result = json.loads((run / "result.json").read_text())
    hostile_result["resources"] = file_binding(run / "resources.jsonl")
    write_json("run-v1/result.json", hostile_result)
    hostile_work = json.loads((run / "WORK-COMPLETE.json").read_text())
    hostile_work["result"] = file_binding(run / "result.json")
    write_json("run-v1/WORK-COMPLETE.json", hostile_work)
    hostile = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed), "collect"],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert hostile.returncode != 0
    assert "resource cap changed" in hostile.stderr
