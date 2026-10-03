from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch


HERE = Path(__file__).parent
STUDY = HERE.parent
RETRY = STUDY / "cublas-retry-v1"
ACTUAL_RUN = RETRY / "retrieved-v1" / "gh200" / "run-v1"


def module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


EVALUATE = module("latent_evaluate_outcome", HERE / "evaluate_outcome.py")
VERIFY = module("latent_verify_completion", HERE / "verify_completion.py")


def score(documents: int, r2: float) -> dict[str, Any]:
    total = float(documents * 8)
    return {
        "documents": documents,
        "samples_per_document": 8,
        "sse": total * (1.0 - r2),
        "total": total,
        "pooled_r2": r2,
        "document_r2": [r2] * documents,
        "article_macro_r2": r2,
    }


def ridge_arm(
    fit_documents: int, eval_documents: int, width: int, r2: float
) -> dict[str, Any]:
    fit_samples = fit_documents * 8
    return {
        "fit_samples": fit_samples,
        "eval_samples": eval_documents * 8,
        "target_width": 3072,
        "target_fit_mean_finite": True,
        "kernel": {
            "samples": fit_samples,
            "trace": float(fit_samples),
            "mean_diagonal": 1.0,
            "eigenvalues": [1.0] * fit_samples,
            "numerical_rank": fit_samples,
            "effective_rank": float(fit_samples),
            "ridge_effective_degrees_of_freedom": float(fit_samples) / 1.01,
            "regularized_condition_number": 1.0,
            "ridge_lambda": 0.01,
            "ridge_fraction": 0.01,
        },
        "fit": {"k": score(fit_documents, r2), "v": score(fit_documents, r2)},
        "eval": {"k": score(eval_documents, r2), "v": score(eval_documents, r2)},
        "features": {
            "blocks": 1,
            "block_widths": [width],
            "combined_width": width,
            "projected_width": 256 if width == 6144 else None,
            "scale_floor": 1e-6,
            "fit_only_normalization": True,
            "minimum_scales": [1.0],
            "maximum_scales": [1.0],
        },
    }


def layers(
    fit_documents: int, eval_documents: int, gain: float = 0.03
) -> list[dict[str, Any]]:
    rows = []
    treated = set(EVALUATE.TREATED)
    for layer in range(32):
        raw_width = 6144 if layer in treated else 4096
        latent = ridge_arm(fit_documents, eval_documents, 256, 0.0)
        raw = ridge_arm(
            fit_documents, eval_documents, raw_width, gain if layer in treated else 0.0
        )
        projected = ridge_arm(fit_documents, eval_documents, 6144, 0.0)
        rows.append(
            {
                "latent": latent,
                "uncompressed": raw,
                "anchor": ridge_arm(fit_documents, eval_documents, 2048, 0.0),
                "projected": projected,
                "within_document_rotation": ridge_arm(
                    fit_documents, eval_documents, raw_width, 0.0
                ),
                "geometry_moment_uncompressed": ridge_arm(
                    fit_documents, eval_documents, raw_width, 0.0
                ),
                "fit_mean_control": {
                    "k": {
                        "documents": eval_documents,
                        "sse": 1.0,
                        "total": 1.0,
                        "pooled_r2": 0.0,
                        "article_macro_r2": 0.0,
                    },
                    "v": {
                        "documents": eval_documents,
                        "sse": 1.0,
                        "total": 1.0,
                        "pooled_r2": 0.0,
                        "article_macro_r2": 0.0,
                    },
                },
            }
        )
    return rows


def write(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": EVALUATE.sha256(path),
    }


def test_actual_retry_protocol_is_consumable() -> None:
    protocol = RETRY / "protocol-gh200-v1.json"
    EVALUATE.validate_protocol(
        json.loads(protocol.read_text()), protocol, EVALUATE.sha256(protocol)
    )
    manifest = json.loads((RETRY / "upload-manifest-v1.json").read_text())
    assert (
        manifest["schema"] == "qwen-phi-latent-bottleneck-probe-cublas-retry-upload/v1"
    )
    assert len(manifest["files"]) == 15


def test_actual_completed_retry_replays_end_to_end() -> None:
    protocol_path = RETRY / "protocol-gh200-v1.json"
    value = EVALUATE.evaluate(
        ACTUAL_RUN, protocol_path, EVALUATE.sha256(protocol_path), torch
    )
    assert value["execution_valid"] is True
    assert (
        value["independent_replay"]["classification"]
        == "LATENT_BOTTLENECK_LINEAR_SIGNAL"
    )
    assert value["result"]["bytes"] == 8_124_694


def test_all_layers_controls_and_independent_gate_replay() -> None:
    selection = layers(32, 32)
    outer = layers(64, 64)
    EVALUATE.validate_layers(selection, 32, 32, "selection")
    EVALUATE.validate_layers(outer, 64, 64, "outer")
    assert EVALUATE.independent_gate(selection, torch)["passed"] is True
    selection[3]["uncompressed"]["eval"]["k"] = score(32, -1.0)
    assert (
        EVALUATE.independent_gate(selection, torch)["joint_strictly_improved_layers"]
        == 24
    )


def test_layer_validation_rejects_control_or_feature_schema_mutation() -> None:
    records = layers(32, 32)
    records[0].pop("anchor")
    with pytest.raises(ValueError, match="control inventory"):
        EVALUATE.validate_layers(records, 32, 32, "selection")
    records = layers(32, 32)
    records[3]["uncompressed"]["features"]["block_widths"] = [1]
    with pytest.raises(ValueError, match="normalization"):
        EVALUATE.validate_layers(records, 32, 32, "selection")
    records = layers(32, 32)
    records[3]["uncompressed"]["kernel"]["effective_rank"] += 1.0
    with pytest.raises(ValueError, match="kernel diagnostic"):
        EVALUATE.validate_layers(records, 32, 32, "selection")


def test_historical_samples_are_statted_not_rehashed(tmp_path: Path) -> None:
    sample_rows, physical_rows = [], []
    mapping: dict[str, Path] = {}
    for index in range(128):
        path = tmp_path / "samples" / f"{index}.pt"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(bytes([index % 251]))
        stat = path.stat()
        remote = f"/remote/sample-{index}.pt"
        mapping[remote] = path
        digest = VERIFY.sha256(path)
        sample_rows.append(
            {
                "case_id": f"case-{index}",
                "positions": list(range(128)),
                "probe_positions": list(range(8)),
                "sample": {"path": remote, "bytes": 1, "sha256": digest},
            }
        )
        physical_rows.append(
            {
                "case_id": f"case-{index}",
                "bytes": 1,
                "sha256": digest,
                "device": stat.st_dev,
                "inode": stat.st_ino,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    manifest_remote, closure_remote, acceptance_remote = (
        "/remote/manifest.json",
        "/remote/closure.json",
        "/remote/acceptance.json",
    )
    mapping[manifest_remote] = tmp_path / "manifest.json"
    mapping[closure_remote] = tmp_path / "closure.json"
    mapping[acceptance_remote] = tmp_path / "acceptance.json"
    manifest_binding = write(
        mapping[manifest_remote],
        {
            "schema": "qwen-phi-multisource-samples/v1",
            "rows": sample_rows,
            **EVALUATE.FLAGS,
        },
    )
    closure_binding = write(
        mapping[closure_remote],
        {
            "schema": "multisource-physical-completion/v1",
            "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE",
            "protocol_sha256": "a" * 64,
            "result_sha256": "b" * 64,
            "samples": physical_rows,
        },
    )
    acceptance_binding = write(
        mapping[acceptance_remote],
        {
            "schema": "qwen-phi-multisource-probe-independent-acceptance/v1",
            "verdict": "ACCEPT_COMPLETE_SUPPORTED_DIAGNOSTIC",
            "physical_completion_sha256": closure_binding["sha256"],
            "protocol_sha256": "a" * 64,
            "result_sha256": "b" * 64,
            **EVALUATE.FLAGS,
        },
    )
    protocol = {
        "inputs": {
            "sample_manifest": {**manifest_binding, "path": manifest_remote},
            "sample_physical_completion_v1": {
                **closure_binding,
                "path": closure_remote,
            },
            "sample_independent_acceptance_v1": {
                **acceptance_binding,
                "path": acceptance_remote,
            },
        }
    }
    result = VERIFY.historical_inputs(protocol, mapping.__getitem__)
    assert result["files_statted"] == 128
    assert result["files_rehashed"] == 0
    path = mapping["/remote/sample-0.pt"]
    path.write_bytes(b"xx")
    with pytest.raises(ValueError, match="physical identity"):
        VERIFY.historical_inputs(protocol, mapping.__getitem__)


def test_lifecycle_requires_exit_zero_and_strict_cleanup(tmp_path: Path) -> None:
    protocol_sha = "a" * 64
    parent, run = tmp_path / "attempt", tmp_path / "attempt" / "run-v1"
    run.mkdir(parents=True)
    result = {"protocol_sha256": protocol_sha, **EVALUATE.FLAGS}
    result_binding = write(run / "result.json", result)
    cleanup_binding = write(
        run / "cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    write(
        run / "RUN.json",
        {"pid": 1234, "protocol_sha256": protocol_sha, **EVALUATE.FLAGS},
    )
    write(
        run / "WORK-COMPLETE.json",
        {
            "result": result_binding,
            "cleanup": cleanup_binding,
            "exit_status": 0,
            "protocol_sha256": protocol_sha,
            **EVALUATE.FLAGS,
        },
    )
    write(parent / "dispatch.json", {"protocol_sha256": protocol_sha, **EVALUATE.FLAGS})
    write(parent / "monitor-launch.json", {"monitor_pid": 5678, **EVALUATE.FLAGS})
    write(parent / "launch.json", {"pid": 1234, "monitor_pid": 5678, **EVALUATE.FLAGS})
    write(
        parent / "exit.json",
        {
            "pid": 1234,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "error": None,
            **EVALUATE.FLAGS,
        },
    )
    _, pid, monitor_pid = VERIFY.lifecycle(
        tmp_path, {"output_root": str(parent)}, protocol_sha, tmp_path / "proc"
    )
    assert (pid, monitor_pid) == (1234, 5678)
    exited = json.loads((parent / "exit.json").read_text())
    exited["returncode"] = 1
    (parent / "exit.json").write_text(json.dumps(exited))
    with pytest.raises(ValueError, match="outer completion"):
        VERIFY.lifecycle(
            tmp_path, {"output_root": str(parent)}, protocol_sha, tmp_path / "proc"
        )


def test_endpoint_rehash_crosslinks_prior_physical_closure(tmp_path: Path) -> None:
    checkpoint = tmp_path / "endpoint.pt"
    checkpoint.write_bytes(b"endpoint")
    stat = checkpoint.stat()
    checkpoint_binding = {
        "path": "/remote/endpoint.pt",
        "bytes": stat.st_size,
        "sha256": VERIFY.sha256(checkpoint),
    }
    endpoint_path, receiver_path = (
        tmp_path / "endpoint.json",
        tmp_path / "receiver.json",
    )
    endpoint_binding = write(endpoint_path, {"checkpoint": checkpoint_binding})
    receiver_binding = write(
        receiver_path,
        {
            "frozen_evidence": {
                "endpoints": {
                    "multisource": {
                        **checkpoint_binding,
                        "rehashed": True,
                        "device": stat.st_dev,
                        "inode": stat.st_ino,
                        "mtime_ns": stat.st_mtime_ns,
                    }
                }
            }
        },
    )
    protocol = {
        "inputs": {
            "endpoint_record": {**endpoint_binding, "path": "/remote/endpoint.json"},
            "receiver_physical_completion_v3": {
                **receiver_binding,
                "path": "/remote/receiver.json",
            },
        }
    }
    mapping = {
        "/remote/endpoint.pt": checkpoint,
        "/remote/endpoint.json": endpoint_path,
        "/remote/receiver.json": receiver_path,
    }
    assert VERIFY.endpoint(protocol, mapping.__getitem__)["rehashed"] is True
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        VERIFY.endpoint(protocol, mapping.__getitem__)
