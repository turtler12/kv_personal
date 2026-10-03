from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "pre_keynorm_completion", ROOT / "verify_completion.py"
)
assert SPEC and SPEC.loader
verify = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify
SPEC.loader.exec_module(verify)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def bind(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def canonical(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fixture(tmp_path: Path) -> tuple[Path, str, dict[str, Path]]:
    root = tmp_path / "qwen-phi-pre-keynorm-cuda-reference-v1"
    code, parent, run = (
        root / "code-v1",
        root / "attempt-v1/gh200",
        root / "attempt-v1/gh200/run-v1",
    )
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    (run / "probe_features").mkdir()
    lock = tmp_path / "lock"
    lock.write_text("")
    lock_stat = lock.stat()
    cases = []
    identity_rows = []
    feature_rows = []
    parity_rows = []
    for index in range(128):
        case_id = f"case-{index}"
        source_render = {"prefix_ids": list(range(9))}
        target_render = {"prefix": index + 1}
        positions = list(range(8))
        cases.append(
            {
                "case_id": case_id,
                "article_sha256": f"{index:064x}",
                "audit_split": "fit"
                if index < 32
                else ("selection" if index < 64 else "validation"),
                "source_render": source_render,
                "target_render": target_render,
                "probe_positions": positions,
            }
        )
        identity: dict[str, Any] = {"case_id": case_id}
        for kind in ("source", "sample"):
            path = tmp_path / "historical" / f"{kind}-{index}.bin"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(bytes([index % 251]))
            value = path.stat()
            identity[kind] = {
                "path": str(path),
                "bytes": value.st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "device": value.st_dev,
                "inode": value.st_ino,
                "mtime_ns": value.st_mtime_ns,
            }
        identity_rows.append(identity)
        feature_path = run / "probe_features" / f"{case_id}.pt"
        feature_path.write_bytes(b"feature" + index.to_bytes(2, "little"))
        metric = {
            "layers": [
                {
                    "layer": layer,
                    "normalized_rms_error": 0.0,
                    "maximum_absolute_error_over_reference_rms": 0.0,
                    "passed": True,
                }
                for layer in range(36)
            ],
            "maximum_normalized_rms_error": 0.0,
            "maximum_absolute_error_over_reference_rms": 0.0,
            "normalized_rms_error_limit": 0.002,
            "maximum_absolute_error_over_reference_rms_limit": 0.01,
            "reference_rms_floor": 1e-8,
            "passed": True,
            "admission_gate": True,
        }
        parity: dict[str, Any] = {
            "fresh_historical_key": dict(metric),
            "fresh_historical_value": dict(metric),
            "native_keynorm_cuda_formula": {**metric, "reference_device": "cuda:0"},
            "native_keynorm_cpu_formula_descriptive": {
                **metric,
                "reference_device": "cpu",
                "descriptive_only": True,
                "admission_gate": False,
            },
        }
        parity["restoration_identity_checked"] = False
        row = {
            "schema": "qwen-phi-pre-keynorm-feature-binding/v1",
            "case_id": case_id,
            "article_sha256": cases[-1]["article_sha256"],
            "audit_split": cases[-1]["audit_split"],
            "source_input": identity["source"],
            "sample_input": identity["sample"],
            "source_input_ids_sha256": canonical([source_render["prefix_ids"]]),
            "source_capture_identity_sha256": canonical(identity["source"]),
            "source_render_sha256": canonical(source_render),
            "target_render_sha256": canonical(target_render),
            "alignment_sha256": "a" * 64,
            "probe_positions_sha256": canonical(positions),
            "feature_file": bind(feature_path),
            "epsilon": 1e-6,
            "arm_order": ["A", "C", "T", "R"],
            "block_order": ["primary", "anchor"],
            "d": {"shape": [36, 9, 8], "dtype": "torch.float32", "sha256": "b" * 64},
            "aligned_features": {
                "shape": [4, 2, 32, 8, 2048],
                "dtype": "torch.float32",
                "sha256": "c" * 64,
            },
            "parity": parity,
            "evidence": {
                "schema": "qwen-phi-pre-keynorm-cuda-reference-feature-evidence/v1",
                "arm_order": ["A", "C", "T", "R"],
                "block_order": ["primary", "anchor"],
                "values_bit_identical_across_arms": True,
                "rotated_d_multiset_preserved": True,
                "d_reference_floor_count": 0,
                "d_summaries": [{}] * (36 * 8),
                "historical_value_sha256": "1" * 64,
                "aligned_value_sha256": "2" * 64,
                "gamma_sha256": "3" * 64,
                "gamma_epsilon_sha256": "4" * 64,
                "epsilon": 1e-6,
            },
            "trace": [
                {
                    "model_id": "qwen3",
                    "purpose": "source-pre-keynorm-parity",
                    "input_tokens": 9,
                    "input_ids_sha256": canonical([source_render["prefix_ids"]]),
                    "used_native_prefix": True,
                    "generated_native_prefix": True,
                    "prefix_tokens_forwarded": 9,
                    "cache_present": False,
                    "cache_seq_length": 0,
                    "model_artifacts_sha256": "5" * 64,
                    "process_id": 9876541,
                }
            ],
        }
        feature_rows.append(row)
        parity_rows.append({"case_id": case_id, "parity": parity})
    cases_path = code / "cases-v1.json"
    write(cases_path, {"edges": {"qwen3_to_phi3": {"cases": cases}}})
    lock_info = {
        "path": str(lock),
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
    }
    protocol = {
        "output_root": str(parent),
        "inputs": {"cases": bind(cases_path)},
        "lock": lock_info,
        "cuda": {
            "gpu_uuid": "GPU-test",
            "protected_pid": 25085,
            "minimum_free_bytes": 12 * 2**30,
            "allocator_limit_bytes": 44 * 2**30,
            "process_ceiling_bytes": 48 * 2**30,
            "host_rss_ceiling_bytes": 32 * 2**30,
        },
    }
    protocol_path = code / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    pid, monitor_pid, cublas = 9876541, 9876542, ":4096:8"
    write(
        parent / "dispatch.json",
        {
            "unix": 1,
            "protocol_sha256": protocol_sha,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "monitor-launch.json",
        {
            "monitor_pid": monitor_pid,
            "unix": 2,
            "output": str(run),
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "launch.json",
        {
            "pid": pid,
            "monitor_pid": monitor_pid,
            "started_unix": 3,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "exit.json",
        {
            "unix": 4,
            "returncode": 0,
            "timed_out": False,
            "pid": pid,
            "signals_received": [],
            "error": None,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        run / "RUN.json",
        {
            "schema": "qwen-phi-pre-keynorm-cuda-reference-probe-result/v1",
            "protocol_sha256": protocol_sha,
            "pid": pid,
            **FLAGS,
        },
    )
    manifest_path = run / "feature-manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in feature_rows)
    )
    write(
        run / "source-parity.json",
        {
            "schema": "qwen-phi-pre-keynorm-source-parity/v1",
            "cases": parity_rows,
            "all_128_passed_before_target_load_or_scoring": True,
            **FLAGS,
        },
    )
    write(
        run / "SOURCE-FEATURES-FROZEN.json",
        {
            "schema": "qwen-phi-pre-keynorm-source-features-frozen/v1",
            "protocol_sha256": protocol_sha,
            "cases": 128,
            "ordered_case_ids": [row["case_id"] for row in identity_rows],
            "feature_manifest": bind(manifest_path),
            "source_parity": bind(run / "source-parity.json"),
            "all_source_guards_passed": True,
            "feature_files_frozen": True,
            "target_samples_loaded": False,
            "scoring_performed": False,
            **FLAGS,
        },
    )
    write(
        run / "input-identities.json",
        {
            "schema": "qwen-phi-pre-keynorm-input-identities/v1",
            "before": identity_rows,
            "after": identity_rows,
            "unchanged": True,
            **FLAGS,
        },
    )
    write(
        run / "admission.json",
        {
            "schema": "qwen-phi-pre-keynorm-admission/v1",
            "owners": [{"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1}],
            "free_bytes": 13 * 2**30,
            "host_available_bytes": 33 * 2**30,
            **FLAGS,
        },
    )
    model = {"manifest_sha256": "d" * 64}
    write(run / "model-before.json", model)
    write(run / "model-after.json", model)
    zero = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    write(run / "source-cleanup.json", zero)
    write(run / "cleanup.json", zero)
    owner_rows = [
        {"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1},
        {"gpu_uuid": "GPU-test", "pid": pid, "memory_mib": 2},
    ]
    stages = [
        "source-model-loaded",
        *[f"source-{i}" for i in range(1, 129)],
        "source-features-frozen",
        "source-cleanup",
        *[f"layer-{i}" for i in range(32)],
    ]
    resources = [
        {
            "stage": stage,
            "owners": owner_rows,
            "protected_pid_present": True,
            "foreign_owner_present": False,
            "process_bytes": 2,
            "host_rss_bytes": 2,
            "allocated_bytes": 1,
            "reserved_bytes": 1,
            "peak_reserved_bytes": 1,
        }
        for stage in stages
    ]
    result = {
        "schema": "qwen-phi-pre-keynorm-cuda-reference-probe-result/v1",
        "protocol_sha256": protocol_sha,
        "cases": 128,
        "selection_layers": [],
        "outer_layers": [],
        "selection": {},
        "outer": {},
        "classification": "NOT_SUPPORTED",
        "fit_normalization": {"selection": [], "outer": []},
        "admission": bind(run / "admission.json"),
        "model_before": bind(run / "model-before.json"),
        "model_after": bind(run / "model-after.json"),
        "source_cleanup": bind(run / "source-cleanup.json"),
        "source_parity": bind(run / "source-parity.json"),
        "feature_manifest": bind(manifest_path),
        "source_features_frozen": bind(run / "SOURCE-FEATURES-FROZEN.json"),
        "input_identities": bind(run / "input-identities.json"),
        "resource_observations": resources,
        "source_model_loaded": True,
        "target_model_loaded": False,
        "training_performed": False,
        **FLAGS,
    }
    write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": result["schema"],
            "protocol_sha256": protocol_sha,
            "result": bind(run / "result.json"),
            "cleanup": bind(run / "cleanup.json"),
            "exit_status": 0,
            **FLAGS,
        },
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 25085, 1'\n")
    nvidia.chmod(0o755)
    return root, protocol_sha, {"run": run, "parent": parent, "bin": fake_bin}


def execute(root: Path, sha: str, fake_bin: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
    return subprocess.run(
        [sys.executable, "-c", verify.REMOTE_CHECK, str(root), sha],
        capture_output=True,
        text=True,
        env=environment,
    )


def rebind(paths: dict[str, Path]) -> None:
    run = paths["run"]
    result = json.loads((run / "result.json").read_text())
    for key, filename in (
        ("model_after", "model-after.json"),
        ("source_parity", "source-parity.json"),
        ("feature_manifest", "feature-manifest.jsonl"),
        ("source_features_frozen", "SOURCE-FEATURES-FROZEN.json"),
    ):
        result[key] = bind(run / filename)
    write(run / "result.json", result)
    work = json.loads((run / "WORK-COMPLETE.json").read_text())
    work["result"] = bind(run / "result.json")
    write(run / "WORK-COMPLETE.json", work)


def test_actual_remote_check_fake_filesystem_passes(tmp_path: Path) -> None:
    root, sha, paths = fixture(tmp_path)
    completed = execute(root, sha, paths["bin"])
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["new_feature_files_rehashed"] == 128
    assert receipt["input_files_statted"] == 256
    assert receipt["historical_tensor_files_rehashed"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "exit",
        "model",
        "feature",
        "symlink",
        "freeze",
        "parity",
        "resource",
        "result_missing",
        "result_extra",
    ],
)
def test_remote_check_rejects_dangerous_rebound_mutations(
    tmp_path: Path, mutation: str
) -> None:
    root, sha, paths = fixture(tmp_path)
    run = paths["run"]
    if mutation == "exit":
        value = json.loads((paths["parent"] / "exit.json").read_text())
        value["returncode"] = 1
        write(paths["parent"] / "exit.json", value)
    elif mutation == "model":
        write(run / "model-after.json", {"manifest_sha256": "e" * 64})
        rebind(paths)
    elif mutation == "feature":
        (run / "probe_features/case-0.pt").write_bytes(b"changed")
    elif mutation == "symlink":
        path = run / "probe_features/case-0.pt"
        path.unlink()
        path.symlink_to(run / "probe_features/case-1.pt")
    elif mutation == "freeze":
        value = json.loads((run / "SOURCE-FEATURES-FROZEN.json").read_text())
        value["target_samples_loaded"] = True
        write(run / "SOURCE-FEATURES-FROZEN.json", value)
        rebind(paths)
    elif mutation == "parity":
        value = json.loads((run / "source-parity.json").read_text())
        value["cases"][0]["parity"]["fresh_historical_key"]["passed"] = False
        write(run / "source-parity.json", value)
        rebind(paths)
    elif mutation == "resource":
        value = json.loads((run / "result.json").read_text())
        value["resource_observations"][0]["foreign_owner_present"] = True
        write(run / "result.json", value)
        work = json.loads((run / "WORK-COMPLETE.json").read_text())
        work["result"] = bind(run / "result.json")
        write(run / "WORK-COMPLETE.json", work)
    else:
        value = json.loads((run / "result.json").read_text())
        if mutation == "result_missing":
            value.pop("fit_normalization")
        else:
            value["unexpected"] = False
        write(run / "result.json", value)
        work = json.loads((run / "WORK-COMPLETE.json").read_text())
        work["result"] = bind(run / "result.json")
        write(run / "WORK-COMPLETE.json", work)
    completed = execute(root, sha, paths["bin"])
    assert completed.returncode != 0


def test_atomic_publish_is_exclusive(tmp_path: Path) -> None:
    output = tmp_path / "receipt.json"
    verify._publish(output, {"ok": True})
    with pytest.raises(FileExistsError):
        verify._publish(output, {"ok": False})
    assert json.loads(output.read_text()) == {"ok": True}
