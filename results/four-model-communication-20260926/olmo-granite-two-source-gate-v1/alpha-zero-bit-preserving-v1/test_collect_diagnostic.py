from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import pytest


HERE = Path(__file__).resolve().parent


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load():
    spec = importlib.util.spec_from_file_location(
        "alpha_zero_diagnostic_collector", HERE / "collect_diagnostic.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot() -> dict[str, object]:
    return {
        "dtype": "torch.float32",
        "shape": [1],
        "raw_digest": "a" * 64,
        "legacy_digest": "b" * 64,
        "bytes": 4,
    }


def arm(name: str) -> dict[str, Any]:
    module = load()
    versions = {key: 0 for key in module.PARAMETERS}
    if name == "treatment":
        versions["alpha"] = 0
    cache_components = [
        {"layer": layer, "kind": kind, **snapshot()}
        for layer in range(40)
        for kind in ("key", "value")
    ]
    cache_snapshot = {
        "components": cache_components,
        "raw_digest": module.canonical(
            [item["raw_digest"] for item in cache_components]
        ),
        "legacy_digest": module.canonical(
            [item["legacy_digest"] for item in cache_components]
        ),
        "bytes": sum(item["bytes"] for item in cache_components),
    }
    row: dict[str, Any] = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-arm/v1",
        "arm": name,
        "case_id": "wikitext-train-c0ab49320a3fd6cb02adf251",
        "training_step": 1692,
        "source_dtype": "torch.float32",
        "source_stat": {"path": "/source.pt"},
        "initialized_checkpoint_stat": {"path": "/checkpoint.pt"},
        "parameter_versions_before": versions,
        "parameter_versions_after": dict(versions),
        "parameter_versions_unchanged": True,
        "source_only": True,
        "recipient_frozen": True,
        "source_frozen": True,
        "boundaries": {
            key: (cache_snapshot if key == "mapped_cache" else snapshot())
            for key in module.BOUNDARIES
        },
        "normal_gradients": {key: snapshot() for key in module.PARAMETERS},
        "alpha_gradient": {
            "present": name == "treatment",
            "finite": True,
            "norm": 0.0,
        },
        "rendered_tokens": {},
        "teacher_trace": [],
        "teacher_proof": {},
        "mapped_trace": [],
        "mapped_proof": {},
        "forward_backward_passes": 1,
        "optimizer_steps": 0,
        "updates": 0,
        "endpoints_written": 0,
        **module.FLAGS,
    }
    if name == "control":
        row["preserved_control_comparison"] = {
            "boundaries": {
                key: {"legacy_digest_equal": True} for key in module.BOUNDARIES
            },
            "normal_gradients": {
                key: {"legacy_digest_equal": True} for key in module.PARAMETERS
            },
        }
        row["cpu_reference_bytes"] = sum(
            value["bytes"] for value in row["boundaries"].values()
        ) + sum(value["bytes"] for value in row["normal_gradients"].values())
    else:
        comparisons = {
            **{
                key: {
                    "dtype_equal": True,
                    "shape_equal": True,
                    "raw_digest_equal": True,
                    "element_mismatch_count": 0,
                    "maximum_absolute_difference": 0.0,
                    "relative_error": 0.0,
                }
                for key in module.BOUNDARIES
            },
            **{
                f"gradient:{key}": {
                    "dtype_equal": True,
                    "shape_equal": True,
                    "raw_digest_equal": True,
                    "element_mismatch_count": 0,
                    "maximum_absolute_difference": 0.0,
                    "relative_error": 0.0,
                }
                for key in module.PARAMETERS
            },
        }
        comparisons["mapped_cache"] = {
            "components": [
                {
                    "dtype_equal": True,
                    "shape_equal": True,
                    "raw_digest_equal": True,
                    "element_mismatch_count": 0,
                    "maximum_absolute_difference": 0.0,
                    "relative_error": 0.0,
                }
                for _ in range(80)
            ],
            "all_exact": True,
        }
        row["fresh_control_comparison"] = comparisons
    return row


def add_execution_proofs(row: dict[str, Any], pid: int = 7) -> dict[str, Any]:
    module = load()
    prefix = list(range(708))
    continuation = list(range(1000, 1065))
    targets = continuation[1:]
    row["rendered_tokens"] = {
        "prefix_ids": prefix,
        "prefix_ids_sha256": module.canonical(prefix),
        "continuation_ids": continuation,
        "continuation_ids_sha256": module.canonical(continuation),
        "target_ids": targets,
        "target_ids_sha256": module.canonical(targets),
    }
    for name, cached, purpose in (
        ("teacher", False, "alpha_zero_diagnostic_teacher"),
        ("mapped", True, "alpha_zero_diagnostic_mapped"),
    ):
        consumed = continuation[:-1] if cached else prefix + continuation[:-1]
        proof = {
            "execution_kind": "cached_suffix" if cached else "native_full",
            "prefix_tokens": len(prefix),
            "cache_tokens_consumed": len(prefix) if cached else 0,
            "input_tokens": len(consumed),
            "consumed_input_ids": consumed,
            "input_ids_sha256": module.canonical([consumed]),
            "target_ids": targets,
            "target_ids_sha256": module.canonical([targets]),
            "scored_tokens": 64,
        }
        row[f"{name}_proof"] = proof
        row[f"{name}_trace"] = [
            {
                "model_id": "granite",
                "purpose": purpose,
                "process_id": pid,
                "input_tokens": len(consumed),
                "input_ids_sha256": module.canonical([consumed]),
                "cache_present": cached,
                "cache_seq_length": len(prefix) if cached else 0,
                "prefix_tokens_forwarded": 0 if cached else len(prefix),
                "generated_native_prefix": not cached,
                "used_native_prefix": not cached,
                "model_artifacts_sha256": "f" * 64,
            }
        ]
    return {
        "prefix_ids": {"count": len(prefix), "sha256": module.canonical(prefix)},
        "continuation_ids": {
            "count": len(continuation),
            "sha256": module.canonical(continuation),
        },
        "target_ids": {"count": len(targets), "sha256": module.canonical(targets)},
    }


def test_exact_two_arm_receipts_and_hostiles() -> None:
    module = load()
    control = arm("control")
    treatment = arm("treatment")
    module.validate_arm(control, "control")
    module.validate_arm(treatment, "treatment")
    bad = copy.deepcopy(treatment)
    alpha = bad["alpha_gradient"]
    assert isinstance(alpha, dict)
    alpha["present"] = False
    with pytest.raises(ValueError, match="diagnostic arm changed"):
        module.validate_arm(bad, "treatment")
    bad = copy.deepcopy(control)
    bad["cpu_reference_bytes"] = 6 << 30
    with pytest.raises(ValueError, match="preserved-control comparison changed"):
        module.validate_arm(bad, "control")


def test_diagnostic_differences_are_recorded_without_censoring() -> None:
    module = load()
    control = arm("control")
    control["preserved_control_comparison"]["boundaries"]["feature"][
        "legacy_digest_equal"
    ] = False
    module.validate_arm(control, "control")
    treatment = arm("treatment")
    mapped = treatment["fresh_control_comparison"]["mapped_cache"]
    mapped["components"][0]["raw_digest_equal"] = False
    mapped["components"][0]["element_mismatch_count"] = 1
    mapped["all_exact"] = False
    module.validate_arm(treatment, "treatment")
    mapped["all_exact"] = True
    with pytest.raises(ValueError, match="mapped-cache exactness changed"):
        module.validate_arm(treatment, "treatment")


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "aggregate"])
def test_cache_inventory_and_aggregate_are_exact(mutation: str) -> None:
    module = load()
    row = arm("control")
    cache = row["boundaries"]["mapped_cache"]
    if mutation == "missing":
        cache["components"].pop()
    elif mutation == "duplicate":
        cache["components"][-1] = copy.deepcopy(cache["components"][0])
    elif mutation == "reordered":
        cache["components"][0], cache["components"][1] = (
            cache["components"][1],
            cache["components"][0],
        )
    else:
        cache["bytes"] += 4
    with pytest.raises(ValueError, match="mapped-cache"):
        module.validate_arm(row, "control")


@pytest.mark.parametrize("mutation", ["empty", "extra", "bool", "cpu_bytes"])
def test_parameter_versions_and_reference_bytes_are_exact(mutation: str) -> None:
    module = load()
    row = arm("control")
    if mutation == "empty":
        row["parameter_versions_before"] = {}
        row["parameter_versions_after"] = {}
    elif mutation == "extra":
        row["parameter_versions_before"]["extra"] = 0
        row["parameter_versions_after"]["extra"] = 0
    elif mutation == "bool":
        row["parameter_versions_before"]["encoder"] = True
        row["parameter_versions_after"]["encoder"] = True
    else:
        row["cpu_reference_bytes"] -= 1
    message = (
        "preserved-control comparison changed"
        if mutation == "cpu_bytes"
        else "diagnostic arm changed"
    )
    with pytest.raises(ValueError, match=message):
        module.validate_arm(row, "control")


def test_result_is_diagnostic_only_and_zero_output() -> None:
    module = load()
    binding = {"path": "/x", "bytes": 1, "sha256": "a" * 64}
    bindings = {
        key: dict(binding, path=f"/{key}")
        for key in (
            "control",
            "treatment",
            "control_cleanup",
            "treatment_cleanup",
            "resources",
            "runtime_controls",
        )
    }
    result = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1",
        "config_sha256": "b" * 64,
        "arms": [bindings["control"], bindings["treatment"]],
        "cleanups": [bindings["control_cleanup"], bindings["treatment_cleanup"]],
        "resources": bindings["resources"],
        "runtime_controls": bindings["runtime_controls"],
        "forward_backward_passes": 2,
        "optimizer_constructed": False,
        "optimizer_steps": 0,
        "gradient_clipping_performed": False,
        "updates": 0,
        "endpoints_written": 0,
        "tensor_outputs_written": 0,
        "training_performed": False,
        "evaluation_performed": False,
        "strict_zero_each_arm": True,
        "diagnosis_only": True,
        **module.FLAGS,
    }
    module.validate_result(result, config_sha256="b" * 64, bindings=bindings)
    bad = dict(result, optimizer_steps=1)
    with pytest.raises(ValueError, match="diagnostic result changed"):
        module.validate_result(bad, config_sha256="b" * 64, bindings=bindings)


def test_remote_contract_is_metadata_only_and_byte_exact() -> None:
    module = load()
    compile(module.REMOTE_CHECK, "<diagnostic-collector>", "exec")
    assert "base64.b64encode(path.read_bytes())" in module.REMOTE_CHECK
    assert "historical_tensor_files_rehashed':0" in module.REMOTE_CHECK
    assert "new_tensor_files':0" in module.REMOTE_CHECK
    assert "PASS_ALPHA_ZERO_BIT_PRESERVING_PHYSICAL_CLOSURE" in module.REMOTE_CHECK
    assert set(module.RUN_FILES) == {
        "run-v1/RUN.json",
        "run-v1/admission.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/arms/control.json",
        "run-v1/arms/treatment.json",
        "run-v1/cleanups/control.json",
        "run-v1/cleanups/treatment.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
    }


def test_exact_execution_proofs_reject_coherent_fake_hash() -> None:
    module = load()
    row = arm("control")
    target = add_execution_proofs(row)
    module.validate_execution_proofs(row, target, 7, "granite", "f" * 64)
    bad = copy.deepcopy(row)
    proof = cast(dict[str, Any], bad["teacher_proof"])
    trace = cast(list[dict[str, Any]], bad["teacher_trace"])
    proof["consumed_input_ids"][0] += 1
    fake = module.canonical([proof["consumed_input_ids"]])
    proof["input_ids_sha256"] = fake
    trace[0]["input_ids_sha256"] = fake
    with pytest.raises(ValueError, match="teacher native-full proof changed"):
        module.validate_execution_proofs(bad, target, 7, "granite", "f" * 64)


def stage_remote(
    tmp_path: Path, *, tamper: bool = False
) -> tuple[Path, dict[str, str]]:
    module = load()
    root = tmp_path / "remote"
    code = root / "code-v1"
    attempt = root / "attempt-v1"
    run = attempt / "run-v1"
    (run / "arms").mkdir(parents=True)
    (run / "cleanups").mkdir()
    code.mkdir(parents=True)
    (code / "collect_diagnostic.py").write_bytes(
        (HERE / "collect_diagnostic.py").read_bytes()
    )
    (code / "launch_diagnostic.py").write_text("# staged launcher\n")
    source, checkpoint, lock = root / "source.pt", root / "checkpoint.pt", root / "lock"
    for path in (source, checkpoint, lock):
        path.write_bytes(b"x")
    source_stat = {"path": str(source), "identity": "source"}
    checkpoint_stat = {"path": str(checkpoint), "identity": "checkpoint"}
    target = add_execution_proofs(arm("control"))
    phase = f'''\
from pathlib import Path
from types import SimpleNamespace
CASE_ID={arm("control")["case_id"]!r}
def validate_config(config,path,claimed):
 base=SimpleNamespace(TARGET_IDENTITY="ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",TARGET_ARTIFACT="{"f" * 64}",stat_identity=lambda path: {{"path":str(path),"identity":"source" if str(path).endswith("source.pt") else "checkpoint"}})
 return {{"base":base,"predecessor":config["predecessor"],"inputs":{{"indexed":{{CASE_ID:{{"render_checks":{{"granite":config["target"]}}}}}},"source_records":{{CASE_ID:{{"file":{{"path":config["source"]}},"stat_identity":config["source_stat"]}}}},"checkpoint_identities":{{config["checkpoint"]:config["checkpoint_stat"]}}}}}}
def validate_resource_evidence(rows,config,pid): return None
'''
    (code / "diagnostic_phase.py").write_text(phase)
    cuda = {
        "gpu_uuid": "GPU-test",
        "protected_pid": 68068,
        "minimum_free_bytes": 10,
        "minimum_host_available_bytes": 10,
        "process_rss_ceiling_bytes": 1000,
        "process_ceiling_bytes": 1000,
        "disk_reserve_bytes": 10,
        "allocator_limit_bytes": 1000,
    }
    config = {
        "predecessor": {
            "cuda": cuda,
            "initialized_checkpoint": {"path": str(checkpoint)},
        },
        "cuda": cuda,
        "lock": {
            "path": str(lock),
            "device": lock.stat().st_dev,
            "inode": lock.stat().st_ino,
        },
        "source": str(source),
        "checkpoint": str(checkpoint),
        "source_stat": source_stat,
        "checkpoint_stat": checkpoint_stat,
        "target": target,
    }
    config_path = code / "protocol-h100-v1.json"
    write(config_path, config)
    config_sha = file_binding(config_path)["sha256"]
    child, monitor = 999991, 999992
    control, treatment = arm("control"), arm("treatment")
    add_execution_proofs(control, child)
    add_execution_proofs(treatment, child)
    control["source_stat"] = treatment["source_stat"] = source_stat
    control["initialized_checkpoint_stat"] = treatment[
        "initialized_checkpoint_stat"
    ] = checkpoint_stat
    if tamper:
        treatment["mapped_proof"]["cache_tokens_consumed"] = 0
    write(run / "arms/control.json", control)
    write(run / "arms/treatment.json", treatment)
    cleanup = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    write(run / "cleanups/control.json", cleanup)
    write(run / "cleanups/treatment.json", cleanup)
    controls = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-runtime-controls/v1",
        "seed": 2026100222,
        "cuda_visible_devices": "GPU-test",
        "cublas_workspace_config": ":4096:8",
        "deterministic_algorithms": True,
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "allocator_limit_bytes": 1000,
        "host_rss_limit_bytes": 64 << 30,
        **module.FLAGS,
    }
    write(run / "runtime-controls.json", controls)
    admission = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 100, "total_bytes": 200},
        "host_memory": {"available_bytes": 100, "process_rss_bytes": 1},
        "processes": [{"pid": 68068, "used_bytes": 1}],
        "own_bytes": 0,
        "free_disk_bytes": 100,
        "unix": 1.0,
        **module.FLAGS,
    }
    write(run / "admission.json", admission)
    resources = []
    for index, stage in enumerate(
        f"{name}-{suffix}"
        for name in module.ARMS
        for suffix in ("target-model-loaded", "initializer-loaded", "pass-complete")
    ):
        resources.append(
            {
                "stage": stage,
                "gpu": {"uuid": "GPU-test", "free_bytes": 100, "total_bytes": 200},
                "host_memory": {"available_bytes": 100, "process_rss_bytes": 1},
                "processes": [
                    {"pid": 68068, "used_bytes": 1},
                    {"pid": child, "used_bytes": 2},
                ],
                "own_bytes": 2,
                "free_disk_bytes": 100,
                "unix": 2.0 + index,
                "allocated_bytes": 1,
                "reserved_bytes": 1,
                "peak_allocated_bytes": 1,
                "peak_reserved_bytes": 1,
            }
        )
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in resources)
    )
    bindings = {
        "control": file_binding(run / "arms/control.json"),
        "treatment": file_binding(run / "arms/treatment.json"),
        "control_cleanup": file_binding(run / "cleanups/control.json"),
        "treatment_cleanup": file_binding(run / "cleanups/treatment.json"),
        "resources": file_binding(run / "resources.jsonl"),
        "runtime_controls": file_binding(run / "runtime-controls.json"),
    }
    result = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1",
        "config_sha256": config_sha,
        "arms": [bindings["control"], bindings["treatment"]],
        "cleanups": [bindings["control_cleanup"], bindings["treatment_cleanup"]],
        "resources": bindings["resources"],
        "runtime_controls": bindings["runtime_controls"],
        "forward_backward_passes": 2,
        "optimizer_constructed": False,
        "optimizer_steps": 0,
        "gradient_clipping_performed": False,
        "updates": 0,
        "endpoints_written": 0,
        "tensor_outputs_written": 0,
        "training_performed": False,
        "evaluation_performed": False,
        "strict_zero_each_arm": True,
        "diagnosis_only": True,
        **module.FLAGS,
    }
    write(run / "result.json", result)
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-run/v1",
            "pid": child,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            "worker_id": "h100",
            **module.FLAGS,
        },
    )
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-work-complete/v1",
            "pid": child,
            "completed_unix": 8.0,
            "config_sha256": config_sha,
            "result": file_binding(run / "result.json"),
            **module.FLAGS,
        },
    )
    output = str(run)
    write(
        attempt / "dispatch.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-dispatch/v1",
            "monitor_pid": monitor,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": output,
            **module.FLAGS,
        },
    )
    arguments = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        str(root / "code-v1/launch_diagnostic.py"),
        "--config",
        str(config_path),
        "--config-sha256",
        config_sha,
        "--monitor",
    ]
    write(
        attempt / "monitor-launch.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-monitor-launch/v1",
            "monitor_pid": monitor,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": output,
            "arguments": arguments,
            **module.FLAGS,
        },
    )
    launch = {
        "pid": child,
        "monitor_pid": monitor,
        "started_unix": 2.0,
        "timeout_seconds": 900,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **module.FLAGS,
    }
    write(attempt / "launch.json", launch)
    write(
        attempt / "exit.json",
        {
            **launch,
            "finished_unix": 9.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    (attempt / "monitor.log").write_bytes(b"")
    (attempt / "run.log").write_bytes(b"progress\rline\n")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    nvidia = fakebin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 68068, 1'\n")
    nvidia.chmod(0o755)
    return root, {**os.environ, "PATH": f"{fakebin}:{os.environ['PATH']}"}


@pytest.mark.parametrize("tamper", [False, True])
def test_deployed_remote_checker_executes_exact_inventory(
    tmp_path: Path, tamper: bool
) -> None:
    module = load()
    root, environment = stage_remote(tmp_path, tamper=tamper)
    result = subprocess.run(
        [sys.executable, "-c", module.REMOTE_CHECK, str(root)],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    if tamper:
        assert result.returncode != 0
        assert "mapped suffix proof changed" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout)
        assert set(payload["files"]) == module.TRANSPORT_FILES
        assert set(payload["closure"]["files"]) == module.RUN_FILES
