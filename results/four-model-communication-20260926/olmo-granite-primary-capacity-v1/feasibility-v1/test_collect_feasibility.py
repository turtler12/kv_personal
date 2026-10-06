from __future__ import annotations
import copy
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any
import pytest

ROOT = Path(__file__).resolve().parent
CAPACITY_PATH = ROOT.parent / "adapter-v1" / "primary_capacity_adapter.py"
spec = importlib.util.spec_from_file_location(
    "capacity_collector", ROOT / "collect_feasibility.py"
)
assert spec and spec.loader
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
FLAGS = c.FLAGS
INSTALLED = {
    name: hashlib.sha256(name.encode()).hexdigest() for name in c.EXPECTED_INSTALLED
}
BASE = [
    ("encoder", [40, 16384, 256]),
    ("decoder", [40, 256, 2048]),
    ("bias", [40, 1, 2048]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
]
CAPACITY = [
    ("capacity_encoder", [40, 16384, 64]),
    ("capacity_decoder", [40, 64, 2048]),
]


def actual_capacity_inventory() -> list[tuple[str, list[int]]]:
    """Crosslink accepted production metadata with the real reduced-width adapter."""
    name = "primary_capacity_collector_reduced_geometry"
    capacity_spec = importlib.util.spec_from_file_location(name, CAPACITY_PATH)
    assert capacity_spec and capacity_spec.loader
    capacity = importlib.util.module_from_spec(capacity_spec)
    sys.modules[name] = capacity
    capacity_spec.loader.exec_module(capacity)
    adapter = capacity.PrimaryCapacityPositionAwareAdapter(
        32, 2, 40, 2, rank=3, residual_rank=2
    )
    assert list(adapter.capacity_encoder.shape) == [40, 4, 64]
    assert list(adapter.capacity_decoder.shape) == [40, 64, 2]
    metadata = ROOT.parent.parent / (
        "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/"
        "retrieved-initialization-v1/run-v1/initialization/"
        "adapter-initialized-primary-monotone.json"
    )
    raw = metadata.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "30ef2c29b00ebebb0f57f5d26f8b011ea7c87643fb6d1eb73e6fe8de8e39bec6"
    )
    shapes = {
        row["name"]: row["shape"]
        for row in json.loads(raw)["adapter_manifest"]["tensors"]
    }
    shapes["capacity_encoder"] = [40, 2 * 8192, 64]
    shapes["capacity_decoder"] = [40, 64, 2048]
    rows = [(name, shapes[name]) for name, _ in adapter.named_parameters()]
    assert sum(__import__("math").prod(shape) for _, shape in rows) == 242_094_080
    del adapter
    gc.collect()
    return rows


def manifest(treatment=False, after=False):
    rows = [
        {
            "name": n,
            "shape": s,
            "dtype": "torch.float32",
            "requires_grad": True,
            "version": int(after),
        }
        for n, s in BASE
    ]
    if treatment:
        rows += [
            {
                "name": n,
                "shape": s,
                "dtype": "torch.float32",
                "requires_grad": True,
                "version": int(after),
            }
            for n, s in CAPACITY
        ]
    return rows


def gradients(treatment, second=False):
    rows = []
    for n, s in BASE + (CAPACITY if treatment else []):
        norm = 1.0
        if treatment and n == "capacity_encoder" and not second:
            norm = 0.0
        rows.append(
            {
                "name": n,
                "shape": s,
                "norm": norm,
                "sha256": hashlib.sha256((n + str(second)).encode()).hexdigest(),
                "finite": True,
            }
        )
    return {"parameters": len(rows), "rows": rows, "all_finite": True}


def target(tokens):
    prefix = list(range(tokens))
    continuation = list(range(1000, 1065))
    targets = continuation[1:]
    value = {
        "prefix_ids": {"count": tokens, "sha256": c.canonical(prefix)},
        "continuation_ids": {"count": 65, "sha256": c.canonical(continuation)},
        "target_ids": {"count": 64, "sha256": c.canonical(targets)},
        "_prefix": prefix,
        "_continuation": continuation,
        "_targets": targets,
    }
    return value


def execution(arm, treatment, target_row, second=False):
    def pair(kind, cached):
        consumed = (
            target_row["_continuation"][:-1]
            if cached
            else target_row["_prefix"] + target_row["_continuation"][:-1]
        )
        proof = {
            "execution_kind": "cached_suffix" if cached else "native_full",
            "prefix_tokens": target_row["prefix_ids"]["count"],
            "cache_tokens_consumed": target_row["prefix_ids"]["count"] if cached else 0,
            "input_tokens": len(consumed),
            "consumed_input_ids": consumed,
            "input_ids_sha256": c.canonical([consumed]),
            "target_ids": target_row["_targets"],
            "target_ids_sha256": c.canonical([target_row["_targets"]]),
            "scored_tokens": 64,
        }
        event = {
            "model_id": "granite",
            "purpose": f"primary_capacity_{arm}_{kind}",
            "process_id": 12,
            "input_tokens": len(consumed),
            "input_ids_sha256": proof["input_ids_sha256"],
            "cache_present": cached,
            "cache_seq_length": target_row["prefix_ids"]["count"] if cached else 0,
            "prefix_tokens_forwarded": 0
            if cached
            else target_row["prefix_ids"]["count"],
            "generated_native_prefix": not cached,
            "used_native_prefix": not cached,
            "model_artifacts_sha256": "f" * 64,
        }
        return [event], proof

    teacher_trace, teacher_proof = pair("teacher", False)
    mapped_trace, mapped_proof = pair("mapped", True)
    value = {
        "objective": {
            "label": "pure_kl",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.0,
            "weight_sweep": False,
        },
        "ce": 0.3,
        "kl_native_to_mapped": 0.2,
        "normalized_prefix_cache_mse": 0.1,
        "loss": 0.2,
        "gradients": gradients(treatment, second),
        "input_cache_gradient_norm": 1.0,
        "input_cache_gradient_tensors": 80,
        "teacher_trace": teacher_trace,
        "teacher_proof": teacher_proof,
        "mapped_trace": mapped_trace,
        "mapped_proof": mapped_proof,
        "scored_tokens": 64,
        "target_ids_sha256": target_row["target_ids"]["sha256"],
        "source_frozen": True,
        "recipient_frozen": True,
    }
    if not second:
        value["pre_clip_grad_norm"] = 1.0
    return value


def optimizer(treatment):
    names = BASE + (CAPACITY if treatment else [])
    rows = []
    for i, (n, s) in enumerate(names):
        rows.append(
            {
                "name": n,
                "shape": s,
                "step": 1,
                "exp_avg_shape": s,
                "exp_avg_sq_shape": s,
                "exp_avg_data_ptr": 1000 + i * 2,
                "exp_avg_sq_data_ptr": 1001 + i * 2,
                "exp_avg_version": 1,
                "exp_avg_sq_version": 1,
                "dtype": "torch.float32",
                "device": "cuda:0",
                "finite": True,
            }
        )
    return {
        "expected_step": 1,
        "parameters": len(rows),
        "rows": rows,
        "group": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "betas": [0.9, 0.999],
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
    }


def probe(index, spec, target_row, control=None):
    treatment = spec["arm"] == "independent_rank64_treatment"
    first = execution(spec["arm"], treatment, target_row)
    second = execution(spec["arm"], treatment, target_row, True)
    if treatment and control is not None:
        first["gradients"]["rows"][:-2] = copy.deepcopy(
            control["first_pass"]["gradients"]["rows"]
        )
    state = optimizer(treatment)
    return {
        "schema": "olmo-granite-primary-capacity-feasibility-probe/v1",
        "probe_index": index,
        **spec,
        "parameter_manifest_before": manifest(treatment),
        "parameter_manifest_after": manifest(treatment, True),
        "trainable_parameters": 242094080 if treatment else 194908160,
        "initial_output_raw_equal": treatment,
        "initial_base_gradients_equal_control": treatment,
        "first_pass": first,
        "second_pass": second,
        "optimizer_state_after_step": state,
        "optimizer_state_after_second_pass": copy.deepcopy(state),
        "optimizer_steps": 1,
        "forward_backward_passes": 2,
        "endpoint_written": False,
        "source_frozen": True,
        "recipient_frozen": True,
        **FLAGS,
    }


def encoded(v):
    return (json.dumps(v, sort_keys=True, separators=(",", ":")) + "\n").encode()


def fixture():
    config: dict[str, Any] = {
        "probes": [
            {
                "case_id": "source",
                "training_step": 1692,
                "source_tokens": 639,
                "target_tokens": 708,
                "extreme": "maximum_source",
                "arm": arm,
            }
            for arm in c.ARMS[:2]
        ]
        + [
            {
                "case_id": "target",
                "training_step": 652,
                "source_tokens": 607,
                "target_tokens": 720,
                "extreme": "maximum_target",
                "arm": arm,
            }
            for arm in c.ARMS[2:]
        ]
    }
    sha = "a" * 64
    targets = {"source": target(708), "target": target(720)}
    values = {"run.log": b"", "monitor.log": b""}
    lifecycle = {
        "dispatch.json": {
            "schema": "olmo-granite-primary-capacity-feasibility-dispatch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": sha,
            "output": str(c.ATTEMPT / "run-v1"),
            **FLAGS,
        },
        "monitor-launch.json": {
            "schema": "olmo-granite-primary-capacity-feasibility-monitor-launch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": sha,
            "output": str(c.ATTEMPT / "run-v1"),
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(c.REMOTE_CODE / "launch_feasibility.py"),
                "--config",
                str(c.REMOTE_CODE / "protocol-h100-v1.json"),
                "--config-sha256",
                sha,
                "--monitor",
            ],
            **FLAGS,
        },
        "launch.json": {
            "pid": 12,
            "monitor_pid": 11,
            "started_unix": 2.0,
            "timeout_seconds": 900,
            "config_sha256": sha,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
        "exit.json": {
            "pid": 12,
            "monitor_pid": 11,
            "started_unix": 2.0,
            "finished_unix": 5.0,
            "timeout_seconds": 900,
            "returncode": 0,
            "child_reaped": True,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "config_sha256": sha,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
        "run-v1/RUN.json": {
            "schema": "olmo-granite-primary-capacity-feasibility-run/v1",
            "pid": 12,
            "started_unix": 3.0,
            "config_sha256": sha,
        },
    }
    values.update({n: encoded(v) for n, v in lifecycle.items()})
    probes = []
    for i, specification in enumerate(config["probes"], 1):
        p = probe(
            i,
            specification,
            targets[specification["case_id"]],
            probes[-1] if specification["arm"] == c.ARMS[1] else None,
        )
        probes.append(p)
        values[f"run-v1/probes/probe-{i:02d}.json"] = encoded(p)
        values[f"run-v1/probes/probe-{i:02d}-cleanup.json"] = encoded(
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        )
    admission = {
        "schema": "olmo-granite-primary-capacity-feasibility-admission/v1",
        "unix": 3.01,
        "gpu": {
            "uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1 << 30},
        "free_disk_bytes": 100 << 30,
        "processes": [{"pid": c.PROTECTED_PID, "used_bytes": 18 << 30}],
        "own_bytes": 0,
    }
    controls = {
        "schema": "olmo-granite-primary-capacity-feasibility-runtime-controls/v1",
        "seed": 2026100222,
        "probe_order": config["probes"],
        "allocator_limit_bytes": 42 << 30,
        **FLAGS,
    }
    values["run-v1/admission.json"] = encoded(admission)
    values["run-v1/runtime-controls.json"] = encoded(controls)
    rows = []
    for i, stage in c.STAGES:
        rows.append(
            {
                "probe": i,
                "stage": stage,
                "unix": 3.0 + len(rows) / 100,
                "gpu": admission["gpu"],
                "host_memory": admission["host_memory"],
                "free_disk_bytes": 100 << 30,
                "processes": [
                    {"pid": 12, "used_bytes": 40 << 30},
                    {"pid": c.PROTECTED_PID, "used_bytes": 18 << 30},
                ],
                "own_bytes": 40 << 30,
                "allocated_bytes": 39 << 30,
                "reserved_bytes": 40 << 30,
                "peak_allocated_bytes": 40 << 30,
                "peak_reserved_bytes": 40 << 30,
            }
        )
    values["run-v1/resources.jsonl"] = b"".join(encoded(x) for x in rows)
    result = {
        "schema": c.RESULT_SCHEMA,
        "config_sha256": sha,
        "probe_order": config["probes"],
        "probe_receipts": [
            c.binding(
                values[f"run-v1/probes/probe-{i:02d}.json"],
                c.RUN / f"probes/probe-{i:02d}.json",
            )
            for i in range(1, 5)
        ],
        "cleanup_receipts": [
            c.binding(
                values[f"run-v1/probes/probe-{i:02d}-cleanup.json"],
                c.RUN / f"probes/probe-{i:02d}-cleanup.json",
            )
            for i in range(1, 5)
        ],
        "resources": c.binding(
            values["run-v1/resources.jsonl"], c.RUN / "resources.jsonl"
        ),
        "admission": c.binding(
            values["run-v1/admission.json"], c.RUN / "admission.json"
        ),
        "runtime_controls": c.binding(
            values["run-v1/runtime-controls.json"], c.RUN / "runtime-controls.json"
        ),
        "probes": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 4,
        **FLAGS,
    }
    values["run-v1/result.json"] = encoded(result)
    values["run-v1/WORK-COMPLETE.json"] = encoded(
        {
            "schema": "olmo-granite-primary-capacity-feasibility-work-complete/v1",
            "pid": 12,
            "completed_unix": 4.0,
            "config_sha256": sha,
            "result": c.binding(values["run-v1/result.json"], c.RUN / "result.json"),
            "flags": FLAGS,
        }
    )
    return (
        values,
        config,
        sha,
        {
            key: {k: v for k, v in row.items() if not k.startswith("_")}
            for key, row in targets.items()
        },
    )


def test_exact_tree_accepts_producer_shaped_metadata():
    values, config, sha, targets = fixture()
    proof = c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    assert proof["task_pids"] == [11, 12]


def mutate_json(values, name, fn):
    row = json.loads(values[name])
    fn(row)
    values[name] = encoded(row)


def test_rejects_gradient_and_optimizer_and_lifecycle_tamper():
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/probes/probe-02.json",
        lambda r: r["first_pass"]["gradients"]["rows"][-1].__setitem__("norm", 0.0),
    )
    with pytest.raises(ValueError, match="capacity gradient"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/probes/probe-01.json",
        lambda r: r["optimizer_state_after_step"]["rows"][1].__setitem__(
            "exp_avg_data_ptr", 1000
        ),
    )
    with pytest.raises(ValueError, match="alias"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(values, "exit.json", lambda r: r.__setitem__("pid", -7))
    with pytest.raises(ValueError, match="lifecycle"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(values, "exit.json", lambda r: r.__setitem__("started_unix", 2.5))
    with pytest.raises(ValueError, match="lifecycle"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))


def test_rejects_resource_and_result_binding_tamper():
    values, config, sha, targets = fixture()
    rows = [json.loads(x) for x in values["run-v1/resources.jsonl"].splitlines()]
    rows[0]["allocated_bytes"] = rows[0]["reserved_bytes"] + 1
    values["run-v1/resources.jsonl"] = b"".join(encoded(x) for x in rows)
    mutate_json(
        values,
        "run-v1/result.json",
        lambda r: r.__setitem__(
            "resources",
            c.binding(values["run-v1/resources.jsonl"], c.RUN / "resources.jsonl"),
        ),
    )
    mutate_json(
        values,
        "run-v1/WORK-COMPLETE.json",
        lambda r: r.__setitem__(
            "result", c.binding(values["run-v1/result.json"], c.RUN / "result.json")
        ),
    )
    with pytest.raises(ValueError, match="relationship"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda r: r[0]["gpu"].__setitem__("total_bytes", 95 << 30), "GPU total"),
        (lambda r: r[0].__setitem__("free_disk_bytes", 1), "resource cap"),
        (lambda r: r[0].__setitem__("peak_reserved_bytes", 45 << 30), "resource cap"),
        (lambda r: r[0]["processes"].append({"pid": 13, "used_bytes": 1}), "processes"),
        (
            lambda r: r[0]["host_memory"].__setitem__("available_bytes", 63 << 30),
            "host memory",
        ),
        (lambda r: r[0].__setitem__("unix", 9.0), "resource order"),
    ],
)
def test_rejects_resource_contract_tamper(mutation, message):
    values, config, sha, targets = fixture()
    rows = [json.loads(x) for x in values["run-v1/resources.jsonl"].splitlines()]
    mutation(rows)
    values["run-v1/resources.jsonl"] = b"".join(encoded(x) for x in rows)
    mutate_json(
        values,
        "run-v1/result.json",
        lambda r: r.__setitem__(
            "resources",
            c.binding(values["run-v1/resources.jsonl"], c.RUN / "resources.jsonl"),
        ),
    )
    mutate_json(
        values,
        "run-v1/WORK-COMPLETE.json",
        lambda r: r.__setitem__(
            "result", c.binding(values["run-v1/result.json"], c.RUN / "result.json")
        ),
    )
    with pytest.raises(ValueError, match=message):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))


def test_rejects_execution_optimizer_manifest_and_monitor_tamper():
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/probes/probe-01.json",
        lambda r: r["first_pass"].__setitem__("objective", {"label": "ce"}),
    )
    with pytest.raises(ValueError, match="forward/backward"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/probes/probe-01.json",
        lambda r: r["optimizer_state_after_step"]["group"].__setitem__("lr", 2e-5),
    )
    with pytest.raises(ValueError, match="optimizer"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    bad = dict(BASE)
    bad["encoder"] = [1]
    with pytest.raises(ValueError, match="accepted endpoint"):
        c.validate_tree(values, config, sha, targets, "f" * 64, bad)
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/probes/probe-01.json",
        lambda r: r["parameter_manifest_after"][0].__setitem__("version", 0),
    )
    with pytest.raises(ValueError, match="parameter manifest"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(values, "monitor-launch.json", lambda r: r.__setitem__("unix", 1.5))
    with pytest.raises(ValueError, match="lifecycle"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/result.json",
        lambda r: r["probe_receipts"][0].__setitem__("sha256", "0" * 64),
    )
    with pytest.raises(ValueError, match="bindings"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))


def test_rejects_admission_runtime_gpu_total_mismatch():
    values, config, sha, targets = fixture()
    mutate_json(
        values,
        "run-v1/admission.json",
        lambda r: r["gpu"].__setitem__("total_bytes", 95 << 30),
    )
    mutate_json(
        values,
        "run-v1/result.json",
        lambda r: r.__setitem__(
            "admission",
            c.binding(values["run-v1/admission.json"], c.RUN / "admission.json"),
        ),
    )
    mutate_json(
        values,
        "run-v1/WORK-COMPLETE.json",
        lambda r: r.__setitem__(
            "result", c.binding(values["run-v1/result.json"], c.RUN / "result.json")
        ),
    )
    with pytest.raises(ValueError, match="admission GPU"):
        c.validate_tree(values, config, sha, targets, "f" * 64, dict(BASE))


def test_wire_decode_rejects_corruption():
    values, _, sha, _ = fixture()
    response = {
        "schema": "olmo-granite-primary-capacity-feasibility-remote-collection/v1",
        "config_sha256": sha,
        "installed": INSTALLED,
        "files": {
            n: {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "base64": __import__("base64").b64encode(raw).decode(),
            }
            for n, raw in values.items()
        },
        "probe_source_stat_identities": [
            {
                "path": "/source-a.pt",
                "bytes": 1,
                "device": 1,
                "inode": 1,
                "mtime_ns": 1,
            },
            {
                "path": "/source-b.pt",
                "bytes": 1,
                "device": 1,
                "inode": 2,
                "mtime_ns": 1,
            },
        ],
        "checkpoint_stat_identities": [
            {"path": "/fresh.pt", "bytes": 1, "device": 1, "inode": 3, "mtime_ns": 1},
            {"path": "/seeded.pt", "bytes": 1, "device": 1, "inode": 4, "mtime_ns": 1},
        ],
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    raw = encoded(response)
    decoded, _ = c.decode_response(raw, sha)
    assert set(decoded) == set(c.ALL_FILES)
    response["files"][
        "RUN.json" if "RUN.json" in response["files"] else "run-v1/RUN.json"
    ]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="wire file"):
        c.decode_response(encoded(response), sha)


def test_local_recovery_replays_trusted_installed_and_semantic_context(
    tmp_path, monkeypatch
):
    values, config, _, targets = fixture()
    source_stats = [
        {"path": f"/source-{i}.pt", "bytes": 1, "device": 1, "inode": i, "mtime_ns": 1}
        for i in (1, 2)
    ]
    checkpoint_stats = [
        {
            "path": f"/checkpoint-{i}.pt",
            "bytes": 1,
            "device": 1,
            "inode": i + 2,
            "mtime_ns": 1,
        }
        for i in (1, 2)
    ]
    data_raw = encoded(
        {
            "training_cases": [
                {"id": case_id, "render_checks": {"granite": row}}
                for case_id, row in targets.items()
            ]
        }
    )
    source_raw = encoded(
        {
            "records": [
                {"case_id": case_id, "stat_identity": identity}
                for case_id, identity in zip(targets, source_stats, strict=True)
            ]
        }
    )
    initialized_raw = encoded(
        {
            "adapter_manifest": {
                "tensors": [{"name": name, "shape": shape} for name, shape in BASE]
            }
        }
    )
    physical_raw = encoded({"new_checkpoint_identities": checkpoint_stats})
    metadata_paths = {}
    for name, raw in (
        ("data", data_raw),
        ("source", source_raw),
        ("initialized", initialized_raw),
        ("physical", physical_raw),
    ):
        path = tmp_path / f"{name}.json"
        path.write_bytes(raw)
        metadata_paths[name] = path
    predecessor = {
        "data": c.binding(data_raw, Path("/remote/data.json")),
        "source_manifest": c.binding(source_raw, Path("/remote/source.json")),
        "initialized_checkpoint_metadata": c.binding(
            initialized_raw, Path("/remote/initialized.json")
        ),
        "initialization_physical_closure": c.binding(
            physical_raw, Path("/remote/physical.json")
        ),
        "initialized_checkpoint": {"path": checkpoint_stats[0]["path"]},
        "seeded_control_checkpoint": {"path": checkpoint_stats[1]["path"]},
    }
    predecessor_raw = encoded(predecessor)
    config = {
        **config,
        "predecessor_config": c.binding(
            predecessor_raw, c.REMOTE_CODE / "predecessor-config.json"
        ),
        "models": {"target": {"artifact_manifest_sha256": "f" * 64}},
    }
    config_raw = encoded(config)
    config_sha = hashlib.sha256(config_raw).hexdigest()
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    installed_raw = {
        name: ("# " + name + "\n").encode() for name in c.EXPECTED_INSTALLED
    }
    installed_raw["protocol-h100-v1.json"] = config_raw
    installed_raw["predecessor-config.json"] = predecessor_raw
    for name, raw in installed_raw.items():
        (stage / name).write_bytes(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(c.REMOTE_CODE),
        "contains_tensors": False,
        "files": {
            name: c.binding(raw, c.REMOTE_CODE / name)
            for name, raw in installed_raw.items()
        },
        **FLAGS,
    }
    manifest_raw = encoded(manifest)
    (tmp_path / "upload-manifest-v1.json").write_bytes(manifest_raw)
    archive_raw = b"archive"
    (tmp_path / "code-config-data-v1.tar.gz").write_bytes(archive_raw)
    files = manifest["files"]
    readiness = {
        "schema": "olmo-granite-primary-capacity-feasibility-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_FEASIBILITY_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_raw).hexdigest(),
        "driver_sha256": files["probe_phase.py"]["sha256"],
        "launcher_sha256": files["launch_feasibility.py"]["sha256"],
        "collector_sha256": files["collect_feasibility.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": files["proposal-review.json"]["sha256"],
        "serialization_bound_review_sha256": files["serialization-bound-review.json"][
            "sha256"
        ],
        "adapter_review_sha256": files["adapter-review.json"]["sha256"],
        **FLAGS,
    }
    (tmp_path / "independent-readiness-v1.json").write_bytes(encoded(readiness))
    response = {
        "installed": {name: row["sha256"] for name, row in files.items()},
        "probe_source_stat_identities": source_stats,
        "checkpoint_stat_identities": checkpoint_stats,
        "task_pids_absent": [11, 12],
    }
    called = 0

    def replay(*args):
        nonlocal called
        called += 1
        assert args[0] == values and args[1] == config
        return {"task_pids": [11, 12]}

    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "TRAIN_DATA", metadata_paths["data"])
    monkeypatch.setattr(c, "SOURCE_MANIFEST", metadata_paths["source"])
    monkeypatch.setattr(c, "INITIALIZED_METADATA", metadata_paths["initialized"])
    monkeypatch.setattr(c, "INITIALIZATION_PHYSICAL", metadata_paths["physical"])
    monkeypatch.setattr(c, "validate_tree", replay)
    c.validate_local_context(values, response, config_sha)
    assert called == 1
    original_operate = installed_raw["operate.py"]
    (stage / "operate.py").write_bytes(b"x" * len(original_operate))
    with pytest.raises(ValueError, match="installed byte binding"):
        c.validate_local_context(values, response, config_sha)
    (stage / "operate.py").write_bytes(original_operate)
    forged = copy.deepcopy(response)
    forged["probe_source_stat_identities"][0]["inode"] += 1
    with pytest.raises(ValueError, match="stat crosslink"):
        c.validate_local_context(values, forged, config_sha)


def test_source_contains_no_tensor_hash_or_load_and_remote_checker_calls_validators():
    source = (ROOT / "collect_feasibility.py").read_text()
    assert (
        "torch.load" not in source
        and "historical_tensor_files_rehashed" in source
        and "phase.validate_config" in source
        and "collector.validate_tree" in source
        and "stat_identity" in source
        and "O_NOFOLLOW" in source
    )


def test_success_raw_is_durable_before_decode_and_claim_is_one_shot(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "validate_local_context", lambda *_args: None)
    monkeypatch.setattr(
        c.subprocess,
        "run",
        lambda *_a, **_k: type(
            "R", (), {"returncode": 0, "stdout": "not-json", "stderr": ""}
        )(),
    )
    real_write = c.os.write

    def partial_write(descriptor, raw):
        return real_write(descriptor, bytes(raw[: max(1, len(raw) // 2)]))

    monkeypatch.setattr(c.os, "write", partial_write)
    with pytest.raises(json.JSONDecodeError):
        c.collect("a" * 64)
    assert (tmp_path / "collector-response-v1.json").read_bytes() == b"not-json"
    assert (tmp_path / "collector-once.claim").is_file()
    with pytest.raises(FileExistsError):
        c.collect("a" * 64)


def test_remote_failure_is_preserved_without_decode_or_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    calls = 0

    def failed(*_a, **_k):
        nonlocal calls
        calls += 1
        return type("R", (), {"returncode": 7, "stdout": "partial", "stderr": "boom"})()

    monkeypatch.setattr(c.subprocess, "run", failed)
    with pytest.raises(__import__("subprocess").CalledProcessError):
        c.collect("b" * 64)
    evidence = json.loads((tmp_path / "collector-error-v1.json").read_bytes())
    assert (
        evidence["returncode"] == 7 and evidence["stdout"] == "partial" and calls == 1
    )
    assert not (tmp_path / "collector-response-v1.json").exists()


def test_publication_is_atomic_no_overwrite(tmp_path):
    destination = tmp_path / "retrieved"
    destination.mkdir()
    marker = destination / "competitor"
    marker.write_text("keep")
    with pytest.raises((FileExistsError, OSError)):
        c.publish(destination, {"result.json": b"{}\n"})
    assert marker.read_text() == "keep"


def test_write_all_completes_after_partial_os_write(tmp_path, monkeypatch):
    path = tmp_path / "closure.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    original = c.os.write

    def partial(fd, raw):
        return original(fd, bytes(raw[: max(1, len(raw) // 3)]))

    monkeypatch.setattr(c.os, "write", partial)
    payload = b'{"physical":"complete"}\n'
    try:
        c.write_all(descriptor, payload)
    finally:
        os.close(descriptor)
    assert path.read_bytes() == payload


def test_finish_rolls_back_owned_tree_when_closure_publication_fails(
    tmp_path, monkeypatch
):
    values, _, sha, _ = fixture()
    response = {
        "schema": "olmo-granite-primary-capacity-feasibility-remote-collection/v1",
        "config_sha256": sha,
        "installed": INSTALLED,
        "files": {
            n: {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "base64": __import__("base64").b64encode(raw).decode(),
            }
            for n, raw in values.items()
        },
        "probe_source_stat_identities": [
            {"path": f"/s{i}", "bytes": 1, "device": 1, "inode": i, "mtime_ns": 1}
            for i in (1, 2)
        ],
        "checkpoint_stat_identities": [
            {"path": f"/c{i}", "bytes": 1, "device": 1, "inode": i + 2, "mtime_ns": 1}
            for i in (1, 2)
        ],
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "validate_local_context", lambda *_args: None)
    monkeypatch.setattr(
        c.os, "link", lambda *_a: (_ for _ in ()).throw(FileExistsError("race"))
    )
    with pytest.raises(FileExistsError):
        c._finish(encoded(response), sha)
    assert not (tmp_path / "retrieved-feasibility-v1").exists()
    assert not (tmp_path / "feasibility-v1-physical-closure-v1.json").exists()


def test_finish_refuses_replaced_closure_and_preserves_competitor(
    tmp_path, monkeypatch
):
    values, _, sha, _ = fixture()
    response = {
        "schema": "olmo-granite-primary-capacity-feasibility-remote-collection/v1",
        "config_sha256": sha,
        "installed": INSTALLED,
        "files": {
            name: {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "base64": __import__("base64").b64encode(raw).decode(),
            }
            for name, raw in values.items()
        },
        "probe_source_stat_identities": [
            {"path": f"/s{i}", "bytes": 1, "device": 1, "inode": i, "mtime_ns": 1}
            for i in (1, 2)
        ],
        "checkpoint_stat_identities": [
            {"path": f"/c{i}", "bytes": 1, "device": 1, "inode": i + 2, "mtime_ns": 1}
            for i in (1, 2)
        ],
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "validate_local_context", lambda *_args: None)
    real_link = c.os.link

    def replace_after_link(source, destination):
        real_link(source, destination)
        Path(destination).unlink()
        Path(destination).write_bytes(b"competitor\n")

    monkeypatch.setattr(c.os, "link", replace_after_link)
    with pytest.raises(RuntimeError, match="published closure changed"):
        c._finish(encoded(response), sha)
    assert (
        tmp_path / "feasibility-v1-physical-closure-v1.json"
    ).read_bytes() == b"competitor\n"
    assert not (tmp_path / "retrieved-feasibility-v1").exists()


def test_embedded_remote_checker_executes_to_decoder_and_rejects_physical_tamper(
    tmp_path,
):
    actual_inventory = actual_capacity_inventory()
    assert actual_inventory[:9] == BASE
    assert actual_inventory[-2:] == CAPACITY
    BASE[:] = actual_inventory[:9]
    CAPACITY[:] = actual_inventory[-2:]
    values, config, sha, targets = fixture()
    child, monitor = 900_000_001, 900_000_002
    for name in (
        "launch.json",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/WORK-COMPLETE.json",
    ):
        row = json.loads(values[name])
        if "pid" in row:
            row["pid"] = child
        if "monitor_pid" in row:
            row["monitor_pid"] = monitor
        values[name] = encoded(row)
    for name in ("dispatch.json", "monitor-launch.json"):
        row = json.loads(values[name])
        row["monitor_pid"] = monitor
        values[name] = encoded(row)
    for i in range(1, 5):
        name = f"run-v1/probes/probe-{i:02d}.json"
        row = json.loads(values[name])
        for pass_name in ("first_pass", "second_pass"):
            for trace_name in ("teacher_trace", "mapped_trace"):
                row[pass_name][trace_name][0]["process_id"] = child
        values[name] = encoded(row)
    resource_rows = [
        json.loads(x) for x in values["run-v1/resources.jsonl"].splitlines()
    ]
    for row in resource_rows:
        row["processes"] = [
            {"pid": child, "used_bytes": 40 << 30},
            {"pid": c.PROTECTED_PID, "used_bytes": 18 << 30},
        ]
    values["run-v1/resources.jsonl"] = b"".join(encoded(x) for x in resource_rows)
    result = json.loads(values["run-v1/result.json"])
    result["resources"] = c.binding(
        values["run-v1/resources.jsonl"], c.RUN / "resources.jsonl"
    )
    for key, prefix in (("probe_receipts", "probe"), ("cleanup_receipts", "probe")):
        result[key] = [
            c.binding(values[name], c.RUN / name.removeprefix("run-v1/"))
            for name in (
                [f"run-v1/probes/probe-{i:02d}.json" for i in range(1, 5)]
                if key == "probe_receipts"
                else [f"run-v1/probes/probe-{i:02d}-cleanup.json" for i in range(1, 5)]
            )
        ]
    values["run-v1/result.json"] = encoded(result)
    work = json.loads(values["run-v1/WORK-COMPLETE.json"])
    work["result"] = c.binding(values["run-v1/result.json"], c.RUN / "result.json")
    values["run-v1/WORK-COMPLETE.json"] = encoded(work)

    code = tmp_path / "code"
    attempt = tmp_path / "attempt"
    code.mkdir()
    attempt.mkdir()
    for name in c.EXPECTED_INSTALLED:
        (code / name).write_bytes(b"# fixture\n")
    (code / "collect_feasibility.py").write_bytes(
        (ROOT / "collect_feasibility.py").read_bytes()
    )
    (code / "probe_phase.py").write_bytes((ROOT / "probe_phase.py").read_bytes())
    for name, raw in values.items():
        path = attempt / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    source_paths = [tmp_path / "source-a.pt", tmp_path / "source-b.pt"]
    checkpoint_paths = [tmp_path / "fresh.pt", tmp_path / "seeded.pt"]
    for path in source_paths + checkpoint_paths:
        path.write_bytes(b"stat-only")

    def ident(path):
        s = path.stat()
        return {
            "path": str(path),
            "bytes": s.st_size,
            "device": s.st_dev,
            "inode": s.st_ino,
            "mtime_ns": s.st_mtime_ns,
        }

    lock = tmp_path / "lock"
    lock.write_bytes(b"")
    lock_stat = lock.stat()
    config.update(
        {
            "models": {"target": {"artifact_manifest_sha256": "f" * 64}},
            "lock": {
                "path": str(lock),
                "device": lock_stat.st_dev,
                "inode": lock_stat.st_ino,
            },
        }
    )
    config_raw = encoded(config)
    sha = hashlib.sha256(config_raw).hexdigest()
    (code / "protocol-h100-v1.json").write_bytes(config_raw)
    # Rebind the now-real config digest through every lifecycle/result receipt.
    for name in c.ALL_FILES:
        path = attempt / name
        if name.endswith(".json"):
            row = json.loads(path.read_bytes())
            if "config_sha256" in row:
                row["config_sha256"] = sha
            if name == "monitor-launch.json":
                row["arguments"][5] = sha
            path.write_bytes(encoded(row))
    # Recompute result/work bindings after the digest rewrite.
    result_path = attempt / "run-v1/result.json"
    result = json.loads(result_path.read_bytes())
    for key, names in (
        ("probe_receipts", [f"probes/probe-{i:02d}.json" for i in range(1, 5)]),
        (
            "cleanup_receipts",
            [f"probes/probe-{i:02d}-cleanup.json" for i in range(1, 5)],
        ),
    ):
        result[key] = [
            c.binding((attempt / "run-v1" / n).read_bytes(), c.RUN / n) for n in names
        ]
    for key, n in (
        ("resources", "resources.jsonl"),
        ("admission", "admission.json"),
        ("runtime_controls", "runtime-controls.json"),
    ):
        result[key] = c.binding((attempt / "run-v1" / n).read_bytes(), c.RUN / n)
    result_path.write_bytes(encoded(result))
    work_path = attempt / "run-v1/WORK-COMPLETE.json"
    work = json.loads(work_path.read_bytes())
    work["result"] = c.binding(result_path.read_bytes(), c.RUN / "result.json")
    work_path.write_bytes(encoded(work))
    validated = {
        "indexed": {
            case: {"render_checks": {"granite": target_row}}
            for case, target_row in targets.items()
        },
        "source_rows": {
            case: {"stat_identity": ident(path)}
            for case, path in zip(targets, source_paths, strict=True)
        },
        "initialized_stat": ident(checkpoint_paths[0]),
        "seeded_stat": ident(checkpoint_paths[1]),
        "initialized_manifest": {"tensors": [{"name": n, "shape": s} for n, s in BASE]},
    }
    (attempt / "validated.json").write_text(json.dumps(validated))
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text(
        "#!/bin/sh\necho 'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e, 68068, 18472 MiB'\n"
    )
    nvidia.chmod(nvidia.stat().st_mode | stat.S_IXUSR)
    script = c._remote_script().replace(
        "validated=phase.validate_config(config,config_path,expected)",
        "validated=json.loads(raw(attempt/'validated.json'))",
    )
    env = {
        **os.environ,
        "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
    }
    completed = subprocess.run(
        [sys.executable, "-", str(code), sha, str(attempt)],
        input=script,
        text=True,
        capture_output=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    decoded, response = c.decode_response(completed.stdout.encode(), sha)
    assert len(decoded) == 20 and response["historical_tensor_files_rehashed"] == 0
    validated["initialized_stat"]["inode"] += 1
    (attempt / "validated.json").write_text(json.dumps(validated))
    hostile = subprocess.run(
        [sys.executable, "-", str(code), sha, str(attempt)],
        input=script,
        text=True,
        capture_output=True,
        env=env,
    )
    assert (
        hostile.returncode != 0 and "historical stat identity changed" in hostile.stderr
    )
