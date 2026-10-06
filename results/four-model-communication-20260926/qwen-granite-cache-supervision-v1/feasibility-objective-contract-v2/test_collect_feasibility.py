from __future__ import annotations
import copy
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
spec = importlib.util.spec_from_file_location(
    "cache_supervision_collector", ROOT / "collect_feasibility.py"
)
assert spec and spec.loader
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
FLAGS = c.FLAGS
BASE = [
    ("encoder", [40, 4096, 256]),
    ("decoder", [40, 256, 2048]),
    ("bias", [40, 1, 2048]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
]


def manifest(after=False):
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
    return rows


def gradients(second=False):
    rows = []
    for n, s in BASE:
        norm = 1.0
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


def execution(arm, target_row, second=False):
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
            "purpose": f"cache_supervision_{arm}_{kind}",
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
            "label": "kl_cache_0p02_treatment",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "normalized_prefix_cache_mse_weight": 0.02,
            "weight_sweep": False,
        },
        "ce": 0.3,
        "kl_native_to_mapped": 0.2,
        "normalized_prefix_cache_mse": 0.1,
        "loss": 0.202,
        "cache_supervision_contribution": 0.002,
        "objective_arithmetic_raw_equal": True,
        "gradients": gradients(second),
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


def optimizer():
    names = BASE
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


def probe(index, spec, target_row):
    first = execution(spec["arm"], target_row)
    second = execution(spec["arm"], target_row, True)
    state = optimizer()
    return {
        "schema": "qwen-granite-cache-supervision-feasibility-probe/v1",
        "probe_index": index,
        **spec,
        "parameter_manifest_before": manifest(),
        "parameter_manifest_after": manifest(True),
        "trainable_parameters": 69079040,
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


def claim(config_sha: str, pid: int = 123) -> bytes:
    return encoded(
        {
            "schema": "qwen-granite-cache-supervision-feasibility-collector-claim/v1",
            "pid": pid,
            "config_sha256": config_sha,
            "collector_sha256": hashlib.sha256(
                (ROOT / "collect_feasibility.py").read_bytes()
            ).hexdigest(),
            "started_unix": 1.0,
            **FLAGS,
        }
    )


def fixture():
    config: dict[str, Any] = {
        "probes": [
            {
                "case_id": "source",
                "training_step": 740,
                "source_tokens": 646,
                "target_tokens": 696,
                "extreme": "maximum_source",
                "arm": c.ARMS[0],
            },
            {
                "case_id": "target",
                "training_step": 645,
                "source_tokens": 629,
                "target_tokens": 720,
                "extreme": "maximum_target",
                "arm": c.ARMS[1],
            },
        ],
    }
    sha = "a" * 64
    targets = {"source": target(696), "target": target(720)}
    values = {"run.log": b"", "monitor.log": b""}
    lifecycle = {
        "dispatch.json": {
            "schema": "qwen-granite-cache-supervision-feasibility-dispatch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": sha,
            "output": str(c.ATTEMPT / "run-v1"),
            **FLAGS,
        },
        "monitor-launch.json": {
            "schema": "qwen-granite-cache-supervision-feasibility-monitor-launch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": sha,
            "output": str(c.ATTEMPT / "run-v1"),
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(c.REMOTE_CODE / "launch_feasibility.py"),
                "--config",
                str(c.REMOTE_CODE / "protocol-gh200-v1.json"),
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
            "timeout_seconds": 600,
            "config_sha256": sha,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
        "exit.json": {
            "pid": 12,
            "monitor_pid": 11,
            "started_unix": 2.0,
            "finished_unix": 5.0,
            "timeout_seconds": 600,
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
            "schema": "qwen-granite-cache-supervision-feasibility-run/v1",
            "pid": 12,
            "started_unix": 3.0,
            "config_sha256": sha,
        },
    }
    values.update({n: encoded(v) for n, v in lifecycle.items()})
    probes = []
    for i, specification in enumerate(config["probes"], 1):
        p = probe(i, specification, targets[specification["case_id"]])
        probes.append(p)
        values[f"run-v1/probes/probe-{i:02d}.json"] = encoded(p)
        values[f"run-v1/probes/probe-{i:02d}-cleanup.json"] = encoded(
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        )
    admission = {
        "schema": "qwen-granite-cache-supervision-feasibility-admission/v1",
        "unix": 3.01,
        "gpu": {
            "uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1 << 30},
        "free_disk_bytes": 100 << 30,
        "processes": [],
        "own_bytes": 0,
    }
    controls = {
        "schema": "qwen-granite-cache-supervision-feasibility-runtime-controls/v1",
        "seed": 2026100222,
        "probe_order": config["probes"],
        "allocator_limit_bytes": 44 << 30,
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
                "processes": [{"pid": 12, "used_bytes": 40 << 30}],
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
            for i in range(1, 3)
        ],
        "cleanup_receipts": [
            c.binding(
                values[f"run-v1/probes/probe-{i:02d}-cleanup.json"],
                c.RUN / f"probes/probe-{i:02d}-cleanup.json",
            )
            for i in range(1, 3)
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
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 2,
        **FLAGS,
    }
    values["run-v1/result.json"] = encoded(result)
    values["run-v1/WORK-COMPLETE.json"] = encoded(
        {
            "schema": "qwen-granite-cache-supervision-feasibility-work-complete/v1",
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
    with pytest.raises(ValueError, match="gradient"):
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


def test_rejects_coherently_forged_cache_objective_arithmetic():
    values, config, sha, targets = fixture()

    def forge(row):
        row["first_pass"]["cache_supervision_contribution"] = 0.004
        row["first_pass"]["loss"] = 0.204

    mutate_json(values, "run-v1/probes/probe-01.json", forge)
    with pytest.raises(ValueError, match="forward/backward"):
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
        "schema": "qwen-granite-cache-supervision-feasibility-remote-collection/v1",
        "config_sha256": sha,
        "installed": {name: "f" * 64 for name in c.EXPECTED_INSTALLED},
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
    monkeypatch.setattr(
        c.subprocess,
        "run",
        lambda *_a, **_k: type(
            "R", (), {"returncode": 0, "stdout": "not-json", "stderr": ""}
        )(),
    )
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


def test_recovery_requires_verified_claim_and_response(tmp_path, monkeypatch):
    sha = "c" * 64
    monkeypatch.setattr(c, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        c.validate_claim(sha)
    target = tmp_path / "target"
    target.write_bytes(claim(sha))
    (tmp_path / "collector-once.claim").symlink_to(target)
    with pytest.raises(OSError):
        c.validate_claim(sha)
    (tmp_path / "collector-once.claim").unlink()
    (tmp_path / "collector-once.claim").write_bytes(claim(sha))
    c.validate_claim(sha)
    with pytest.raises(FileNotFoundError):
        c.main(["--config-sha256", sha, "--recover"])
    row = json.loads((tmp_path / "collector-once.claim").read_bytes())
    row["config_sha256"] = "d" * 64
    (tmp_path / "collector-once.claim").write_bytes(encoded(row))
    with pytest.raises(ValueError, match="claim"):
        c.validate_claim(sha)


def test_claim_same_size_replacement_before_publication_is_rejected(
    tmp_path, monkeypatch
):
    sha = "e" * 64
    monkeypatch.setattr(c, "ROOT", tmp_path)
    path = tmp_path / "collector-once.claim"
    path.write_bytes(claim(sha, 123))
    claim_identity, collector_identity = c.validate_claim(sha)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(claim(sha, 456))
    assert replacement.stat().st_size == path.stat().st_size
    os.replace(replacement, path)
    monkeypatch.setattr(c, "decode_response", lambda *_args: ({}, {}))
    monkeypatch.setattr(c, "validate_local_context", lambda *_args: None)
    with pytest.raises(ValueError, match="identity"):
        c._finish(b"ignored", sha, claim_identity, collector_identity)
    assert not (tmp_path / "retrieved-feasibility-objective-contract-v2").exists()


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
        "schema": "qwen-granite-cache-supervision-feasibility-remote-collection/v1",
        "config_sha256": sha,
        "installed": {name: "f" * 64 for name in c.EXPECTED_INSTALLED},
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
    monkeypatch.setattr(c, "revalidate_identity", lambda *_args: None)
    monkeypatch.setattr(
        c.os, "link", lambda *_a: (_ for _ in ()).throw(FileExistsError("race"))
    )
    with pytest.raises(FileExistsError):
        c._finish(encoded(response), sha, (1, 1, 1, 1), (1, 1, 1, 1))
    assert not (tmp_path / "retrieved-feasibility-objective-contract-v2").exists()
    assert not (
        tmp_path / "feasibility-objective-contract-v2-physical-closure-v1.json"
    ).exists()


def test_embedded_remote_checker_executes_to_decoder_and_rejects_physical_tamper(
    tmp_path,
):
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
    for i in range(1, 3):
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
        row["processes"] = [{"pid": child, "used_bytes": 40 << 30}]
    values["run-v1/resources.jsonl"] = b"".join(encoded(x) for x in resource_rows)
    result = json.loads(values["run-v1/result.json"])
    result["resources"] = c.binding(
        values["run-v1/resources.jsonl"], c.RUN / "resources.jsonl"
    )
    for key, prefix in (("probe_receipts", "probe"), ("cleanup_receipts", "probe")):
        result[key] = [
            c.binding(values[name], c.RUN / name.removeprefix("run-v1/"))
            for name in (
                [f"run-v1/probes/probe-{i:02d}.json" for i in range(1, 3)]
                if key == "probe_receipts"
                else [f"run-v1/probes/probe-{i:02d}-cleanup.json" for i in range(1, 3)]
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
    training_data = tmp_path / "training-cases.json"
    source_manifest = tmp_path / "source-manifest.json"
    training_physical = tmp_path / "training-physical.json"
    public_targets = {
        key: {k: v for k, v in row.items() if not k.startswith("_")}
        for key, row in targets.items()
    }
    training_data.write_bytes(
        encoded(
            {
                "training_cases": [
                    {"id": key, "render_checks": {"granite": row}}
                    for key, row in public_targets.items()
                ]
            }
        )
    )
    source_manifest.write_bytes(
        encoded(
            {
                "records": [
                    {"case_id": key, "stat_identity": ident(path)}
                    for key, path in zip(targets, source_paths, strict=True)
                ]
            }
        )
    )
    training_physical.write_bytes(
        encoded(
            {
                "endpoint_stat": ident(checkpoint_paths[0]),
                "seeded_control_stat": ident(checkpoint_paths[1]),
            }
        )
    )
    predecessor = {
        "data": c.binding(
            training_data.read_bytes(), Path("/remote/training-cases.json")
        ),
        "source_manifest": c.binding(
            source_manifest.read_bytes(), Path("/remote/source-manifest.json")
        ),
    }
    (code / "predecessor-config.json").write_bytes(encoded(predecessor))
    (code / "fresh-endpoint-manifest.json").write_bytes(
        encoded({"tensors": [{"name": n, "shape": s} for n, s in BASE]})
    )
    config.update(
        {
            "predecessor_config": c.binding(
                (code / "predecessor-config.json").read_bytes(),
                c.REMOTE_CODE / "predecessor-config.json",
            ),
            "matched_fresh_training_physical_closure": c.binding(
                training_physical.read_bytes(),
                Path("/remote/training-physical.json"),
            ),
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
    (code / "protocol-gh200-v1.json").write_bytes(config_raw)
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
        ("probe_receipts", [f"probes/probe-{i:02d}.json" for i in range(1, 3)]),
        (
            "cleanup_receipts",
            [f"probes/probe-{i:02d}-cleanup.json" for i in range(1, 3)],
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
        "fresh_endpoint_stat": ident(checkpoint_paths[0]),
        "seeded_stat": ident(checkpoint_paths[1]),
        "fresh_endpoint_manifest": {
            "tensors": [{"name": n, "shape": s} for n, s in BASE]
        },
    }
    (attempt / "validated.json").write_text(json.dumps(validated))
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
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
    assert len(decoded) == 16 and response["historical_tensor_files_rehashed"] == 0
    local_root = tmp_path / "local"
    upload = local_root / "upload-v1"
    upload.mkdir(parents=True)
    for name in c.EXPECTED_INSTALLED:
        (upload / name).write_bytes((code / name).read_bytes())
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(c.REMOTE_CODE),
        "contains_tensors": False,
        "files": {
            name: c.binding((upload / name).read_bytes(), c.REMOTE_CODE / name)
            for name in c.EXPECTED_INSTALLED
        },
        **FLAGS,
    }
    manifest_raw = encoded(manifest)
    (local_root / "upload-manifest-v1.json").write_bytes(manifest_raw)
    archive_raw = b"reviewed archive"
    (local_root / "code-config-data-v1.tar.gz").write_bytes(archive_raw)
    readiness = {
        "schema": "qwen-granite-cache-supervision-feasibility-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_CACHE_SUPERVISION_FEASIBILITY_RUN",
        "approved": True,
        "config_sha256": sha,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_raw).hexdigest(),
        "driver_sha256": manifest["files"]["probe_phase.py"]["sha256"],
        "launcher_sha256": manifest["files"]["launch_feasibility.py"]["sha256"],
        "collector_sha256": manifest["files"]["collect_feasibility.py"]["sha256"],
        "code_review_sha256": manifest["files"]["code-review-v1.json"]["sha256"],
        **FLAGS,
    }
    (local_root / "independent-readiness-v1.json").write_bytes(encoded(readiness))
    old_root, old_data, old_source, old_physical = (
        c.ROOT,
        c.TRAIN_DATA,
        c.SOURCE_MANIFEST,
        c.TRAINING_PHYSICAL,
    )
    for name, value in (
        ("ROOT", local_root),
        ("TRAIN_DATA", training_data),
        ("SOURCE_MANIFEST", source_manifest),
        ("TRAINING_PHYSICAL", training_physical),
    ):
        setattr(c, name, value)
    try:
        c.validate_local_context(decoded, response, sha)
        forged_decoded = dict(decoded)
        forged_probe = json.loads(forged_decoded["run-v1/probes/probe-01.json"])
        forged_probe["first_pass"]["cache_supervision_contribution"] = 0.004
        forged_probe["first_pass"]["loss"] = 0.204
        forged_decoded["run-v1/probes/probe-01.json"] = encoded(forged_probe)
        with pytest.raises(ValueError, match="forward/backward"):
            c.validate_local_context(forged_decoded, response, sha)
        forged = copy.deepcopy(response)
        forged["checkpoint_stat_identities"][0]["inode"] += 1
        with pytest.raises(ValueError, match="historical stat crosslink"):
            c.validate_local_context(decoded, forged, sha)
    finally:
        for name, value in (
            ("ROOT", old_root),
            ("TRAIN_DATA", old_data),
            ("SOURCE_MANIFEST", old_source),
            ("TRAINING_PHYSICAL", old_physical),
        ):
            setattr(c, name, value)
    probe_path = attempt / "run-v1/probes/probe-01.json"
    original_probe = probe_path.read_bytes()
    forged_probe = json.loads(original_probe)
    forged_probe["first_pass"]["cache_supervision_contribution"] = 0.004
    forged_probe["first_pass"]["loss"] = 0.204
    probe_path.write_bytes(encoded(forged_probe))
    arithmetic_hostile = subprocess.run(
        [sys.executable, "-", str(code), sha, str(attempt)],
        input=script,
        text=True,
        capture_output=True,
        env=env,
    )
    assert (
        arithmetic_hostile.returncode != 0
        and "forward/backward proof changed" in arithmetic_hostile.stderr
    )
    probe_path.write_bytes(original_probe)
    validated["fresh_endpoint_stat"]["inode"] += 1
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
