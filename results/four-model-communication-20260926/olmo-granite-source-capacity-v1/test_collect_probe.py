from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("olmo_collect_probe", HERE / "collect_probe.py")
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)
PRODUCER_SPEC = importlib.util.spec_from_file_location(
    "olmo_source_feasibility", HERE / "source_feasibility.py"
)
assert PRODUCER_SPEC and PRODUCER_SPEC.loader
producer = importlib.util.module_from_spec(PRODUCER_SPEC)
PRODUCER_SPEC.loader.exec_module(producer)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _bind(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha(path)}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, str], dict[str, Any]]:
    root = tmp_path / "study"
    code = root / "code-v1"
    parent = root / "attempt-v1"
    run = parent / "run-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    installed_file = code / "source_feasibility.py"
    installed_file.write_text("driver")
    installed = {"source_feasibility.py": _sha(installed_file)}
    plan = code / "PLAN.md"
    manifest = code / "roster-manifest-v1.json"
    data_path = code / "cases-v1.json"
    plan.write_text("plan")
    manifest.write_text("{}")
    rows: list[dict[str, Any]] = []
    for index in range(2048):
        bucket = "approximately-256" if index < 1024 else "approximately-512"
        prefix = (100 + index) if index < 1024 else (200 + index)
        rows.append({
            "id": f"train-{index}", "split": "train", "study_split": "training",
            "prefix_bucket": bucket, "article_sha256": f"{index:064x}"[-64:],
            "document": "document", "document_sha256": hashlib.sha256(b"document").hexdigest(),
            "continuation": "continuation",
            "continuation_sha256": hashlib.sha256(b"continuation").hexdigest(),
            "render_checks": {"olmo2": {
                "prefix_tokens": prefix,
                "prefix_ids": {"count": prefix, "sha256": _canonical([0] * prefix)},
                "continuation_ids": {"count": 65, "sha256": _canonical([1] + [2] * 64)},
                "target_ids": {"count": 64, "sha256": _canonical([2] * 64)},
            }},
        })
    for index in range(64):
        rows.append({"id": f"dev-{index}", "split": "dev", "study_split": "validation",
                     "prefix_bucket": "approximately-256", "article_sha256": "4" * 64,
                     "render_checks": {"olmo2": {"prefix_tokens": 300}}})
    _write(data_path, {"cases": rows})
    selected = [rows[0], rows[1023], rows[1024], rows[2047]]
    lock = tmp_path / "lock"
    lock.write_text("")
    lock_stat = lock.stat()
    config = {
        "schema": "olmo-granite-source-capacity-config/v1", "worker_id": "h100",
        "timeout_seconds": 600, "seed": 2026100221, "flags": FLAGS, "data": _bind(data_path),
        "manifest": _bind(manifest), "plan": _bind(plan),
        "cases": [{"case_id": row["id"],
                   "target_ids_sha256": row["render_checks"]["olmo2"]["target_ids"]["sha256"]}
                  for row in selected],
        "model": {"artifact_manifest_sha256": "a" * 64},
        "thresholds": {
            "roundtrip_key_nrmse_maximum": 1e-5,
            "roundtrip_key_maximum_absolute_error_to_reference_rms_maximum": 1e-4,
            "continuation_mean_kl_maximum": 1e-5,
            "continuation_absolute_mean_target_nll_delta_maximum": 1e-4,
            "continuation_argmax_matches": 64,
        },
        "projections": {"cohort_cases": 2112, "maximum_prefix_tokens": 1024,
                        "serialization_allowance": 1.1, "maximum_seconds": 21600,
                        "disk_reserve_bytes": 30 << 30},
        "cuda": {"gpu_uuid": "GPU-test", "protected_pid": 68068,
                 "minimum_free_bytes": 50 << 30, "allocator_limit_bytes": 44 << 30,
                 "process_ceiling_bytes": 43 << 30, "disk_reserve_bytes": 30 << 30,
                 "minimum_host_available_bytes": 64 << 30,
                 "process_rss_ceiling_bytes": 64 << 30},
        "lock": {"path": str(lock), "device": lock_stat.st_dev, "inode": lock_stat.st_ino},
    }
    config_path = code / "protocol-h100-v1.json"
    _write(config_path, config)
    config_sha = _sha(config_path)
    pid, monitor_pid = 999991, 999992
    dispatch = {"schema": "olmo-granite-source-capacity-dispatch/v1", "monitor_pid": monitor_pid,
                "unix": 1.0, "config_sha256": config_sha, "output": str(run), **FLAGS}
    _write(parent / "dispatch.json", dispatch)
    _write(parent / "monitor-launch.json", {**dispatch,
           "schema": "olmo-granite-source-capacity-monitor-launch/v1", "arguments": ["monitor"]})
    launch = {"pid": pid, "monitor_pid": monitor_pid, "started_unix": 2.0,
              "timeout_seconds": 600.0, "config_sha256": config_sha,
              "cublas_workspace_config": ":4096:8", **FLAGS}
    _write(parent / "launch.json", launch)
    _write(parent / "exit.json", {**launch, "finished_unix": 7.0, "returncode": 0,
           "timed_out": False, "signals_received": [], "signals_sent": [], "child_reaped": True})
    (parent / "monitor.log").write_text("monitor\r\n")
    (parent / "run.log").write_text("run\r\n")
    _write(run / "RUN.json", {"schema": "olmo-granite-source-capacity-run/v1", "pid": pid,
           "unix": 3.0, "config": _bind(config_path), "runtime_versions": {}, **FLAGS})
    admission = {"schema": "olmo-granite-source-capacity-admission/v1",
                 "gpu": {"uuid": "GPU-test", "free_bytes": 60 << 30, "total_bytes": 80 << 30},
                 "host_memory": {"available_bytes": 70 << 30, "process_rss_bytes": 1 << 30},
                 "processes": [{"pid": 68068, "used_bytes": 1},
                               {"pid": pid, "used_bytes": 2}], "own_bytes": 2,
                 "free_disk_bytes": 100 << 30, "unix": 3.1}
    _write(run / "admission.json", admission)
    _write(run / "runtime-controls.json", {
        "schema": "olmo-granite-source-capacity-runtime-controls/v1",
        "seed": 2026100221, "torch_initial_seed": 2026100221,
        "cuda_initial_seed": 2026100221, "deterministic_algorithms_enabled": True,
        "cublas_workspace_config": ":4096:8", "cuda_visible_devices": "GPU-test",
        "visible_device_count": 1, "active_device_index": 0, "active_device_name": "H100",
        "matmul_tf32_allowed": False, "cudnn_tf32_allowed": False,
    })
    tensor = {"name": "weight", "shape": [1], "count": 1, "dtype": "torch.float32",
              "device": "cuda", "native_sha256": "5" * 64, "finite": True}
    body = {"tensor_count": 1, "finite": True, "tensors": [tensor]}
    model = {**body, "manifest_sha256": hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    _write(run / "model-before.json", model)
    _write(run / "model-after.json", model)
    measurements = []
    for case in selected:
        prefix = case["render_checks"]["olmo2"]["prefix_tokens"]
        prefix_ids = [0] * prefix
        continuation_ids = [1] + [2] * 64
        target_ids = continuation_ids[1:]
        suffix_ids = continuation_ids[:-1]
        score = {"native_nll": 1.0, "arm_nll": 1.0, "nll_delta": 0.0,
                 "kl_native_to_arm": 0.0, "scored_tokens": 64, "vocab_size": 10,
                 "target_ids_sha256": _canonical([target_ids]), "argmax_matches": 64,
                 "logits_bit_identical": True}
        def trace(purpose: str, kind: str) -> dict[str, Any]:
            if kind == "prefill":
                consumed = prefix_ids
                validated = {"input_tokens": prefix, "consumed_input_ids": consumed,
                    "input_ids_sha256": _canonical([consumed]), "resulting_cache_tokens": prefix}
                cache, cache_length, forwarded, native = False, 0, prefix, True
            else:
                consumed = prefix_ids + suffix_ids if kind == "native_full" else suffix_ids
                cached = kind == "cached_suffix"
                validated = {"execution_kind": kind, "prefix_tokens": prefix,
                    "cache_tokens_consumed": prefix if cached else 0,
                    "input_tokens": len(consumed), "consumed_input_ids": consumed,
                    "input_ids_sha256": _canonical([consumed]), "target_ids": target_ids,
                    "target_ids_sha256": _canonical([target_ids]), "scored_tokens": 64}
                cache, cache_length, forwarded, native = cached, prefix if cached else 0, 0 if cached else prefix, not cached
            raw = {"model_id": "olmo2", "process_id": pid,
                "model_artifacts_sha256": "a" * 64, "input_tokens": len(consumed),
                "input_ids_sha256": _canonical([consumed]), "cache_present": cache,
                "cache_seq_length": cache_length, "prefix_tokens_forwarded": forwarded,
                "used_native_prefix": native, "generated_native_prefix": native, "purpose": purpose.replace("_", "-")}
            return {"raw": [raw], "validated": validated}
        traces = {
            "native_full": trace("native_full", "native_full"),
            "native_full_repeat": trace("native_full_repeat", "native_full"),
            "native_prefix": trace("native_prefix", "prefill"),
            "native_prefix_repeat": trace("native_prefix_repeat", "prefill"),
            "native_cached": trace("native_cached", "cached_suffix"),
            "reconstructed_cached": trace("reconstructed_cached", "cached_suffix"),
        }
        measurements.append({
            "schema": "olmo-granite-source-capacity-case/v1", "case_id": case["id"],
            "article_sha256": case["article_sha256"], "prefix_bucket": case["prefix_bucket"],
            "prefix_tokens": prefix, "continuation_tokens": 65, "scored_tokens": 64,
            "prefix_ids_sha256": _canonical(prefix_ids),
            "continuation_ids_sha256": _canonical(continuation_ids),
            "target_ids_sha256": _canonical(target_ids),
            "geometry": {"layers": 1, "kv_heads": 1, "head_dim": 1,
                         "content_shape": [1, 2, prefix, 1, 1]},
            "content_nbytes": prefix * 8,
            "timing_seconds": {"native_full": 0.1, "capture": prefix * .001,
                               "conversion": 0.0, "cpu_copy": 0.0},
            "roundtrip": {"layers": [{"layer": 0, "key_difference_rms": 0.0,
                 "key_nrmse": 0.0, "key_maximum_absolute_error": 0.0,
                 "key_reference_rms": 1.0,
                 "key_maximum_absolute_error_to_reference_rms": 0.0,
                 "zero_reference_exact": True, "value_bit_identical": True}], "all_finite": True},
            "repeat_prefix": {"layers": [{"layer": 0, "key_bit_identical": True,
                                             "value_bit_identical": True}], "all_bit_identical": True},
            "repeat_full_logits_bit_identical": True, "native_cached": score,
            "reconstructed_cached": score, "traces": traces,
            "gates": {"roundtrip": True, "continuation": True,
                      "repeat_prefix": True, "repeat_full": True}, "passed": True,
        })
    _jsonl(run / "measurements.jsonl", measurements)
    resources = []
    for stage in ["model-loaded", "case-1-complete", "case-2-complete",
                  "case-3-complete", "case-4-complete"]:
        resources.append({"stage": stage, "gpu": admission["gpu"],
            "host_memory": admission["host_memory"],
            "processes": [{"pid": 68068, "used_bytes": 1}, {"pid": pid, "used_bytes": 1}],
            "own_bytes": 1, "free_disk_bytes": 100 << 30, "unix": 4.0,
            "allocated_bytes": 1, "reserved_bytes": 1,
            "peak_reserved_bytes": 1, "peak_allocated_bytes": 1})
    _jsonl(run / "resources.jsonl", resources)
    prefix_sum = sum(row["render_checks"]["olmo2"]["prefix_tokens"] for row in rows)
    conservative = int(2112 * 1024 * 8 * 1.1 + .999999)
    projected = int(prefix_sum * 8 * 1.1 + .999999)
    runtime = 1.0 + 2 * .001 * 2112 * 1024
    _write(run / "projections.json", {"cohort_cases": 2112,
        "observed_prefix_token_sum": prefix_sum,
        "inventory_scope": "capacity-reference-only-2048TRAIN-plus-64DEV-no-future-use-authorized",
        "model_load_seconds": 1.0, "measured_bytes_per_token_maximum": 8.0,
        "measured_seconds_per_token_maximum": .001, "projected_storage_bytes": projected,
        "conservative_all_prefix_storage_bytes": conservative,
        "current_free_disk_bytes": 100 << 30, "disk_reserve_bytes": 30 << 30,
        "projected_runtime_seconds": runtime, "maximum_runtime_seconds": 21600,
        "storage_gate_passed": True, "runtime_gate_passed": True})
    _write(run / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    result = {"schema": "olmo-granite-source-capacity-result/v1", "config": _bind(config_path),
        "admission": _bind(run / "admission.json"), "model_before": _bind(run / "model-before.json"),
        "measurements": _bind(run / "measurements.jsonl"), "resources": _bind(run / "resources.jsonl"),
        "model_after": _bind(run / "model-after.json"), "projections": _bind(run / "projections.json"),
        "cleanup": _bind(run / "cleanup.json"),
        "runtime_controls": _bind(run / "runtime-controls.json"), "cases": 4, "all_case_gates_passed": True,
        "storage_gate_passed": True, "runtime_gate_passed": True,
        "feasible_for_route_planning": True, "independent_acceptance_required": True, **FLAGS}
    _write(run / "result.json", result)
    _write(run / "WORK-COMPLETE.json", {"schema": "olmo-granite-source-capacity-work-complete/v1",
        "pid": pid, "unix": 6.0, "config": _bind(config_path), "result": _bind(run / "result.json"),
        "strict_zero_cleanup": True, **FLAGS})
    return root, installed, config


def _actual_producer_measurement(case: dict[str, Any], pid: int) -> dict[str, Any]:
    import torch

    prefix = [0] * case["render_checks"]["olmo2"]["prefix_tokens"]
    continuation = [1] + [2] * 64
    targets = continuation[1:]
    rendered = {
        "prefix_ids": prefix, "continuation_ids": continuation, "target_ids": targets,
        "prefix_sha256": "prefix", "continuation_sha256": "continuation-boundary",
        "split_character": 1, "decoder_seed_id": 1,
    }
    case["render_checks"]["olmo2"].update({
        "prefix_sha256": "prefix", "continuation_sha256": "continuation-boundary",
        "split_character": 1, "total_tokens_through_targets": len(prefix) + 65,
    })

    class Runtime:
        tokenizer = None
        trace: list[dict[str, Any]] = []
        model_artifacts_sha256 = "a" * 64
        model = SimpleNamespace(config=SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
            hidden_size=1, num_attention_heads=1,
        ))

        @staticmethod
        def sync() -> None:
            return None

    runtime = Runtime()

    class Cache:
        def __init__(self) -> None:
            value = torch.ones((1, 1, len(prefix), 1), dtype=torch.float32)
            self.pairs = [(value, value.clone())]

    def raw(purpose: str, consumed: list[int], cached: bool) -> list[dict[str, Any]]:
        return [{
            "model_id": "olmo2", "process_id": pid,
            "model_artifacts_sha256": "a" * 64, "input_tokens": len(consumed),
            "input_ids_sha256": _canonical([consumed]), "cache_present": cached,
            "cache_seq_length": len(prefix) if cached else 0,
            "prefix_tokens_forwarded": 0 if cached else len(prefix),
            "used_native_prefix": not cached, "generated_native_prefix": not cached,
            "purpose": purpose,
        }]

    class Transfer:
        @staticmethod
        def continuation_logits(
            _runtime: Any, _rendered: Any, cache: Any, purpose: str
        ) -> Any:
            consumed = continuation[:-1] if cache is not None else prefix + continuation[:-1]
            runtime.trace = raw(purpose, consumed, cache is not None)
            return torch.zeros((1, 64, 10), dtype=torch.float32)

        @staticmethod
        def prefix_cache(_runtime: Any, _rendered: Any, purpose: str) -> Cache:
            runtime.trace = raw(purpose, prefix, False)
            return Cache()

    class Architectures:
        @staticmethod
        def cache_pairs(cache: Cache) -> Any:
            return cache.pairs

        @staticmethod
        def geometry(_model: Any) -> Any:
            return SimpleNamespace(layers=1, kv_heads=1, head_dim=1)

        @staticmethod
        def cache_to_content(_cache: Cache, _model: Any) -> Any:
            return torch.ones((1, len(prefix), 2, 1, 1), dtype=torch.float32)

        @staticmethod
        def content_to_cache(_content: Any, _model: Any) -> Cache:
            return Cache()

    scoring_spec = importlib.util.spec_from_file_location(
        "olmo_test_scoring",
        HERE.parent / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/continuation_scoring.py",
    )
    assert scoring_spec and scoring_spec.loader
    scoring = importlib.util.module_from_spec(scoring_spec)
    scoring_spec.loader.exec_module(scoring)
    thresholds = {
        "roundtrip_key_nrmse_maximum": 1e-5,
        "roundtrip_key_maximum_absolute_error_to_reference_rms_maximum": 1e-4,
        "continuation_mean_kl_maximum": 1e-5,
        "continuation_absolute_mean_target_nll_delta_maximum": 1e-4,
        "continuation_argmax_matches": 64,
    }
    rendering = SimpleNamespace(render_natural=lambda *_args, **_kwargs: rendered)
    return producer._measure_case(
        case, runtime, torch, rendering, Architectures, Transfer, scoring, thresholds
    )


def _run_remote(tmp_path: Path, *, mutate: Any = None) -> subprocess.CompletedProcess[str]:
    root, installed, config = _fixture(tmp_path)
    if mutate is not None:
        mutate(root)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 68068, 1'\n")
    nvidia.chmod(0o755)
    script = tmp_path / "remote.py"
    script.write_text(collector.REMOTE_CHECK)
    environment = {**os.environ, "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"]}
    del config
    return subprocess.run(
        [sys.executable, str(script), str(root), json.dumps(installed)],
        text=True, capture_output=True, env=environment, check=False,
    )


def test_actual_success_schema_closes_and_preserves_cr_logs(tmp_path: Path) -> None:
    completed = _run_remote(tmp_path)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["closure"]["verdict"] == "PASS_SOURCE_CAPACITY_PHYSICAL_CLOSURE"
    assert payload["closure"]["tensor_files_rehashed"] == 0
    assert payload["files"]["monitor.log"] == "monitor\r\n"


def test_real_measure_case_schema_and_hash_forms_pass_collector(tmp_path: Path) -> None:
    def mutate(root: Path) -> None:
        data = json.loads((root / "code-v1/cases-v1.json").read_text())
        measurement_path = root / "attempt-v1/run-v1/measurements.jsonl"
        rows = [json.loads(line) for line in measurement_path.read_text().splitlines()]
        rows[0] = _actual_producer_measurement(data["cases"][0], 999991)
        assert rows[0]["native_cached"]["target_ids_sha256"] != rows[0]["target_ids_sha256"]
        assert rows[0]["traces"]["native_full"]["raw"][0]["purpose"] == "native-full"
        _jsonl(measurement_path, rows)
        result_path = root / "attempt-v1/run-v1/result.json"
        result = json.loads(result_path.read_text())
        result["measurements"] = _bind(measurement_path)
        _write(result_path, result)
        work_path = root / "attempt-v1/run-v1/WORK-COMPLETE.json"
        work = json.loads(work_path.read_text())
        work["result"] = _bind(result_path)
        _write(work_path, work)

    completed = _run_remote(tmp_path, mutate=mutate)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("field", ["key_nrmse", "key_maximum_absolute_error_to_reference_rms"])
def test_roundtrip_arithmetic_mutation_fails(field: str, tmp_path: Path) -> None:
    def mutate(root: Path) -> None:
        path = root / "attempt-v1/run-v1/measurements.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["roundtrip"]["layers"][0][field] = 1e-6
        _jsonl(path, rows)
        result_path = root / "attempt-v1/run-v1/result.json"
        result = json.loads(result_path.read_text())
        result["measurements"] = _bind(path)
        _write(result_path, result)
        work_path = root / "attempt-v1/run-v1/WORK-COMPLETE.json"
        work = json.loads(work_path.read_text())
        work["result"] = _bind(result_path)
        _write(work_path, work)

    completed = _run_remote(tmp_path, mutate=mutate)
    assert completed.returncode != 0
    assert "roundtrip arithmetic changed" in completed.stderr


def test_foreign_gpu_owner_fails(tmp_path: Path) -> None:
    root, installed, _config = _fixture(tmp_path)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nprintf 'GPU-test, 68068, 1\\nGPU-test, 42, 1\\n'\n")
    nvidia.chmod(0o755)
    script = tmp_path / "remote.py"
    script.write_text(collector.REMOTE_CHECK)
    completed = subprocess.run(
        [sys.executable, str(script), str(root), json.dumps(installed)], text=True,
        capture_output=True, env={**os.environ, "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"]},
        check=False,
    )
    assert completed.returncode != 0
    assert "GPU owner closure changed" in completed.stderr
