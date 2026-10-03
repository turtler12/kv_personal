#!/usr/bin/env python3
"""Evaluation-only continuation of the interrupted diversity held-out run."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SCHEMA = "cross-family-long-context-diversity-heldout-recovery/v1"
SEED = 20261007
COMPLETED_ARMS = ("native", "split_native", "mapped")
REMAINING_ARMS = ("wrong_source", "wrong_native", "targetzero", "no_context", "sourcezero")
PARITY_ARMS = ("native", "mapped")
ALL_ARMS = COMPLETED_ARMS + REMAINING_ARMS
RESERVE_BYTES = 30 * 1024**3
JOURNAL_MAX_BYTES = 256 * 1024**2
HEADROOM_BYTES = 1024**3
PHASE_PEAK_BYTES = RESERVE_BYTES + JOURNAL_MAX_BYTES + HEADROOM_BYTES
EMPIRICAL_TRANSIENT_MARGIN_BYTES = 2_846_601_216
LAUNCH_MIN_FREE_BYTES = PHASE_PEAK_BYTES + EMPIRICAL_TRANSIENT_MARGIN_BYTES
CHILD_TIMEOUT_SECONDS = 21600
SUPERVISOR_TIMEOUT_SECONDS = 21900
DIRECT_BINDINGS = (
    "runner", "supervisor", "original_runner", "original_supervisor", "original_tests",
    "old_driver", "frozen_helper", "curriculum_data", "scorer", "cases", "case_manifest",
    "selected_checkpoint", "selection", "recovery_score", "recovery_completion_review",
    "data_preparer", "data_review", "plan", "recovery_plan", "original_protocol",
    "original_failed", "original_child_exit", "original_parent_failed", "original_parent_exit",
    "original_launch", "original_supervisor_exit", "original_process_release", "original_runtime",
    "original_combined_rows", "original_target_forwards", "original_source_forwards",
    "original_memory", "original_admissions", "original_completed_arms_review",
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding_path(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or not {"path", "bytes", "sha256"} <= set(binding):
        raise ValueError(f"{label} binding is invalid")
    path = Path(binding["path"])
    path = path if path.is_absolute() else ROOT / path
    if not path.is_file() or path.stat().st_size != binding["bytes"] or file_sha(path) != binding["sha256"]:
        raise ValueError(f"{label} binding changed")
    return path.resolve()


def file_binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": file_sha(path)}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def json_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _budget(protocol: dict[str, Any]) -> dict[str, int]:
    expected = {
        "reserve_bytes": RESERVE_BYTES, "journal_max_bytes": JOURNAL_MAX_BYTES,
        "concurrency_headroom_bytes": HEADROOM_BYTES, "phase_peak_bytes": PHASE_PEAK_BYTES,
    }
    if protocol.get("evaluation_storage_budget") != expected:
        raise ValueError("evaluation recovery storage guard changed")
    if (
        protocol.get("empirical_transient_margin_bytes") != EMPIRICAL_TRANSIENT_MARGIN_BYTES
        or protocol.get("launch_min_free_bytes") != LAUNCH_MIN_FREE_BYTES
    ):
        raise ValueError("launch-only transient margin changed")
    return expected


def _journal_bytes(output: Path) -> int:
    return sum(path.stat().st_size for path in output.rglob("*") if path.is_file())


def admit_resources(protocol: dict[str, Any], output: Path, *, free_bytes: int | None = None) -> dict[str, int]:
    budget = _budget(protocol)
    used = _journal_bytes(output) if output.exists() else 0
    free = shutil.disk_usage(output if output.exists() else output.parent).free if free_bytes is None else free_bytes
    if used > budget["journal_max_bytes"]:
        raise RuntimeError("recovery journals exceeded frozen allowance")
    if free + used < budget["phase_peak_bytes"]:
        raise RuntimeError(
            f"recovery disk admission failed: free={free}, committed={used}, required={budget['phase_peak_bytes']}"
        )
    return {"free_bytes": free, "committed_journal_bytes": used,
            "required_phase_peak_bytes": budget["phase_peak_bytes"]}


def admit_launch(protocol: dict[str, Any], output: Path, *, free_bytes: int | None = None) -> dict[str, int]:
    stage = admit_resources(protocol, output, free_bytes=free_bytes)
    if stage["free_bytes"] + stage["committed_journal_bytes"] < LAUNCH_MIN_FREE_BYTES:
        raise RuntimeError("recovery launch lacks the frozen empirical transient margin")
    return {**stage, "launch_min_free_bytes": LAUNCH_MIN_FREE_BYTES,
            "empirical_transient_margin_bytes": EMPIRICAL_TRANSIENT_MARGIN_BYTES}


def _validate_observed_runtime(protocol: dict[str, Any]) -> None:
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "numpy", "safetensors", "tokenizers")}
    observed = protocol.get("observed_runtime")
    if (
        not isinstance(observed, dict) or observed.get("python") != platform.python_version()
        or observed.get("packages") != packages
        or not isinstance(observed.get("cpu_observed_unix"), (int, float))
    ):
        raise ValueError("protocol observed runtime differs from this process")


def _expected_parity_ids(cases: Sequence[dict[str, Any]]) -> list[str]:
    bases: list[str] = []
    for case in cases:
        base = case["base_id"]
        if base not in bases:
            bases.append(base)
        if len(bases) == 2:
            break
    return [case["id"] for case in cases if case["base_id"] in bases]


def _semantic(original: ModuleType, raw: Iterable[dict[str, Any]], arm: str) -> list[dict[str, Any]]:
    return list(original._semantic_rows(raw, arm))


def _validate_reused(
    original: ModuleType, cases: list[dict[str, Any]], paths: dict[str, Path],
    raw_paths: dict[str, Path], done_paths: dict[str, Path], original_output: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    for arm in REMAINING_ARMS:
        if (original_output / f"{arm}-DONE.json").exists() or (original_output / f"raw-{arm}-rows.jsonl").exists():
            raise ValueError("original output contains an unreviewed remaining arm")
    target_all = read_jsonl(paths["original_target_forwards"])
    source_all = read_jsonl(paths["original_source_forwards"])
    combined = read_jsonl(paths["original_combined_rows"])
    target_segments = [row.get("arm") for index, row in enumerate(target_all)
                       if index == 0 or row.get("arm") != target_all[index - 1].get("arm")]
    if (
        target_segments != list(COMPLETED_ARMS)
        or any(row.get("arm") not in COMPLETED_ARMS for row in target_all)
        or len(source_all) != 768
        or any(row.get("arm") != "mapped" for row in source_all)
    ):
        raise ValueError("original forward journals contain foreign or reordered arms")
    reused: list[dict[str, Any]] = []
    raw_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in COMPLETED_ARMS:
        done = json.loads(done_paths[arm].read_text())
        if done != {"arm": arm, "rows": 768, "status": "done"}:
            raise ValueError(f"original {arm} completion changed")
        raw = read_jsonl(raw_paths[arm])
        targets = [row for row in target_all if row.get("arm") == arm]
        sources = [row for row in source_all if row.get("arm") == arm]
        original._validate_arm(cases, arm, arm, raw, targets, sources, [])
        semantic = _semantic(original, raw, arm)
        observed = [row for row in combined if row.get("arm") == arm]
        if semantic != observed:
            raise ValueError(f"original {arm} semantic rows changed")
        raw_by_arm[arm] = raw
        reused.extend(semantic)
    if len(combined) != 2304 or reused != combined:
        raise ValueError("original completed rows are not exactly three full arms")
    return reused, raw_by_arm


def _validate_parity(
    original: ModuleType, cases: list[dict[str, Any]], arm: str,
    raw: list[dict[str, Any]], target: list[dict[str, Any]], source: list[dict[str, Any]],
    old_raw: list[dict[str, Any]], old_target: list[dict[str, Any]], old_source: list[dict[str, Any]],
) -> None:
    ids = [case["id"] for case in cases]
    old_rows = {row["case"]: row for row in old_raw}
    if len(raw) != len(cases) or [row.get("case") for row in raw] != ids:
        raise ValueError(f"{arm} parity row coverage changed")
    for row in raw:
        old = old_rows[row["case"]]
        nll, old_nll = row.get("gold_first_token_nll"), old.get("gold_first_token_nll")
        if (
            row.get("generated_tokens") != old.get("generated_tokens")
            or row.get("terminated") is not old.get("terminated")
            or not isinstance(nll, (int, float)) or not isinstance(old_nll, (int, float))
            or not math.isfinite(nll) or not math.isfinite(old_nll)
            or abs(float(nll) - float(old_nll)) > 1e-6
        ):
            raise ValueError(f"{arm} parity output changed")
    fields = ("case_id", "batch_size", "input_tokens", "input_ids_sha256", "has_cache", "cache_length")
    def project(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [tuple(row.get(field) for field in fields) for row in rows]
    selected_target = [row for row in old_target if row.get("arm") == arm and row.get("case_id") in ids]
    selected_source = [row for row in old_source if row.get("arm") == arm and row.get("case_id") in ids]
    if project(target) != project(selected_target) or project(source) != project(selected_source):
        raise ValueError(f"{arm} parity forward journal changed")


def _validate_original_release(release: dict[str, Any], protocol: dict[str, Any]) -> None:
    owned = release.get("owned_pids")
    lock = release.get("canonical_lock", {})
    if (
        release.get("schema") != "cross-family-heldout-failed-process-release/v1"
        or release.get("exec_exit_code") != 1
        or release.get("original_run_status") != "failed"
        or release.get("new_job_launched") is not False
        or release.get("original_supervisor_released_flag") is not False
        or release.get("physical_owned_process_release_verified") is not True
        or not isinstance(owned, list) or len(owned) != 3
        or {row.get("pid") for row in owned} != {45497, 45501, 45530}
        or any(row.get("absent") is not True for row in owned)
        or lock.get("acquired_and_released_without_unlink") is not True
        or lock.get("device") != protocol.get("lock_device")
        or lock.get("inode") != protocol.get("lock_inode")
    ):
        raise ValueError("original failed process release is incomplete")


def _original_outputs(paths: dict[str, Path], protocol: dict[str, Any]) -> tuple[Path, Path]:
    parent = paths["original_parent_failed"].parent
    child = paths["original_failed"].parent
    declared = Path(protocol.get("original_output", ""))
    declared = declared if declared.is_absolute() else ROOT / declared
    if child != parent / "evaluation" or declared.resolve() != child.resolve():
        raise ValueError("original parent/child output relationship changed")
    return parent, child


def _expected_output(protocol: dict[str, Any], *, child_mode: bool) -> Path:
    expected = Path(protocol.get("output_root", ""))
    expected = expected if expected.is_absolute() else ROOT / expected
    return expected / "evaluation" if child_mode else expected


def _validate_output_path(protocol: dict[str, Any], output: Path, *, child_mode: bool) -> None:
    expected = _expected_output(protocol, child_mode=child_mode)
    if output.resolve() != expected.resolve():
        mode = "child evaluation" if child_mode else "parent"
        raise ValueError(f"recovery {mode} output differs from frozen output_root")


def _validate_conflict_patterns(protocol: dict[str, Any]) -> None:
    patterns = protocol.get("conflict_process_patterns")
    required = "evaluation-recovery-v1/run-v3.py --child"
    if not isinstance(patterns, list) or not any(required in row for row in patterns):
        raise ValueError("recovery conflict process patterns are incomplete")


def validate_protocol(
    protocol: dict[str, Any], output: Path, *, child_mode: bool = False,
    output_may_exist: bool = False,
) -> dict[str, Any]:
    if (
        protocol.get("schema") != SCHEMA or protocol.get("seed") != SEED
        or protocol.get("remaining_arms") != list(REMAINING_ARMS)
        or protocol.get("parity_arms") != list(PARITY_ARMS)
        or protocol.get("max_new_tokens") != 8 or protocol.get("memory_fraction") != 0.75
        or protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
        or protocol.get("supervisor_timeout_seconds") != SUPERVISOR_TIMEOUT_SECONDS
        or protocol.get("min_memory_free_percent") != 70
        or protocol.get("min_disk_free_bytes") != RESERVE_BYTES
        or protocol.get("expected_reused_rows") != 2304
        or protocol.get("expected_new_rows") != 3840
        or protocol.get("expected_total_rows") != 6144
        or protocol.get("parity_rows") != 16
        or any(protocol.get(field) is not False for field in
               ("quality_certified", "route_qualification", "training_performed", "reselection_performed"))
    ):
        raise ValueError("held-out recovery contract changed")
    _budget(protocol)
    _validate_observed_runtime(protocol)
    missing = [name for name in DIRECT_BINDINGS if name not in protocol]
    if missing:
        raise ValueError(f"missing recovery bindings: {missing}")
    paths = {name: binding_path(protocol[name], name) for name in DIRECT_BINDINGS}
    raw_map = protocol.get("original_raw_rows")
    done_map = protocol.get("original_arm_done")
    if not isinstance(raw_map, dict) or set(raw_map) != set(COMPLETED_ARMS):
        raise ValueError("original raw row bindings changed")
    if not isinstance(done_map, dict) or set(done_map) != set(COMPLETED_ARMS):
        raise ValueError("original arm completion bindings changed")
    raw_paths = {arm: binding_path(raw_map[arm], f"original raw {arm}") for arm in COMPLETED_ARMS}
    done_paths = {arm: binding_path(done_map[arm], f"original done {arm}") for arm in COMPLETED_ARMS}
    for index, binding in enumerate(protocol.get("preparation_files", [])):
        binding_path(binding, f"preparation {index}")
    for index, binding in enumerate(protocol.get("implementation_files", [])):
        binding_path(binding, f"implementation {index}")
    original = load_module("heldout_recovery_original", paths["original_runner"])
    original_protocol = json.loads(paths["original_protocol"].read_text())
    expected_paths = {
        "runner": Path(__file__).resolve(), "supervisor": HERE / "launch.py",
        "original_runner": HERE.parent / "run.py", "original_supervisor": HERE.parent / "launch.py",
        "original_tests": HERE.parent / "test_run.py", "recovery_plan": HERE / "PLAN.md",
        "original_protocol": HERE.parent / "protocol-v2.json",
    }
    if any(paths[name] != expected.resolve() for name, expected in expected_paths.items()):
        raise ValueError("recovery code, plan, or original protocol path changed")
    original_parent_output, original_child_output = _original_outputs(paths, protocol)
    original_validated = original.validate_protocol(
        original_protocol, original_parent_output, output_may_exist=True,
    )
    if protocol.get("models") != original_protocol.get("models"):
        raise ValueError("recovery model bindings differ from original")
    if protocol.get("implementation_files") != original_protocol.get("implementation_files"):
        raise ValueError("recovery implementation bindings differ from original")
    inherited = ("old_driver", "frozen_helper", "curriculum_data", "scorer", "cases", "case_manifest",
                 "selected_checkpoint", "selection", "recovery_score", "recovery_completion_review",
                 "data_preparer", "data_review", "plan")
    if any(protocol[name] != original_protocol[name] for name in inherited):
        raise ValueError("recovery inherited binding differs from original protocol")
    failure = json.loads(paths["original_failed"].read_text())
    admissions = read_jsonl(paths["original_admissions"])
    if (
        "held-out disk admission failed" not in str(failure.get("error"))
        or "admit_resources" not in str(failure.get("traceback"))
        or [row.get("stage") for row in admissions]
            != ["after-model-load", "before-native", "before-split_native", "before-mapped"]
        or json.loads(paths["original_child_exit"].read_text()) != {"exit_code": 1, "status": "failed"}
        or json.loads(paths["original_parent_exit"].read_text()) != {"exit_code": 1, "status": "failed"}
    ):
        raise ValueError("original failure is not the reviewed pre-wrong_source admission stop")
    supervisor = json.loads(paths["original_supervisor_exit"].read_text())
    release = json.loads(paths["original_process_release"].read_text())
    if (
        supervisor.get("exit_code") != 1 or supervisor.get("driver_exit_code") != 1
        or supervisor.get("process_release", {}).get("conflicts_after") != []
    ):
        raise ValueError("original failed process release is incomplete")
    _validate_original_release(release, protocol)
    review = json.loads(paths["original_completed_arms_review"].read_text())
    if (
        review.get("schema") != "cross-family-diversity-fresh-heldout-completed-arms-review/v1"
        or review.get("verdict") != "PASS_COMPLETED_ARMS_EXECUTION_WITH_PRESERVED_ADMISSION_FAILURE"
        or review.get("coverage", {}).get("completed_arms") != list(COMPLETED_ARMS)
        or review.get("coverage", {}).get("remaining_arms") != list(REMAINING_ARMS)
        or review.get("coverage", {}).get("combined_rows") != 2304
        or review.get("failure", {}).get("stage") != "before-wrong_source-resource-admission"
        or review.get("failure", {}).get("preserved") is not True
    ):
        raise ValueError("completed-arm review does not permit recovery")
    cases = original_validated["cases"]
    parity_ids = protocol.get("parity_case_ids")
    expected_parity = _expected_parity_ids(cases)
    if not isinstance(parity_ids, list) or parity_ids != expected_parity or len(expected_parity) != 8:
        raise ValueError("startup parity case IDs changed")
    reused, raw_by_arm = _validate_reused(
        original, cases, paths, raw_paths, done_paths, original_child_output,
    )
    _validate_output_path(protocol, output, child_mode=child_mode)
    _validate_conflict_patterns(protocol)
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive recovery output exists")
    return {"original": original, "original_protocol": original_protocol,
            "original_validated": original_validated, "paths": paths, "cases": cases,
            "parity_cases": [case for case in cases if case["id"] in set(parity_ids)],
            "reused": reused, "raw_by_arm": raw_by_arm,
            "original_target": read_jsonl(paths["original_target_forwards"]),
            "original_source": read_jsonl(paths["original_source_forwards"]),
            "raw_paths": raw_paths, "done_paths": done_paths}


def _run_arm(
    original: ModuleType, exp: Any, implementation: Any, data: ModuleType,
    cases: list[dict[str, Any]], external: str, output: Path, artifact_label: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]],
           list[dict[str, Any]], list[dict[str, Any]]]:
    internal = {"targetzero": "zero", "sourcezero": "mapped"}.get(external, external)
    tracker = original.CaseTracker(cases)
    exp.target_forward_lengths = tracker
    target: list[dict[str, Any]] = []
    source: list[dict[str, Any]] = []
    zero: list[dict[str, Any]] = []
    targetzero: list[dict[str, Any]] = []

    def target_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        batch, tokens = original._input_tokens(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {"arm": external, "case_id": tracker.case["id"], "batch_size": batch,
               "input_tokens": tokens, "input_ids_sha256": original._input_ids_sha(args, kwargs),
               "has_cache": cache is not None, "cache_length": original._cache_length(cache)}
        target.append(row)
        append_jsonl(output / "target-forwards.jsonl", row)

    def source_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        batch, tokens = original._input_tokens(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {"arm": external, "case_id": tracker.case["id"], "batch_size": batch,
               "input_tokens": tokens, "input_ids_sha256": original._input_ids_sha(args, kwargs),
               "has_cache": cache is not None, "cache_length": original._cache_length(cache)}
        source.append(row)
        append_jsonl(output / "source-forwards.jsonl", row)

    def mapper_hook(_module: Any, args: tuple[Any, ...]) -> None:
        if external == "sourcezero":
            row = {"arm": external, "case_id": tracker.case["id"],
                   "adapter_input_abs_max": float(args[0].detach().float().abs().max().cpu())}
            zero.append(row)
            append_jsonl(output / "sourcezero-pre-adapter.jsonl", row)

    handles = [exp.target.register_forward_pre_hook(target_hook, with_kwargs=True),
               exp.source.register_forward_pre_hook(source_hook, with_kwargs=True),
               exp.mapper.register_forward_pre_hook(mapper_hook)]
    context = data.source_zero_before_mapper(exp) if external == "sourcezero" else contextlib.nullcontext()
    original_cache_builder = implementation.cache_from_content

    def audited_cache_builder(content: Any, *args: Any, **kwargs: Any) -> Any:
        if external == "targetzero":
            row = {"arm": external, "case_id": tracker.case["id"],
                   "target_content_abs_max": float(content.detach().float().abs().max().cpu())}
            targetzero.append(row)
            append_jsonl(output / "targetzero-pre-cache.jsonl", row)
        return original_cache_builder(content, *args, **kwargs)

    implementation.cache_from_content = audited_cache_builder
    try:
        with context:
            exp.evaluate(cases, artifact_label, (internal,))
    finally:
        implementation.cache_from_content = original_cache_builder
        for handle in handles:
            handle.remove()
    raw = read_jsonl(output / f"{artifact_label}-rows.jsonl")
    return raw, target, source, zero, targetzero


def _revalidate_completion(protocol: dict[str, Any]) -> None:
    for name in DIRECT_BINDINGS:
        binding_path(protocol[name], f"completion {name}")
    for arm in COMPLETED_ARMS:
        binding_path(protocol["original_raw_rows"][arm], f"completion original raw {arm}")
        binding_path(protocol["original_arm_done"][arm], f"completion original done {arm}")
    for index, binding in enumerate(protocol["preparation_files"]):
        binding_path(binding, f"completion preparation {index}")
    for index, binding in enumerate(protocol["implementation_files"]):
        binding_path(binding, f"completion implementation {index}")
    for model_name, model in protocol["models"].items():
        binding_path(model["config"], f"completion {model_name} config")
        for index, binding in enumerate(model["tokenizer_files"]):
            binding_path(binding, f"completion {model_name} tokenizer {index}")


def evaluation_stage(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch
    import transformers

    torch.mps.set_per_process_memory_fraction(0.75)
    original = validated["original"]
    original_protocol = validated["original_protocol"]
    helper = load_module("heldout_recovery_helper", validated["paths"]["frozen_helper"])
    implementation = helper.load_archived_implementation(original_protocol)
    data = load_module("heldout_recovery_data", validated["paths"]["curriculum_data"])
    scorer = load_module("heldout_recovery_scorer", validated["paths"]["scorer"])
    protocol_path = validated["protocol_path"]
    protocol_before = file_sha(protocol_path)
    checkpoint = validated["paths"]["selected_checkpoint"]
    checkpoint_before = file_sha(checkpoint)
    exp = original._experiment(original_protocol, output, implementation)
    exp.load(checkpoint)
    if exp.mapper is None:
        raise ValueError("selected checkpoint has no mapper")
    for model in (exp.source, exp.target, exp.mapper):
        model.eval().requires_grad_(False)
    runtime = original._runtime_metadata(
        exp, original_protocol, validated["paths"]["original_protocol"],
        python_version=sys.version, torch_version=torch.__version__,
        transformers_version=transformers.__version__,
    )
    if runtime != json.loads(validated["paths"]["original_runtime"].read_text()):
        raise ValueError("recovery loaded runtime differs from original held-out process")
    recovery_runtime = {**runtime,
        "recovery_protocol_canonical_object_sha256": hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "recovery_protocol_file_sha256": protocol_before,
        "training_performed": False, "reselection_performed": False,
    }
    json_write(output / "runtime.json", recovery_runtime)
    parameters = [parameter for model in (exp.source, exp.target, exp.mapper) for parameter in model.parameters()]
    versions = [parameter._version for parameter in parameters]

    def admission(stage: str) -> None:
        append_jsonl(output / "resource-admissions.jsonl", {"stage": stage, **admit_resources(protocol, output)})

    def cleanup(label: str) -> None:
        torch.mps.synchronize()
        before = {"arm": label, "stage": "before-cleanup", "observed_not_peak": True,
                  "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
                  "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
                  "recommended_max_bytes": int(torch.mps.recommended_max_memory())}
        append_jsonl(output / "memory-observations.jsonl", before)
        gc.collect()
        torch.mps.empty_cache()
        torch.mps.synchronize()
        append_jsonl(output / "memory-observations.jsonl", {**before, "stage": "after-cleanup",
                     "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
                     "driver_allocated_bytes": int(torch.mps.driver_allocated_memory())})

    new_semantic: list[dict[str, Any]] = []
    new_sources: list[dict[str, Any]] = []
    admission("after-model-load")
    with torch.inference_mode():
        parity_results: dict[str, Any] = {}
        for arm in PARITY_ARMS:
            admission(f"before-parity-{arm}")
            raw, target, source, zero, targetzero = _run_arm(
                original, exp, implementation, data, validated["parity_cases"], arm,
                output, f"parity-{arm}",
            )
            if zero or targetzero:
                raise ValueError("unexpected physical control evidence in parity")
            _validate_parity(
                original, validated["parity_cases"], arm, raw, target, source,
                validated["raw_by_arm"][arm], validated["original_target"],
                validated["original_source"],
            )
            parity_results[arm] = {"rows": len(raw), "binding": file_binding(output / f"parity-{arm}-rows.jsonl")}
            cleanup(f"parity-{arm}")
        for arm in REMAINING_ARMS:
            admission(f"before-{arm}")
            raw, target, source, zero, targetzero = _run_arm(
                original, exp, implementation, data, validated["cases"], arm,
                output, f"raw-{arm}",
            )
            internal = {"targetzero": "zero", "sourcezero": "mapped"}.get(arm, arm)
            original._validate_arm(validated["cases"], arm, internal, raw, target, source, zero, targetzero)
            semantic = _semantic(original, raw, arm)
            for row in semantic:
                append_jsonl(output / "new-combined-rows.jsonl", row)
            json_write(output / f"{arm}-DONE.json", {"arm": arm, "rows": len(raw), "status": "done"})
            new_semantic.extend(semantic)
            new_sources.append({"arm": arm, "source": "recovery",
                                "raw": file_binding(output / f"raw-{arm}-rows.jsonl")})
            cleanup(arm)
    combined = validated["reused"] + new_semantic
    if len(validated["reused"]) != 2304 or len(new_semantic) != 3840 or len(combined) != 6144:
        raise ValueError("recovery row accounting changed")
    score = scorer.score_heldout(validated["cases"], combined)
    json_write(output / "heldout-score.json", score)
    reused_sources = [{"arm": arm, "source": "original",
                       "raw": protocol["original_raw_rows"][arm],
                       "done": protocol["original_arm_done"][arm]} for arm in COMPLETED_ARMS]
    json_write(output / "arm-sources.json", {
        "schema": "cross-family-diversity-heldout-recovery-sources/v1",
        "arms": reused_sources + new_sources, "parity": parity_results,
        "original_combined_rows": protocol["original_combined_rows"],
        "recovery_new_combined_rows": file_binding(output / "new-combined-rows.jsonl"),
        "reused_scored_rows": 2304, "new_scored_rows": 3840,
        "total_scored_rows": 6144, "parity_rows": 16,
    })
    if (
        [parameter._version for parameter in parameters] != versions
        or any(parameter.requires_grad or parameter.grad is not None for parameter in parameters)
    ):
        raise ValueError("recovery changed frozen model state")
    if original._runtime_metadata(
        exp, original_protocol, validated["paths"]["original_protocol"],
        python_version=sys.version, torch_version=torch.__version__,
        transformers_version=transformers.__version__,
    ) != runtime:
        raise ValueError("recovery runtime changed during controls")
    if file_sha(checkpoint) != checkpoint_before or file_sha(protocol_path) != protocol_before:
        raise ValueError("recovery checkpoint or protocol changed")
    _revalidate_completion(protocol)
    admission("end")
    return {"stage": "heldout-evaluation-recovery", "remaining_arms": list(REMAINING_ARMS),
            "reused_scored_rows": 2304, "new_scored_rows": 3840,
            "total_scored_rows": 6144, "parity_rows": 16,
            "training_performed": False, "reselection_performed": False,
            "checkpoint_written": False, "quality_certified": False,
            "route_qualification": False, "score": score}


def execute_stage(output: Path, operation: Callable[[], dict[str, Any]]) -> int:
    output.mkdir(parents=True, exist_ok=False)
    json_write(output / "RUN.json", {"stage": "heldout-evaluation-recovery", "pid": os.getpid()})
    try:
        result = operation()
        json_write(output / "DONE.json", result)
        json_write(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        json_write(output / "FAILED.json", {"stage": "heldout-evaluation-recovery",
                                             "error": repr(error), "traceback": traceback.format_exc()})
        json_write(output / "exit.json", {"status": "failed", "exit_code": 1})
        return 1


def _completed(path: Path) -> bool:
    try:
        exit_record = json.loads((path / "exit.json").read_text())
        done = json.loads((path / "DONE.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return exit_record == {"exit_code": 0, "status": "done"} and done.get("total_scored_rows") == 6144


def _admit_parent(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    disk = admit_launch(protocol, output)
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None or int(match.group(1)) < 70:
        raise RuntimeError("evaluation recovery memory admission failed")
    return {**disk, "memory_free_percent": int(match.group(1))}


def _reap(process: Any) -> None:
    try:
        process.terminate()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    try:
        process.wait(timeout=30)
        return
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
        pass
    try:
        process.kill()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    process.wait(timeout=30)


def orchestrate(protocol_path: Path, protocol: dict[str, Any], output: Path, lock_fd: int,
                popen: Callable[..., Any] = subprocess.Popen) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(output / "RUN.json", {"pid": os.getpid(), "stage": "heldout-evaluation-recovery"})
    child = output / "evaluation"
    try:
        json_write(output / "admission.json", _admit_parent(protocol, output))
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child",
                   "--protocol", str(protocol_path.resolve()), "--output", str(child),
                   "--lock-fd", str(lock_fd)]
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
        process = popen(command, cwd=ROOT, env=environment, pass_fds=(lock_fd,))
        try:
            code = process.wait(timeout=CHILD_TIMEOUT_SECONDS)
        except BaseException as error:
            _reap(process)
            raise RuntimeError("recovery child timeout or wait failure") from error
        if code != 0 or not _completed(child):
            raise RuntimeError(f"recovery child lacks durable completion: {code}")
        done = json.loads((child / "DONE.json").read_text())
        json_write(output / "DONE.json", done)
        json_write(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        json_write(output / "FAILED.json", {"error": repr(error), "traceback": traceback.format_exc()})
        json_write(output / "exit.json", {"status": "failed", "exit_code": 1})
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock-fd", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
    protocol = json.loads(args.protocol.read_text())
    validated = validate_protocol(
        protocol, args.output, child_mode=args.child, output_may_exist=args.child,
    )
    validated["protocol_path"] = args.protocol.resolve()
    if args.validate_only:
        print(json.dumps({"valid": True, "gpu_used": False, "remaining_arms": list(REMAINING_ARMS)}))
        return 0
    if args.lock_fd is None:
        raise ValueError("inherited canonical lock fd required")
    validated["original"]._validate_lock_fd(protocol, args.lock_fd)
    if args.run:
        return orchestrate(args.protocol, protocol, args.output, args.lock_fd)
    return execute_stage(args.output, lambda: evaluation_stage(protocol, validated, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
