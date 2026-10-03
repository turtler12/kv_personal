#!/usr/bin/env python3
"""Evaluation-only recovery for the interrupted factual-diversity development run."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SCHEMA = "cross-family-long-context-diversity-evaluation-recovery/v1"
ORIGINAL_SCHEMA = "cross-family-long-context-diversity-training/v1"
SEED = 20261005
SELECTED_STEP = 256
MEMORY_FRACTION = 0.75
MIN_MEMORY_FREE_PERCENT = 70
CHILD_TIMEOUT_SECONDS = 21600
RESERVE_BYTES = 30 * 1024**3
JOURNAL_MAX_BYTES = 256 * 1024**2
HEADROOM_BYTES = 1024**3
PHASE_PEAK_BYTES = RESERVE_BYTES + JOURNAL_MAX_BYTES + HEADROOM_BYTES
COMPLETED_LABELS = (
    "selection-step-00000-mapped", "selection-step-00128-mapped",
    "selection-step-00256-mapped", "selection-step-00384-mapped",
    "selection-step-00512-mapped", "reference-native", "reference-split_native",
    "reference-wrong_native", "reference-targetzero",
)
REMAINING_LABEL_ARMS = (
    ("reference-no_context", "no_context"),
    ("baseline-wrong_source", "wrong_source"),
    ("baseline-sourcezero", "sourcezero"),
    ("selected-wrong_source", "wrong_source"),
    ("selected-sourcezero", "sourcezero"),
)
RECOVERY_PLAN = (
    ("reference-no_context", "no_context", "selected"),
    ("baseline-wrong_source", "wrong_source", "v8"),
    ("baseline-sourcezero", "sourcezero", "v8"),
    ("selected-wrong_source", "wrong_source", "selected"),
    ("selected-sourcezero", "sourcezero", "selected"),
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def direct_binding(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or not {"path", "bytes", "sha256"} <= set(binding):
        raise ValueError(f"{label} binding incomplete")
    path = Path(binding["path"])
    path = path if path.is_absolute() else ROOT / path
    if (not path.is_file() or path.stat().st_size != binding["bytes"]
            or file_sha(path) != binding["sha256"]):
        raise ValueError(f"{label} binding changed")
    return path.resolve()


def file_binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": file_sha(path)}


def load_module(name: str, path: Path) -> ModuleType:
    import importlib.util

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


def _measurement_arm(label: str) -> str:
    if label.startswith("selection-step-"):
        return "mapped"
    return label.split("-", 1)[1]


def _budget(protocol: dict[str, Any]) -> dict[str, int]:
    expected = {
        "reserve_bytes": RESERVE_BYTES, "journal_max_bytes": JOURNAL_MAX_BYTES,
        "concurrency_headroom_bytes": HEADROOM_BYTES, "phase_peak_bytes": PHASE_PEAK_BYTES,
    }
    if protocol.get("evaluation_storage_budget") != expected:
        raise ValueError("evaluation-only storage budget changed")
    return expected


def _journal_bytes(output: Path) -> int:
    return sum(path.stat().st_size for path in output.rglob("*") if path.is_file())


def admit_resources(
    protocol: dict[str, Any], output: Path, *, free_bytes: int | None = None,
) -> dict[str, int]:
    budget = _budget(protocol)
    used = _journal_bytes(output) if output.exists() else 0
    free = shutil.disk_usage(output if output.exists() else output.parent).free if free_bytes is None else free_bytes
    if used > budget["journal_max_bytes"]:
        raise RuntimeError("evaluation journals exceeded frozen allowance")
    if free + used < budget["phase_peak_bytes"]:
        raise RuntimeError(
            f"evaluation disk admission failed: free={free}, committed={used}, "
            f"required={budget['phase_peak_bytes']}"
        )
    return {"free_bytes": free, "committed_journal_bytes": used,
            "required_phase_peak_bytes": budget["phase_peak_bytes"]}


def validate_native_parity(
    scorer: Any, cases: list[dict[str, Any]], label: str,
    measurement: dict[str, Any], original_native: dict[str, Any],
) -> None:
    ids = [case["id"] for case in cases]
    rows = measurement.get("rows")
    target = measurement.get("target_forwards")
    if (
        not isinstance(rows, list) or len(rows) != len(cases)
        or [row.get("case") for row in rows] != ids
        or measurement.get("source_forwards") != []
        or measurement.get("sourcezero_pre_mapper") != []
        or measurement.get("targetzero_pre_cache") != []
        or not isinstance(target, list)
    ):
        raise ValueError("native startup parity evidence is incomplete")
    old_by_id = {row["case"]: row for row in original_native["rows"]}
    hooks_by_id: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in ids}
    for hook in target:
        case_id = hook.get("case_id")
        if case_id not in hooks_by_id or hook.get("measurement") != label or hook.get("arm") != "native":
            raise ValueError("native startup parity target journal identity changed")
        hooks_by_id[case_id].append(hook)
    for case, row in zip(cases, rows, strict=True):
        if row.get("measurement") != label:
            raise ValueError("native startup parity row provenance changed")
        scorer._validate_row(row, case, "native")
        old = old_by_id[case["id"]]
        if (
            row["generated_tokens"] != old["generated_tokens"]
            or row["terminated"] is not old["terminated"]
            or abs(row["gold_first_token_nll"] - old["gold_first_token_nll"]) > 1e-6
        ):
            raise ValueError("native startup parity differs from original execution")
        hooks = hooks_by_id[case["id"]]
        lengths = row["target_forward_lengths"]
        if (
            not hooks or [hook.get("input_tokens") for hook in hooks] != lengths
            or hooks[0].get("batch_size") != 1 or hooks[0].get("has_cache") is not False
            or hooks[0].get("cache_length") is not None
            or hooks[0].get("input_ids_sha256") != case["target_full_ids_sha256"]
        ):
            raise ValueError("native startup parity prompt geometry changed")
        forwarded = row["generated_tokens"] if row["terminated"] else row["generated_tokens"][:-1]
        decode = hooks[1:]
        if len(decode) != len(forwarded):
            raise ValueError("native startup parity decode count changed")
        cache_base = case["target_prefix_tokens"] + case["target_suffix_tokens"]
        for offset, (hook, token) in enumerate(zip(decode, forwarded, strict=True)):
            if (
                hook.get("batch_size") != 1 or hook.get("input_tokens") != 1
                or hook.get("has_cache") is not True
                or hook.get("cache_length") != cache_base + offset
                or hook.get("input_ids_sha256") != scorer._ids_digest([token])
            ):
                raise ValueError("native startup parity decode geometry changed")


def validate_runtime_provenance(runtime: dict[str, Any]) -> None:
    if (
        runtime.get("alignment") != "overlap"
        or runtime.get("source") != {
            "attention": "sdpa", "device": "mps:0", "dtype": "torch.bfloat16",
            "model_type": "llama", "requires_grad": False, "training": False,
        }
        or runtime.get("target") != {
            "attention": "eager", "device": "mps:0", "dtype": "torch.float16",
            "model_type": "qwen3", "requires_grad": False, "training": False,
        }
        or runtime.get("mapper") != {
            "dtype": "torch.float32", "normalization": False, "rank": 64,
        }
        or not isinstance(runtime.get("runtime"), dict)
    ):
        raise ValueError("original runtime/model provenance changed")


def verify_frozen_files(expected: dict[Path, str]) -> None:
    if any(file_sha(path) != digest for path, digest in expected.items()):
        raise ValueError("frozen evaluation checkpoint changed")


def protocol_provenance(protocol: dict[str, Any], protocol_path: Path) -> dict[str, str]:
    canonical = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "recovery_protocol_canonical_object_sha256": canonical,
        "recovery_protocol_file_sha256": file_sha(protocol_path),
    }


def revalidate_completion_bindings(protocol: dict[str, Any]) -> None:
    direct_names = (
        "runner", "supervisor", "original_runner", "scorer", "old_driver",
        "frozen_helper", "curriculum_data", "plan", "recovery_contract",
        "original_protocol", "original_failed", "original_runtime",
        "original_selection", "original_candidates", "dev_cases", "data_manifest",
        "data_review", "v8_checkpoint", "selected_checkpoint",
    )
    for name in direct_names:
        direct_binding(protocol[name], f"completion {name}")
    for label in COMPLETED_LABELS:
        direct_binding(
            protocol["original_measurements"][label],
            f"completion original measurement {label}",
        )
    for index, binding in enumerate(protocol["preparation_files"]):
        direct_binding(binding, f"completion preparation {index}")
    for index, binding in enumerate(protocol["implementation_files"]):
        direct_binding(binding, f"completion implementation {index}")
    for model_name, model in protocol["models"].items():
        direct_binding(model["config"], f"completion {model_name} config")
        for index, binding in enumerate(model["tokenizer_files"]):
            direct_binding(binding, f"completion {model_name} tokenizer {index}")


def score_combined(
    scorer: Any, dev: list[dict[str, Any]], measurements: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = tuple(scorer.measurement_labels())
    if set(measurements) != set(labels):
        raise ValueError("combined development measurements are incomplete")
    ordered = {label: measurements[label] for label in labels}
    reuse = scorer.expected_reuse(SELECTED_STEP)
    score = scorer.score_development(
        dev, ordered, selected_step=SELECTED_STEP, reuse=reuse,
    )
    return reuse, score


def validate_protocol(
    protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False,
) -> dict[str, Any]:
    if (
        protocol.get("schema") != SCHEMA or protocol.get("seed") != SEED
        or protocol.get("development_only") is not True
        or protocol.get("quality_certified") is not False
        or protocol.get("route_qualification") is not False
        or protocol.get("training_performed") is not False
        or protocol.get("reselection_performed") is not False
        or protocol.get("memory_fraction") != MEMORY_FRACTION
        or protocol.get("min_memory_free_percent") != MIN_MEMORY_FREE_PERCENT
        or protocol.get("min_disk_free_bytes") != RESERVE_BYTES
        or protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
        or protocol.get("parity_nll_abs_tolerance") != 1e-6
        or protocol.get("remaining_labels") != [label for label, _ in REMAINING_LABEL_ARMS]
    ):
        raise ValueError("evaluation recovery contract changed")
    _budget(protocol)
    required = {
        "runner", "supervisor", "original_runner", "scorer", "old_driver",
        "frozen_helper", "curriculum_data", "plan", "recovery_contract",
        "original_protocol", "original_failed", "original_runtime",
        "original_selection", "original_candidates", "dev_cases", "data_manifest",
        "data_review", "v8_checkpoint", "selected_checkpoint",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise ValueError(f"missing recovery bindings: {missing}")
    paths = {name: direct_binding(protocol[name], name) for name in required}
    preparations = protocol.get("preparation_files")
    if not isinstance(preparations, list) or not preparations:
        raise ValueError("recovery preparation bindings missing")
    for index, binding in enumerate(preparations):
        direct_binding(binding, f"preparation {index}")
    expected_paths = {
        "runner": Path(__file__).resolve(), "supervisor": HERE / "launch.py",
        "original_runner": HERE.parent / "run.py", "scorer": HERE.parent / "score_development.py",
        "recovery_contract": HERE / "EXECUTION-CONTRACT.md",
        "original_protocol": HERE.parent / "protocol-v1.json",
        "original_failed": HERE.parent / "mps-v1/training/FAILED.json",
        "original_runtime": HERE.parent / "mps-v1/training/runtime.json",
        "original_selection": HERE.parent / "mps-v1/training/selection-frozen.json",
        "original_candidates": HERE.parent / "mps-v1/training/selection-candidates.json",
    }
    for name, expected in expected_paths.items():
        if paths[name] != expected.resolve():
            raise ValueError(f"{name} path changed")
    original = load_module("diversity_recovery_original_runner", paths["original_runner"])
    scorer = load_module("diversity_recovery_scorer", paths["scorer"])
    original_protocol = json.loads(paths["original_protocol"].read_text())
    if original_protocol.get("schema") != ORIGINAL_SCHEMA:
        raise ValueError("original protocol schema changed")
    if protocol.get("models") != original_protocol.get("models"):
        raise ValueError("model bindings differ from original execution")
    if protocol.get("implementation_files") != original_protocol.get("implementation_files"):
        raise ValueError("implementation bindings differ from original execution")
    for name in (
        "old_driver", "frozen_helper", "curriculum_data", "plan", "dev_cases",
        "data_manifest", "data_review", "v8_checkpoint",
    ):
        if protocol[name] != original_protocol[name]:
            raise ValueError(f"{name} differs from original protocol")
    original_output = Path(protocol.get("original_output", ""))
    original_output = original_output if original_output.is_absolute() else ROOT / original_output
    if original_output != paths["original_failed"].parent:
        raise ValueError("original output binding changed")
    original_validated = original.validate_protocol(
        original_protocol, original_output, output_may_exist=True,
    )
    if paths["dev_cases"] != original_validated["paths"]["dev_cases"]:
        raise ValueError("development cases differ from original execution")
    failure = json.loads(paths["original_failed"].read_text())
    if "training disk admission failed" not in str(failure.get("error")):
        raise ValueError("original failure is not the reviewed admission stop")
    original_runtime = json.loads(paths["original_runtime"].read_text())
    validate_runtime_provenance(original_runtime)
    selection = json.loads(paths["original_selection"].read_text())
    candidates = json.loads(paths["original_candidates"].read_text())
    if (
        selection.get("step") != SELECTED_STEP
        or selection.get("sha256") != protocol["selected_checkpoint"]["sha256"]
        or Path(selection.get("path", "")).resolve() != paths["selected_checkpoint"]
        or original.select_candidate(candidates)["step"] != SELECTED_STEP
        or paths["v8_checkpoint"] != original_validated["checkpoint"]
    ):
        raise ValueError("frozen selection/checkpoint changed")
    original_measurements = protocol.get("original_measurements")
    if not isinstance(original_measurements, dict) or set(original_measurements) != set(COMPLETED_LABELS):
        raise ValueError("original measurement binding map changed")
    dev = original_validated["dev"]
    indexed = scorer._validate_cases(dev)
    parity_ids = protocol.get("parity_case_ids")
    first_base = dev[0]["base_id"]
    expected_parity = [
        case["id"] for case in dev
        if case["base_id"] == first_base
        and case["evaluation_query_index"] in (0, 7)
    ]
    if (
        not isinstance(parity_ids, list) or parity_ids != expected_parity or len(expected_parity) != 8
        or {indexed[case_id]["bucket"] for case_id in parity_ids} != {90, 256, 512, 1024}
    ):
        raise ValueError("startup parity case IDs changed")
    measurements: dict[str, dict[str, Any]] = {}
    for label in COMPLETED_LABELS:
        path = direct_binding(original_measurements[label], f"original measurement {label}")
        if path.parent != original_output or path.name != f"measurement-{label}.json":
            raise ValueError("original measurement path changed")
        measurement = json.loads(path.read_text())
        scorer._validate_evidence(dev, indexed, label, _measurement_arm(label), measurement)
        measurements[label] = measurement
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive recovery output exists")
    return {
        "original": original, "scorer": scorer, "original_protocol": original_protocol,
        "original_validated": original_validated, "paths": paths, "dev": dev,
        "development_index": indexed, "selection": selection,
        "measurements": measurements, "parity_cases": [indexed[case_id] for case_id in parity_ids],
        "original_runtime": original_runtime,
    }


def evaluation_stage(
    protocol: dict[str, Any], validated: dict[str, Any], output: Path,
) -> dict[str, Any]:
    import torch
    import transformers

    torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
    original = validated["original"]
    original_protocol = validated["original_protocol"]
    probe = validated["original_validated"]["probe"]
    helper = probe.load_helper(probe._binding(original_protocol["frozen_helper"], "helper"))
    implementation = helper.load_archived_implementation(original_protocol)
    exp = original._experiment(original_protocol, output, implementation)
    selected = validated["paths"]["selected_checkpoint"]
    v8 = validated["paths"]["v8_checkpoint"]
    selected_before, v8_before = file_sha(selected), file_sha(v8)
    protocol_path = validated["protocol_path"]
    protocol_file_before = file_sha(protocol_path)
    if (
        selected_before != protocol["selected_checkpoint"]["sha256"]
        or v8_before != protocol["v8_checkpoint"]["sha256"]
    ):
        raise ValueError("checkpoint changed between validation and model load")
    exp.load(selected)
    if exp.mapper is None:
        raise ValueError("selected checkpoint has no mapper")
    base_parameters = [parameter for model in (exp.source, exp.target) for parameter in model.parameters()]
    if any(parameter.requires_grad or parameter.grad is not None for parameter in base_parameters):
        raise ValueError("base models are not frozen")
    base_versions = [parameter._version for parameter in base_parameters]
    runtime = original.runtime_metadata(
        exp, original_protocol, python_version=sys.version, torch_version=torch.__version__,
        transformers_version=transformers.__version__,
    )
    for field in ("runtime", "source", "target", "mapper", "alignment"):
        if runtime.get(field) != validated["original_runtime"].get(field):
            raise ValueError("recovery runtime differs from original process")
    runtime.update({
        **protocol_provenance(protocol, protocol_path),
        "training_performed": False, "reselection_performed": False,
        "selected_step": SELECTED_STEP,
    })
    json_write(output / "runtime.json", runtime)
    dev = validated["dev"]
    data = validated["original_validated"]["data_module"]
    scorer = validated["scorer"]
    state: dict[str, Any] = {
        "recording": False, "scorer": scorer,
        "development_index": validated["development_index"],
    }
    memory_context: dict[str, Any] = {"measurement": None}

    def observe(event: str) -> None:
        torch.mps.synchronize()
        append_jsonl(output / "memory-events.jsonl", {
            "measurement": memory_context["measurement"], "event": event,
            "observed_unix": time.time(),
            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
            "memory_fraction": MEMORY_FRACTION, "sample_not_hardware_peak": True,
        })

    def cleanup(label: str) -> None:
        observe(label + ":before-cleanup")
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        observe(label + ":after-cleanup")

    def admission() -> None:
        record = admit_resources(protocol, output)
        append_jsonl(output / "resource-admissions.jsonl", {
            "measurement": memory_context["measurement"], **record,
        })

    def target_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not state.get("recording"):
            return
        ids = original._input_ids(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {
            "measurement": state["measurement"], "arm": state["arm"],
            "case_id": state["tracker"].case["id"], "batch_size": int(ids.shape[0]),
            "input_tokens": int(ids.shape[-1]), "input_ids_sha256": original._ids_sha(ids),
            "has_cache": cache is not None, "cache_length": original._cache_length(cache),
        }
        state["target_forwards"].append(row)
        append_jsonl(output / "target-forwards.jsonl", row)

    def source_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not state.get("recording"):
            return
        ids = original._input_ids(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {
            "measurement": state["measurement"], "arm": state["arm"],
            "case_id": state["tracker"].case["id"], "batch_size": int(ids.shape[0]),
            "input_tokens": int(ids.shape[-1]), "input_ids_sha256": original._ids_sha(ids),
            "has_cache": cache is not None, "cache_length": original._cache_length(cache),
        }
        state["source_forwards"].append(row)
        append_jsonl(output / "source-forwards.jsonl", row)

    def mapper_hook(_module: Any, args: tuple[Any, ...]) -> None:
        if not state.get("recording") or state.get("arm") != "sourcezero":
            return
        row = {
            "measurement": state["measurement"], "arm": "sourcezero",
            "case_id": state["tracker"].case["id"],
            "adapter_input_abs_max": float(args[0].detach().float().abs().max().cpu()),
        }
        state["sourcezero_pre_mapper"].append(row)
        append_jsonl(output / "sourcezero-pre-mapper.jsonl", row)

    handles = [
        exp.target.register_forward_pre_hook(target_hook, with_kwargs=True),
        exp.source.register_forward_pre_hook(source_hook, with_kwargs=True),
        exp.mapper.register_forward_pre_hook(mapper_hook),
    ]

    def load_checkpoint(path: Path) -> None:
        exp.load(path)
        if exp.mapper is None:
            raise ValueError("evaluation checkpoint has no mapper")
        handles.append(exp.mapper.register_forward_pre_hook(mapper_hook))

    measurements = dict(validated["measurements"])

    def measure(label: str, arm: str) -> None:
        memory_context["measurement"] = label
        state["recording"] = True
        try:
            measurement, _summary = original.evaluate_measurement(
                exp, dev, label, arm, implementation, data, state, output, cleanup, admission,
            )
        finally:
            state["recording"] = False
        measurements[label] = measurement

    try:
        admission()
        parity_label = "runtime-parity-native"
        parity_cases = validated["parity_cases"]
        old_native = measurements["reference-native"]
        parity_validator = SimpleNamespace(_validate_evidence=lambda cases, _indexed, label, _arm, evidence: (
            validate_native_parity(scorer, cases, label, evidence, old_native)
        ))
        state.update(
            scorer=parity_validator,
            development_index={case["id"]: case for case in parity_cases},
        )
        memory_context["measurement"] = parity_label
        state["recording"] = True
        try:
            original.evaluate_measurement(
                exp, parity_cases, parity_label, "native", implementation, data, state,
                output, cleanup, admission,
            )
        finally:
            state["recording"] = False
        state.update(scorer=scorer, development_index=validated["development_index"])
        current_checkpoint = "selected"
        for label, arm, checkpoint_role in RECOVERY_PLAN:
            if checkpoint_role != current_checkpoint:
                load_checkpoint(v8 if checkpoint_role == "v8" else selected)
                current_checkpoint = checkpoint_role
            measure(label, arm)
        for label, _arm in REMAINING_LABEL_ARMS:
            measurements[label] = json.loads((output / f"measurement-{label}.json").read_text())
        reuse, score = score_combined(scorer, dev, measurements)
        json_write(output / "measurement-reuse.json", reuse)
        sources = []
        for label in scorer.measurement_labels():
            if label in COMPLETED_LABELS:
                binding = protocol["original_measurements"][label]
                source = "original"
            else:
                binding = file_binding(output / f"measurement-{label}.json")
                source = "recovery"
            sources.append({"label": label, "source": source, "binding": binding})
        json_write(output / "measurement-sources.json", {
            "schema": "cross-family-diversity-measurement-sources/v1",
            "measurements": sources,
            "parity_diagnostic": {
                "label": parity_label, "scored": False,
                "binding": file_binding(output / f"measurement-{parity_label}.json"),
            },
            "reused_scored_rows": 9216, "new_scored_rows": 5120,
            "total_scored_rows": 14336, "parity_rows": 8,
        })
        json_write(output / "development-score.json", score)
        if (
            [parameter._version for parameter in base_parameters] != base_versions
            or any(parameter.requires_grad or parameter.grad is not None for parameter in base_parameters)
        ):
            raise ValueError("frozen base models changed during recovery")
        verify_frozen_files({selected: selected_before, v8: v8_before})
        if file_sha(protocol_path) != protocol_file_before:
            raise ValueError("recovery protocol file changed during execution")
        revalidate_completion_bindings(protocol)
        admission()
        return {
            "stage": "evaluation-recovery", "remaining_measurements": 5,
            "unique_development_rows": 14336, "selected_step": SELECTED_STEP,
            "training_performed": False, "reselection_performed": False,
            "captures_loaded": False, "checkpoints_written": 0,
            "parity_rows": 8, "reused_scored_rows": 9216,
            "new_scored_rows": 5120, "total_scored_rows": 14336,
            "physical_rows_produced_in_recovery": 5128,
            "development_only": True, "quality_certified": False,
        }
    finally:
        for handle in handles:
            handle.remove()


def execute_stage(output: Path, operation: Callable[[], dict[str, Any]]) -> int:
    output.mkdir(parents=True, exist_ok=False)
    json_write(output / "RUN.json", {"stage": "evaluation-recovery", "pid": os.getpid()})
    try:
        result = operation()
        json_write(output / "DONE.json", result)
        json_write(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        json_write(output / "FAILED.json", {"stage": "evaluation-recovery",
                                             "error": repr(error),
                                             "traceback": traceback.format_exc()})
        json_write(output / "exit.json", {"status": "failed", "exit_code": 1})
        return 1


def _completed(path: Path) -> bool:
    try:
        record = json.loads((path / "exit.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (path / "DONE.json").is_file() and record == {"exit_code": 0, "status": "done"}


def _admit_parent(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    disk = admit_resources(protocol, output)
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None or int(match.group(1)) < MIN_MEMORY_FREE_PERCENT:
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


def orchestrate(
    protocol_path: Path, protocol: dict[str, Any], output: Path, lock_fd: int,
    popen: Callable[..., Any] = subprocess.Popen,
) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(output / "RUN.json", {"pid": os.getpid(), "stage": "evaluation-recovery"})
    child = output / "evaluation"
    try:
        json_write(output / "admission.json", _admit_parent(protocol, output))
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child",
                   "--protocol", str(protocol_path.resolve()), "--output", str(child),
                   "--lock-fd", str(lock_fd)]
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                           USE_TF="0", USE_FLAX="0")
        process = popen(command, cwd=ROOT, env=environment, pass_fds=(lock_fd,))
        try:
            code = process.wait(timeout=CHILD_TIMEOUT_SECONDS)
        except BaseException as error:
            _reap(process)
            raise RuntimeError("evaluation child timeout or wait failure") from error
        if code != 0 or not _completed(child):
            raise RuntimeError(f"evaluation child lacks durable completion: {code}")
        done = json.loads((child / "DONE.json").read_text())
        json_write(output / "DONE.json", done)
        json_write(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        json_write(output / "FAILED.json", {"error": repr(error),
                                             "traceback": traceback.format_exc()})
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
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      USE_TF="0", USE_FLAX="0")
    protocol = json.loads(args.protocol.read_text())
    validated = validate_protocol(protocol, args.output, output_may_exist=args.child)
    validated["protocol_path"] = args.protocol.resolve()
    if args.validate_only:
        print(json.dumps({"valid": True, "gpu_used": False, "remaining_measurements": 5}))
        return 0
    if args.lock_fd is None:
        raise ValueError("inherited canonical lock fd required")
    validated["original_validated"]["probe"]._validated_lock_fd(protocol, args.lock_fd)
    if args.run:
        return orchestrate(args.protocol, protocol, args.output, args.lock_fd)
    return execute_stage(args.output, lambda: evaluation_stage(protocol, validated, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
