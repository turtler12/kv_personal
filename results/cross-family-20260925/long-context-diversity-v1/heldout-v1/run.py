#!/usr/bin/env python3
"""Frozen held-out evaluation driver for the selected diversity checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Iterable, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCHEMA = "cross-family-long-context-diversity-heldout/v1"
ARMS = ("native", "split_native", "mapped", "wrong_source", "wrong_native",
        "targetzero", "no_context", "sourcezero")
BUCKETS = (90, 256, 512, 1024)
CHECKPOINT_SHA = "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"
CHECKPOINT_BYTES = 331969187
COMPLETION_SHA = "4f5a29623c0d9351308e33994acae03fa770bc71d8a42a4e22b4e4b411682bdf"
SCORER_SHA = "3b78bc020ddfc108c93e127e2efb1f58440ec3aff7ecbad52b0191ad432b25b2"
RESERVE_BYTES = 30 * 1024**3
JOURNAL_MAX_BYTES = 256 * 1024**2
HEADROOM_BYTES = 1024**3
PHASE_PEAK_BYTES = RESERVE_BYTES + JOURNAL_MAX_BYTES + HEADROOM_BYTES
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
CANONICAL_LOCK = Path("results/cache-alignment-optimization-20260928/.mps-benchmark.lock")
BINDINGS = (
    "runner", "supervisor", "old_driver", "frozen_helper", "curriculum_data",
    "scorer", "cases", "case_manifest", "selected_checkpoint", "selection",
    "recovery_protocol", "recovery_score", "recovery_completion_review",
    "recovery_parent_done", "recovery_child_done",
    "recovery_parent_exit", "recovery_child_exit", "recovery_supervisor_exit",
    "recovery_process_release", "plan", "data_preparer", "data_review",
)
TIMING_FIELDS = {"ttft_ms", "total_ms", "prepare_ms"}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name}: {path}")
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


def write_json(path: Path, value: Any) -> None:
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


def _bound(old: ModuleType, binding: Any, label: str) -> Path:
    return old._binding(binding, label)


def _validate_model(old: ModuleType, model: Any, label: str) -> dict[str, Any]:
    if not isinstance(model, dict) or not isinstance(model.get("path"), str):
        raise ValueError(f"{label} model binding is invalid")
    root = Path(model["path"])
    if not root.is_dir():
        raise ValueError(f"{label} model directory is missing")
    files = model.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{label} complete model inventory is required")
    bound = {_bound(old, item, f"{label} model file {index}") for index, item in enumerate(files)}
    actual = {path for path in root.rglob("*") if path.is_file()}
    if bound != actual:
        raise ValueError(f"{label} model inventory differs from local directory")
    config = _bound(old, model.get("config"), f"{label} config")
    tokenizers = model.get("tokenizer_files")
    if not isinstance(tokenizers, list) or not tokenizers:
        raise ValueError(f"{label} tokenizer inventory is missing")
    required = {config, *(_bound(old, item, f"{label} tokenizer") for item in tokenizers)}
    if not required <= bound or any(path.parent != root and root not in path.parents for path in required):
        raise ValueError(f"{label} config/tokenizers are outside the complete inventory")
    return {**model, "config_path": config}


def _config_geometry(model: dict[str, Any]) -> tuple[int, int]:
    config = json.loads(model["config_path"].read_text())
    layers = int(config["num_hidden_layers"])
    head_dim = int(config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]))
    width = 2 * int(config["num_key_value_heads"]) * head_dim
    return layers, width


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file_binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _verify_binding_local(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or not isinstance(binding.get("path"), str):
        raise ValueError(f"{label} binding is invalid")
    path = Path(binding["path"])
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file() or path.stat().st_size != binding.get("bytes"):
        raise ValueError(f"{label} binding bytes changed")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != binding.get("sha256"):
        raise ValueError(f"{label} binding SHA changed")
    return path.resolve()


def _load_bound_module(name: str, binding: Any, label: str) -> ModuleType:
    return load_module(name, _verify_binding_local(binding, label))


def _validate_observed_runtime(protocol: dict[str, Any]) -> None:
    expected_packages = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "numpy", "safetensors", "tokenizers")
    }
    observed = protocol.get("observed_runtime")
    if (
        not isinstance(observed, dict)
        or observed.get("python") != platform.python_version()
        or observed.get("packages") != expected_packages
        or not isinstance(observed.get("cpu_observed_unix"), (int, float))
    ):
        raise ValueError("protocol observed runtime differs from this process")


def _budget(protocol: dict[str, Any]) -> dict[str, int]:
    expected = {
        "reserve_bytes": RESERVE_BYTES, "journal_max_bytes": JOURNAL_MAX_BYTES,
        "concurrency_headroom_bytes": HEADROOM_BYTES, "phase_peak_bytes": PHASE_PEAK_BYTES,
    }
    if protocol.get("evaluation_storage_budget") != expected:
        raise ValueError("held-out prospective storage budget changed")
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
        raise RuntimeError("held-out journals exceeded frozen allowance")
    if free + used < budget["phase_peak_bytes"]:
        raise RuntimeError(
            f"held-out disk admission failed: free={free}, committed={used}, "
            f"required={budget['phase_peak_bytes']}"
        )
    return {"free_bytes": free, "committed_journal_bytes": used,
            "required_phase_peak_bytes": budget["phase_peak_bytes"]}


def _validate_recovery_prerequisites(paths: dict[str, Path], protocol: dict[str, Any]) -> None:
    selection = json.loads(paths["selection"].read_text())
    if (
        selection.get("step") != 256
        or selection.get("sha256") != protocol["selected_checkpoint"]["sha256"]
        or Path(selection.get("path", "")).resolve() != paths["selected_checkpoint"]
    ):
        raise ValueError("diversity selection prerequisite changed")
    score = json.loads(paths["recovery_score"].read_text())
    gates = score.get("gates")
    if (
        score.get("schema") != "long-context-diversity-development-score/v1"
        or score.get("selected_step") != 256
        or score.get("development_count_gates_passed") is not True
        or not isinstance(gates, dict) or not gates or any(value is not True for value in gates.values())
        or score.get("quality_certified") is not False
        or score.get("route_qualification") is not False
    ):
        raise ValueError("recovery development gates are not all passing")
    review = json.loads(paths["recovery_completion_review"].read_text())
    if (
        review.get("schema") != "cross-family-diversity-evaluation-recovery-completion-review/v1"
        or review.get("verdict") != "PASS_RECOVERY_EXECUTION_AND_DEVELOPMENT_SCORER_REPLAY"
        or review.get("fresh_heldout_eligible") is not True
        or review.get("run_complete") is not True
        or review.get("development_gates_passed") is not True
        or review.get("quality_certified") is not False
        or review.get("route_qualification") is not False
        or review.get("bindings", {}).get("selected_checkpoint_sha256")
            != protocol["selected_checkpoint"]["sha256"]
    ):
        raise ValueError("recovery completion verdict does not permit fresh held-out evaluation")
    done_records = [json.loads(paths[name].read_text())
                    for name in ("recovery_parent_done", "recovery_child_done")]
    if done_records[0] != done_records[1] or any(
        record.get("stage") != "evaluation-recovery"
        or record.get("selected_step") != 256
        or record.get("total_scored_rows") != 14336
        or record.get("training_performed") is not False
        or record.get("quality_certified") is not False
        for record in done_records
    ):
        raise ValueError("recovery DONE records are incomplete")
    for name in ("recovery_parent_exit", "recovery_child_exit"):
        if json.loads(paths[name].read_text()) != {"exit_code": 0, "status": "done"}:
            raise ValueError("recovery lifecycle exit is not successful")
    supervisor = json.loads(paths["recovery_supervisor_exit"].read_text())
    if (
        supervisor.get("exit_code") != 0 or supervisor.get("driver_exit_code") != 0
        or supervisor.get("process_release", {}).get("released") is not True
        or supervisor.get("process_release", {}).get("conflicts_after") != []
    ):
        raise ValueError("recovery supervisor lifecycle is incomplete")
    release = json.loads(paths["recovery_process_release"].read_text())
    if (
        release.get("exec_exit_code") != 0
        or release.get("supervisor_process_release", {}).get("released") is not True
        or release.get("canonical_lock", {}).get("acquired_and_released_without_unlink") is not True
        or any(row.get("absent") is not True for row in release.get("owned_pids", []))
    ):
        raise ValueError("recovery process release is incomplete")


def _validate_checkpoint_provenance(checkpoint: Path, cases: Sequence[dict[str, Any]]) -> None:
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, dict) or payload.get("step") != 256 or payload.get("rank") != 64 or payload.get("alignment") != "overlap":
        raise ValueError("selected checkpoint metadata changed")
    seen_cases = set(payload.get("seen_cases", []))
    seen_prefixes = set(payload.get("seen_prefixes", []))
    heldout_cases = {
        _digest({key: case[key] for key in ("prefix", "suffix", "answer")})
        for case in cases
    }
    heldout_prefixes = {
        _digest(case[key]) for case in cases for key in ("prefix", "wrong_prefix")
    }
    if heldout_cases & seen_cases or heldout_prefixes & seen_prefixes:
        raise ValueError("selected checkpoint provenance overlaps held-out cases")
    del payload


def _validate_excluded_case_ids(manifest: dict[str, Any], cases: Sequence[dict[str, Any]]) -> None:
    heldout_ids = {case["id"] for case in cases}
    prior_ids: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("id"), str) and any(key in value for key in ("prefix", "facts")):
                prior_ids.add(value["id"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for binding in manifest.get("exclusions", {}).get("inputs", []):
        path = Path(binding["path"])
        if not path.is_absolute():
            path = ROOT / path
        if path.suffix == ".json":
            visit(json.loads(path.read_text()))
        elif path.suffix == ".jsonl":
            for line in path.read_text().splitlines():
                if line:
                    visit(json.loads(line))
    overlap = heldout_ids & prior_ids
    if overlap:
        raise ValueError(f"held-out case IDs overlap prior artifacts: {sorted(overlap)[:3]}")


def _validate_manifest_bindings(
    old: ModuleType, manifest: dict[str, Any], paths: dict[str, Path],
    protocol: dict[str, Any],
) -> None:
    if _bound(old, manifest.get("generator"), "manifest generator") != paths["data_preparer"]:
        raise ValueError("manifest generator differs from bound preparer")
    if _bound(old, manifest.get("frozen_length_helper"), "manifest helper") != paths["frozen_helper"]:
        raise ValueError("manifest helper differs from frozen helper")
    _bound(old, manifest.get("frozen_prepare"), "manifest frozen preparer")
    selected_map = {
        "checkpoint": "selected_checkpoint", "selection": "selection",
        "development_score": "recovery_score", "completion_audit": "recovery_completion_review",
        "parent_done": "recovery_parent_done", "child_done": "recovery_child_done",
        "parent_exit": "recovery_parent_exit", "child_exit": "recovery_child_exit",
        "supervisor_exit": "recovery_supervisor_exit", "process_release": "recovery_process_release",
        "plan": "plan",
    }
    selected = manifest.get("selected_inputs")
    if not isinstance(selected, dict) or set(selected) != set(selected_map):
        raise ValueError("manifest selected input inventory changed")
    for manifest_name, protocol_name in selected_map.items():
        manifest_binding = selected[manifest_name]
        protocol_binding = protocol[protocol_name]
        if (
            _bound(old, manifest_binding, f"manifest selected {manifest_name}") != paths[protocol_name]
            or manifest_binding.get("sha256") != protocol_binding.get("sha256")
            or manifest_binding.get("bytes") != protocol_binding.get("bytes")
        ):
            raise ValueError("manifest selected input differs from protocol")
    tokenizers = manifest.get("tokenizers")
    if not isinstance(tokenizers, dict) or set(tokenizers) != {"source", "target"}:
        raise ValueError("manifest tokenizer inventory changed")
    for name in ("source", "target"):
        model = protocol["models"][name]
        entry = tokenizers[name]
        expected_artifacts = {
            Path(binding["path"]).name: binding["sha256"]
            for binding in model["tokenizer_files"]
        }
        if (
            not isinstance(entry, dict) or Path(entry.get("path", "")) != Path(model["path"])
            or entry.get("artifacts") != expected_artifacts
        ):
            raise ValueError(f"manifest {name} tokenizer binding changed")


def _validate_data_review(paths: dict[str, Path], protocol: dict[str, Any]) -> None:
    review = json.loads(paths["data_review"].read_text())
    facts = review.get("data_facts", {})
    scope = review.get("scope", {})
    if (
        review.get("schema") != "cross-family-diversity-fresh-heldout-data-review/v1"
        or review.get("verdict") != "APPROVE_DATA_SCIENTIFIC_READINESS"
        or review.get("findings") != []
        or scope.get("approved_data_version") != "data-v2"
        or scope.get("data_v1_approved") is not False
        or facts.get("seed") != 20261007
        or facts.get("cases") != 768
        or facts.get("independent_factual_bases") != 192
        or facts.get("length_variants_per_base") != 4
        or facts.get("cases_per_bucket") != 192
        or facts.get("outcome_filtering_used") is not False
        or facts.get("identity_disjointness", {}).get("all_new_vs_prior") is not True
    ):
        raise ValueError("fresh held-out data review does not approve data-v2")
    review_bindings = review.get("bindings")
    expected = {
        "cases": protocol["cases"],
        "manifest": protocol["case_manifest"],
        "generator": protocol["data_preparer"],
    }
    if not isinstance(review_bindings, dict):
        raise ValueError("fresh held-out data review bindings are missing")
    for name, binding in expected.items():
        reviewed = review_bindings.get(name)
        if (
            not isinstance(reviewed, dict)
            or reviewed.get("bytes") != binding.get("bytes")
            or reviewed.get("sha256") != binding.get("sha256")
        ):
            raise ValueError(f"fresh held-out data review {name} binding changed")


def validate_protocol(protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False) -> dict[str, Any]:
    if (protocol.get("schema") != SCHEMA or protocol.get("quality_certified") is not False
            or protocol.get("route_qualification") is not False):
        raise ValueError("held-out schema/certification changed")
    if protocol.get("seed") != 20261007 or protocol.get("arms") != list(ARMS):
        raise ValueError("held-out seed or arms changed")
    if protocol.get("max_new_tokens") != 8 or protocol.get("memory_fraction") != 0.75:
        raise ValueError("execution settings changed")
    if protocol.get("child_timeout_seconds") != 21600:
        raise ValueError("child timeout changed")
    if (protocol.get("supervisor_timeout_seconds") != 21900
            or protocol.get("expected_cases") != 768 or protocol.get("expected_rows") != 6144):
        raise ValueError("supervisor timeout or coverage contract changed")
    if protocol.get("min_memory_free_percent") != 70 or protocol.get("min_disk_free_bytes") != 30 * 1024**3:
        raise ValueError("resource admission changed")
    _budget(protocol)
    if protocol.get("lock_inode") != 175999365:
        raise ValueError("canonical lock inode changed")
    missing = [name for name in BINDINGS if name not in protocol]
    if missing:
        raise ValueError(f"missing explicit bindings: {missing}")
    _validate_observed_runtime(protocol)
    old = _load_bound_module("heldout_old_driver", protocol["old_driver"], "old driver")
    _bound(old, protocol["old_driver"], "old driver")
    paths = {name: _bound(old, protocol[name], name) for name in BINDINGS if name != "old_driver"}
    if paths["runner"] != Path(__file__).resolve():
        raise ValueError("runner binding does not name this file")
    if paths["supervisor"] != HERE / "launch.py":
        raise ValueError("supervisor binding does not name this file")
    if (protocol["selected_checkpoint"].get("sha256") != CHECKPOINT_SHA
            or protocol["selected_checkpoint"].get("bytes") != CHECKPOINT_BYTES):
        raise ValueError("selected checkpoint provenance changed")
    if protocol["recovery_completion_review"].get("sha256") != COMPLETION_SHA:
        raise ValueError("completion review changed")
    if protocol["scorer"].get("sha256") != SCORER_SHA:
        raise ValueError("held-out scorer changed")
    implementation_shas = {}
    for index, binding in enumerate(protocol.get("implementation_files", [])):
        implementation_shas[_bound(old, binding, f"implementation file {index}").name] = binding["sha256"]
    if len(protocol.get("implementation_files", [])) != 4:
        raise ValueError("four archived implementation bindings are required")
    if implementation_shas != IMPLEMENTATION_SHAS:
        raise ValueError("implementation bindings differ from archived mps-heldout-v3")
    for index, binding in enumerate(protocol.get("preparation_files", [])):
        _bound(old, binding, f"preparation file {index}")
    models = protocol.get("models")
    if not isinstance(models, dict) or set(models) != {"source", "target"}:
        raise ValueError("source and target models are required")
    checked_models = {name: _validate_model(old, models[name], name) for name in models}
    if _config_geometry(checked_models["source"]) != (22, 512) or _config_geometry(checked_models["target"]) != (36, 2048):
        raise ValueError("model cache geometry changed")
    cases = json.loads(paths["cases"].read_text())
    manifest = json.loads(paths["case_manifest"].read_text())
    if not isinstance(cases, list):
        raise ValueError("held-out cases must be a list")
    preparer = load_module("heldout_data_preparer", paths["data_preparer"])
    preparer.validate_data(cases, manifest)
    _validate_manifest_bindings(old, manifest, paths, protocol)
    _validate_data_review(paths, protocol)
    preparer.validate_completion_inputs({
        "selection": paths["selection"], "development_score": paths["recovery_score"],
        "completion_audit": paths["recovery_completion_review"],
        "child_done": paths["recovery_child_done"], "parent_done": paths["recovery_parent_done"],
        "child_exit": paths["recovery_child_exit"], "parent_exit": paths["recovery_parent_exit"],
        "supervisor_exit": paths["recovery_supervisor_exit"],
        "process_release": paths["recovery_process_release"],
    })
    _validate_excluded_case_ids(manifest, cases)
    ids = [case.get("id") for case in cases]
    if len(cases) != 768 or len(set(ids)) != 768:
        raise ValueError("held-out case coverage changed")
    if {bucket: sum(case.get("bucket") == bucket for case in cases) for bucket in BUCKETS} != {b: 192 for b in BUCKETS}:
        raise ValueError("held-out bucket counts changed")
    _validate_recovery_prerequisites(paths, protocol)
    _validate_checkpoint_provenance(paths["selected_checkpoint"], cases)
    lock_path = ROOT / CANONICAL_LOCK
    lock_stat = lock_path.stat()
    declared_lock = Path(protocol.get("lock_path", ""))
    if not declared_lock.is_absolute():
        declared_lock = ROOT / declared_lock
    if declared_lock != lock_path or (lock_stat.st_dev, lock_stat.st_ino) != (protocol.get("lock_device"), protocol.get("lock_inode")):
        raise ValueError("canonical lock binding changed")
    patterns = protocol.get("conflict_process_patterns")
    if not isinstance(patterns, list) or not patterns or not any("train_runner" in item for item in patterns):
        raise ValueError("conflict process patterns are incomplete")
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive held-out output exists")
    return {"old": old, "paths": paths, "models": checked_models, "cases": cases,
            "manifest": manifest}


class CaseTracker(list[int]):
    def __init__(self, cases: Sequence[dict[str, Any]]) -> None:
        super().__init__()
        self.cases = cases
        self.position = -1

    @property
    def case(self) -> dict[str, Any]:
        if self.position < 0 or self.position >= len(self.cases):
            raise RuntimeError("forward hook has no current case")
        return self.cases[self.position]

    def clear(self) -> None:
        super().clear()
        self.position += 1
        if self.position >= len(self.cases):
            raise RuntimeError("archived evaluator exceeded frozen case order")


def _cache_length(cache: Any) -> int | None:
    if cache is None:
        return None
    getter: Any = getattr(cache, "get_seq_length", None)
    if callable(getter):
        value: Any = getter()
        return int(value)
    try:
        tensor = cache[0][0]
        return int(tensor.shape[-2])
    except (IndexError, TypeError, AttributeError):
        return None


def _input_tokens(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[int, int]:
    value = kwargs.get("input_ids", args[0] if args else None)
    if value is None or not hasattr(value, "shape") or len(value.shape) != 2:
        raise ValueError("model hook could not identify batched input_ids")
    return int(value.shape[0]), int(value.shape[1])


def _input_ids_sha(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    value = kwargs.get("input_ids", args[0] if args else None)
    if value is None or not hasattr(value, "detach"):
        raise ValueError("model hook could not hash input_ids")
    ids = value.detach().cpu().reshape(-1).tolist()
    return _ids_digest(ids)


def _ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _single_token_sha(token: int) -> str:
    return _ids_digest([token])


def _validate_arm(cases: Sequence[dict[str, Any]], external: str, internal: str,
                  rows: list[dict[str, Any]], target: list[dict[str, Any]],
                  source: list[dict[str, Any]], zero: list[dict[str, Any]],
                  targetzero: list[dict[str, Any]] | None = None) -> None:
    ids = [case["id"] for case in cases]
    if len(rows) != 768 or [row.get("case") for row in rows] != ids or any(row.get("arm") != internal for row in rows):
        raise ValueError(f"{external} raw row coverage/order invalid")
    by_case: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in ids}
    observed_target_order: list[str] = []
    for hook in target:
        case_id = hook.get("case_id")
        if not isinstance(case_id, str) or case_id not in by_case:
            raise ValueError(f"{external} target hook has unknown case")
        if not observed_target_order or observed_target_order[-1] != case_id:
            observed_target_order.append(case_id)
        by_case[case_id].append(hook)
    if observed_target_order != ids or any(not values for values in by_case.values()):
        raise ValueError(f"{external} target hook coverage invalid")
    source_arms = {"mapped", "wrong_source", "targetzero", "sourcezero"}
    if external in source_arms:
        if (len(source) != 768 or [row.get("case_id") for row in source] != ids
                or any(row.get("arm") != external for row in source)):
            raise ValueError(f"{external} source hook coverage invalid")
    elif source:
        raise ValueError(f"{external} unexpectedly invoked source model")
    source_by_case = {row["case_id"]: row for row in source}
    for case, row in zip(cases, rows, strict=True):
        hooks = by_case[case["id"]]
        if any(hook.get("arm") != external for hook in hooks):
            raise ValueError(f"{external} target hook arm label invalid")
        lengths = row.get("target_forward_lengths")
        if not isinstance(lengths, list) or [hook["input_tokens"] for hook in hooks] != lengths:
            raise ValueError(f"{external} target forward journal differs from raw row")
        if any(hook["batch_size"] != 1 for hook in hooks):
            raise ValueError("held-out target forwards must be batch one")
        first = hooks[0]
        prompt_field = {
            "native": "target_full_ids_sha256",
            "wrong_native": "target_wrong_full_ids_sha256",
            "no_context": "target_empty_ids_sha256",
            "split_native": "target_prefix_ids_sha256",
        }.get(external, "target_suffix_ids_sha256")
        if first["input_ids_sha256"] != case[prompt_field]:
            raise ValueError(f"{external} initial target token identity invalid")
        if external in source_arms:
            source_hook = source_by_case[case["id"]]
            if (source_hook.get("batch_size") != 1
                    or source_hook.get("input_tokens") != case["source_prefix_tokens"]
                    or source_hook.get("has_cache") is not False
                    or source_hook.get("cache_length") is not None):
                raise ValueError(f"{external} source forward geometry invalid")
            source_field = "source_wrong_prefix_ids_sha256" if external == "wrong_source" else "source_prefix_ids_sha256"
            if source_hook["input_ids_sha256"] != case[source_field]:
                raise ValueError(f"{external} source token identity invalid")
            if lengths[0] != case["target_suffix_tokens"] or not first["has_cache"] or first["cache_length"] != case["target_prefix_tokens"]:
                raise ValueError(f"{external} did not use suffix-only transferred context")
            cache_base, decode_start = case["target_prefix_tokens"] + case["target_suffix_tokens"], 1
        elif external == "split_native":
            if (len(hooks) < 2 or lengths[0] != case["target_prefix_tokens"] or hooks[0]["has_cache"]
                    or hooks[0]["input_ids_sha256"] != case["target_prefix_ids_sha256"]):
                raise ValueError("split-native prefix prefill geometry invalid")
            if (lengths[1] != case["target_suffix_tokens"] or not hooks[1]["has_cache"]
                    or hooks[1]["cache_length"] != case["target_prefix_tokens"]
                    or hooks[1]["input_ids_sha256"] != case["target_suffix_ids_sha256"]):
                raise ValueError("split-native suffix cache geometry invalid")
            cache_base, decode_start = case["target_prefix_tokens"] + case["target_suffix_tokens"], 2
        elif first["has_cache"]:
            raise ValueError(f"{external} unexpectedly began with a cache")
        else:
            cache_base, decode_start = lengths[0], 1
        generated = row.get("generated_tokens")
        if not isinstance(generated, list):
            raise ValueError("generated token audit missing")
        forwarded = generated if row.get("terminated") else generated[:-1]
        decode = hooks[decode_start:]
        if len(decode) != len(forwarded):
            raise ValueError(f"{external} decode forward count invalid")
        for offset, (hook, token) in enumerate(zip(decode, forwarded, strict=True)):
            if (hook["input_tokens"] != 1 or not hook["has_cache"]
                    or hook["cache_length"] != cache_base + offset
                    or hook["input_ids_sha256"] != _single_token_sha(token)):
                raise ValueError(f"{external} decode token/cache growth invalid")
    if external == "sourcezero":
        if (len(zero) != 768 or [row.get("case_id") for row in zero] != ids
                or any(row.get("arm") != external or row.get("adapter_input_abs_max") != 0 for row in zero)):
            raise ValueError("sourcezero was not physically zero before the mapper")
    elif zero:
        raise ValueError("zero-adapter audit appeared outside sourcezero")
    targetzero = targetzero or []
    if external == "targetzero":
        if (len(targetzero) != 768 or [row.get("case_id") for row in targetzero] != ids
                or any(row.get("arm") != external or row.get("target_content_abs_max") != 0 for row in targetzero)):
            raise ValueError("targetzero content was not zero before cache construction")
    elif targetzero:
        raise ValueError("targetzero cache audit appeared outside targetzero")


def _semantic_rows(raw: Iterable[dict[str, Any]], arm: str) -> Iterable[dict[str, Any]]:
    for row in raw:
        yield {**{key: value for key, value in row.items() if key not in TIMING_FIELDS},
               "raw_arm": row.get("arm"), "arm": arm,
               "quality_certified": False, "route_qualification": False}


def _memory_sample(torch: Any, arm: str) -> list[dict[str, Any]]:
    torch.mps.synchronize()
    def sample(stage: str) -> dict[str, Any]:
        return {"arm": arm, "stage": stage, "observed_not_peak": True,
                "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
                "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
                "recommended_max_bytes": int(torch.mps.recommended_max_memory())}

    before = sample("before-cleanup")
    gc.collect()
    torch.mps.empty_cache()
    torch.mps.synchronize()
    return [before, sample("after-cleanup")]


def _experiment(protocol: dict[str, Any], output: Path, implementation: ModuleType) -> Any:
    args = SimpleNamespace(source=protocol["models"]["source"]["path"], target=protocol["models"]["target"]["path"],
                           output=output, device="mps", seed=protocol["seed"], attention="eager",
                           source_attention="sdpa", target_dtype="float16", alignment="overlap",
                           normalize_keys=False, rank=64, max_new_tokens=8)
    return implementation.Experiment(args)


def _runtime_metadata(
    exp: Any, protocol: dict[str, Any], protocol_path: Path, *,
    python_version: str, torch_version: str, transformers_version: str,
) -> dict[str, Any]:
    def model_record(model: Any, expected_dtype: str, expected_attention: str) -> dict[str, Any]:
        parameters = list(model.parameters())
        dtypes = {str(parameter.dtype) for parameter in parameters}
        devices = {str(parameter.device) for parameter in parameters}
        if (
            not parameters or dtypes != {expected_dtype} or devices != {"mps:0"}
            or model.training or any(parameter.requires_grad for parameter in parameters)
            or getattr(model.config, "_attn_implementation", None) != expected_attention
        ):
            raise ValueError("loaded base model runtime contract changed")
        return {"model_type": model.config.model_type, "device": next(iter(devices)),
                "dtype": next(iter(dtypes)), "attention": expected_attention,
                "training": False, "requires_grad": False}

    mapper_parameters = list(exp.mapper.parameters())
    mapper_devices = {str(parameter.device) for parameter in mapper_parameters}
    if (
        not mapper_parameters
        or {str(parameter.dtype) for parameter in mapper_parameters} != {"torch.float32"}
        or mapper_devices != {"mps:0"}
        or any(parameter.requires_grad for parameter in mapper_parameters)
        or exp.mapper.training
        or getattr(exp.mapper, "down", None) is None
        or int(exp.mapper.down.shape[-1]) != 64
    ):
        raise ValueError("loaded mapper runtime contract changed")
    canonical = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "runtime": {"python": python_version, "torch": torch_version,
                    "transformers": transformers_version},
        "source": model_record(exp.source, "torch.bfloat16", "sdpa"),
        "target": model_record(exp.target, "torch.float16", "eager"),
        "mapper": {"device": "mps:0", "dtype": "torch.float32", "rank": 64, "normalization": False,
                   "training": False, "requires_grad": False},
        "alignment": "overlap", "seed": 20261007,
        "protocol_canonical_object_sha256": canonical,
        "protocol_file_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "selected_checkpoint": protocol["selected_checkpoint"],
        "models": {
            name: {"path": model["path"],
                   "inventory_sha256": hashlib.sha256(
                       json.dumps(model, sort_keys=True, separators=(",", ":")).encode()
                   ).hexdigest()}
            for name, model in protocol["models"].items()
        },
    }


def _revalidate_completion_bindings(protocol: dict[str, Any], old: ModuleType) -> None:
    for name in BINDINGS:
        _bound(old, protocol[name], f"completion {name}")
    for index, binding in enumerate(protocol["preparation_files"]):
        _bound(old, binding, f"completion preparation {index}")
    for index, binding in enumerate(protocol["implementation_files"]):
        _bound(old, binding, f"completion implementation {index}")
    for model_name, model in protocol["models"].items():
        _bound(old, model["config"], f"completion {model_name} config")
        for index, binding in enumerate(model["tokenizer_files"]):
            _bound(old, binding, f"completion {model_name} tokenizer {index}")


def evaluate_child(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch
    import transformers

    torch.mps.set_per_process_memory_fraction(0.75)
    helper = load_module("heldout_frozen_helper", validated["paths"]["frozen_helper"])
    implementation = helper.load_archived_implementation(protocol)
    data = load_module("heldout_curriculum_data", validated["paths"]["curriculum_data"])
    scorer = load_module("heldout_scorer", validated["paths"]["scorer"])
    if tuple(scorer.ARMS) != ARMS or tuple(scorer.BUCKETS) != BUCKETS:
        raise ValueError("scorer arm/bucket contract changed")
    checkpoint_before = validated["old"].file_sha(validated["paths"]["selected_checkpoint"])
    if checkpoint_before != protocol["selected_checkpoint"]["sha256"]:
        raise ValueError("selected checkpoint changed between validation and load")
    protocol_path = validated["protocol_path"]
    protocol_file_before = validated["old"].file_sha(protocol_path)
    exp = _experiment(protocol, output, implementation)
    exp.load(validated["paths"]["selected_checkpoint"])
    if exp.mapper is None:
        raise ValueError("selected checkpoint has no mapper")
    for model in (exp.source, exp.target, exp.mapper):
        model.eval().requires_grad_(False)
    runtime = _runtime_metadata(
        exp, protocol, protocol_path, python_version=sys.version,
        torch_version=torch.__version__, transformers_version=transformers.__version__,
    )
    write_json(output / "runtime.json", runtime)
    versions = [parameter._version for model in (exp.source, exp.target, exp.mapper) for parameter in model.parameters()]
    target_journal = output / "target-forwards.jsonl"
    source_journal = output / "source-forwards.jsonl"
    zero_journal = output / "sourcezero-pre-adapter.jsonl"
    targetzero_journal = output / "targetzero-pre-cache.jsonl"
    combined_path = output / "combined-rows.jsonl"
    memory_path = output / "memory-observations.jsonl"
    state: dict[str, Any] = {}

    def target_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        batch, tokens = _input_tokens(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {"arm": state["arm"], "case_id": state["tracker"].case["id"], "batch_size": batch,
               "input_tokens": tokens, "input_ids_sha256": _input_ids_sha(args, kwargs),
               "has_cache": cache is not None, "cache_length": _cache_length(cache)}
        state["target"].append(row)
        append_jsonl(target_journal, row)

    def source_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        batch, tokens = _input_tokens(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {"arm": state["arm"], "case_id": state["tracker"].case["id"],
               "batch_size": batch, "input_tokens": tokens,
               "input_ids_sha256": _input_ids_sha(args, kwargs),
               "has_cache": cache is not None, "cache_length": _cache_length(cache)}
        state["source"].append(row)
        append_jsonl(source_journal, row)

    def mapper_hook(_module: Any, args: tuple[Any, ...]) -> None:
        if state.get("arm") != "sourcezero":
            return
        value = args[0]
        row = {"arm": "sourcezero", "case_id": state["tracker"].case["id"],
               "adapter_input_abs_max": float(value.detach().float().abs().max().cpu())}
        state["zero"].append(row)
        append_jsonl(zero_journal, row)

    handles = [exp.target.register_forward_pre_hook(target_hook, with_kwargs=True),
               exp.source.register_forward_pre_hook(source_hook, with_kwargs=True),
               exp.mapper.register_forward_pre_hook(mapper_hook)]
    try:
        append_jsonl(output / "resource-admissions.jsonl",
                     {"stage": "after-model-load", **admit_resources(protocol, output)})
        with torch.inference_mode():
            for external in ARMS:
                append_jsonl(output / "resource-admissions.jsonl",
                             {"stage": f"before-{external}", **admit_resources(protocol, output)})
                internal = {"targetzero": "zero", "sourcezero": "mapped"}.get(external, external)
                tracker = CaseTracker(validated["cases"])
                exp.target_forward_lengths = tracker
                state.update(arm=external, tracker=tracker, target=[], source=[], zero=[], targetzero=[])
                context = data.source_zero_before_mapper(exp) if external == "sourcezero" else contextlib.nullcontext()
                original_cache_builder = implementation.cache_from_content

                def audited_cache_builder(content: Any, *args: Any, **kwargs: Any) -> Any:
                    if external == "targetzero":
                        row = {"arm": external, "case_id": tracker.case["id"],
                               "target_content_abs_max": float(content.detach().float().abs().max().cpu())}
                        state["targetzero"].append(row)
                        append_jsonl(targetzero_journal, row)
                    return original_cache_builder(content, *args, **kwargs)

                implementation.cache_from_content = audited_cache_builder
                try:
                    with context:
                        exp.evaluate(validated["cases"], f"raw-{external}", (internal,))
                finally:
                    implementation.cache_from_content = original_cache_builder
                raw_path = output / f"raw-{external}-rows.jsonl"
                raw = read_jsonl(raw_path)
                _validate_arm(validated["cases"], external, internal, raw, state["target"], state["source"],
                              state["zero"], state["targetzero"])
                for row in _semantic_rows(raw, external):
                    append_jsonl(combined_path, row)
                write_json(output / f"{external}-DONE.json", {"arm": external, "rows": len(raw), "status": "done"})
                for sample in _memory_sample(torch, external):
                    append_jsonl(memory_path, sample)
    finally:
        for handle in handles:
            handle.remove()
    parameters = [parameter for model in (exp.source, exp.target, exp.mapper) for parameter in model.parameters()]
    if any(parameter.requires_grad or parameter.grad is not None for parameter in parameters) or [p._version for p in parameters] != versions:
        raise ValueError("evaluation changed frozen model state")
    if _runtime_metadata(
        exp, protocol, protocol_path, python_version=sys.version,
        torch_version=torch.__version__, transformers_version=transformers.__version__,
    ) != runtime:
        raise ValueError("loaded runtime changed during evaluation")
    if validated["old"].file_sha(validated["paths"]["selected_checkpoint"]) != checkpoint_before:
        raise ValueError("selected checkpoint changed during evaluation")
    combined = read_jsonl(combined_path)
    if len(combined) != 6144:
        raise ValueError("combined held-out coverage is incomplete")
    score = scorer.score_heldout(validated["cases"], combined)
    write_json(output / "heldout-score.json", score)
    if validated["old"].file_sha(protocol_path) != protocol_file_before:
        raise ValueError("held-out protocol file changed during evaluation")
    _revalidate_completion_bindings(protocol, validated["old"])
    append_jsonl(output / "resource-admissions.jsonl",
                 {"stage": "end", **admit_resources(protocol, output)})
    return {"rows": len(combined), "arms": list(ARMS), "score": score,
            "checkpoint_sha256_before_after": checkpoint_before,
            "training_performed": False, "checkpoint_written": False,
            "quality_certified": False, "route_qualification": False}


def _validate_lock_fd(protocol: dict[str, Any], fd: int) -> None:
    path_stat, fd_stat = (ROOT / CANONICAL_LOCK).stat(), os.fstat(fd)
    expected = (protocol["lock_device"], protocol["lock_inode"])
    if (path_stat.st_dev, path_stat.st_ino) != expected or (fd_stat.st_dev, fd_stat.st_ino) != expected or not stat.S_ISREG(fd_stat.st_mode):
        raise ValueError("inherited lock fd does not name the canonical inode")


def execute_child(protocol: dict[str, Any], validated: dict[str, Any], output: Path,
                  evaluator: Callable[[dict[str, Any], dict[str, Any], Path], dict[str, Any]] = evaluate_child) -> int:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "protocol_schema": SCHEMA, "started_unix": time.time()})
    try:
        result = evaluator(protocol, validated, output)
        write_json(output / "DONE.json", result)
        write_json(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        write_json(output / "FAILED.json", {"error": repr(error), "traceback": traceback.format_exc()})
        write_json(output / "exit.json", {"exit_code": 1, "status": "failed"})
        return 1


def _reap_owned_process(process: Any) -> None:
    """Stop and reap only the subprocess object created by this driver."""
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
    try:
        process.wait(timeout=30)
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt) as error:
        raise RuntimeError("owned held-out child could not be reaped") from error


def _admit_parent(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    disk = admit_resources(protocol, output)
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None or int(match.group(1)) < protocol["min_memory_free_percent"]:
        raise RuntimeError("held-out memory admission failed")
    return {**disk, "memory_free_percent": int(match.group(1))}


def orchestrate(protocol_path: Path, protocol: dict[str, Any], validated: dict[str, Any], output: Path,
                lock_fd: int, popen: Callable[..., Any] = subprocess.Popen) -> int:
    _validate_lock_fd(protocol, lock_fd)
    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "started_unix": time.time()})
    write_json(output / "admission.json", _admit_parent(protocol, output))
    child = output / "evaluation"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--protocol",
               str(protocol_path.resolve()), "--output", str(child), "--lock-fd", str(lock_fd)]
    environment = os.environ.copy()
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
    try:
        process = popen(command, cwd=ROOT, env=environment, pass_fds=(lock_fd,))
        try:
            code = process.wait(timeout=21600)
        except subprocess.TimeoutExpired as error:
            _reap_owned_process(process)
            raise TimeoutError("held-out child exceeded 21600 seconds") from error
        except BaseException as error:
            _reap_owned_process(process)
            raise RuntimeError("held-out child wait was interrupted or failed") from error
        child_exit = json.loads((child / "exit.json").read_text()) if (child / "exit.json").is_file() else None
        if code != 0 or child_exit != {"exit_code": 0, "status": "done"} or not (child / "DONE.json").is_file():
            raise RuntimeError(f"held-out child did not complete durably: returncode={code}, exit={child_exit}")
        done = json.loads((child / "DONE.json").read_text())
        write_json(output / "DONE.json", done)
        write_json(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        write_json(output / "FAILED.json", {"error": repr(error), "traceback": traceback.format_exc()})
        write_json(output / "exit.json", {"exit_code": 1, "status": "failed"})
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lock-fd", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text())
    output = args.output or ROOT / protocol["output_root"]
    validated = validate_protocol(protocol, output, output_may_exist=args.child)
    validated["protocol_path"] = args.protocol.resolve()
    if args.validate_only:
        print(json.dumps({"status": "valid", "cases": len(validated["cases"]), "arms": list(ARMS)}))
        return 0
    if args.lock_fd is None:
        raise ValueError("run and child require the inherited lock fd")
    _validate_lock_fd(protocol, args.lock_fd)
    if args.child:
        return execute_child(protocol, validated, output)
    return orchestrate(args.protocol, protocol, validated, output, args.lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
