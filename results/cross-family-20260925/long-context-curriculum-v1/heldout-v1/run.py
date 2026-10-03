#!/usr/bin/env python3
"""Frozen held-out evaluation driver for the selected curriculum checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import os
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
SCHEMA = "cross-family-long-context-heldout/v1"
ARMS = ("native", "split_native", "mapped", "wrong_source", "wrong_native",
        "targetzero", "no_context", "sourcezero")
BUCKETS = (90, 256, 512, 1024)
CHECKPOINT_SHA = "0d5282333850621e12a6d628925738feb6e28dab4d4fb890e7c5b308092b0bf6"
SELECTION_SHA = "0871a24504241b30445a5e3ca833680d42fca5d0988944382942f5a93c2d6f7c"
COMPLETION_SHA = "d6dbea4862827c0f8ff13fa0512bf273d2a520aefc61bd31248bc1f6c1b1eef4"
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
CANONICAL_LOCK = Path("results/cache-alignment-optimization-20260928/.mps-benchmark.lock")
BINDINGS = (
    "runner", "supervisor", "old_driver", "training_runner", "curriculum_data",
    "frozen_helper", "scorer", "cases", "case_manifest", "checkpoint", "selection",
    "development_review", "development_score", "completion_review", "plan", "data_preparer",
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


def validate_protocol(protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False) -> dict[str, Any]:
    if protocol.get("schema") != SCHEMA or protocol.get("quality_certified") is not False:
        raise ValueError("held-out schema/certification changed")
    if protocol.get("seed") != 20261004 or protocol.get("arms") != list(ARMS):
        raise ValueError("held-out seed or arms changed")
    if protocol.get("max_new_tokens") != 8 or protocol.get("memory_fraction") != 0.75:
        raise ValueError("execution settings changed")
    if protocol.get("child_timeout_seconds") != 21600:
        raise ValueError("child timeout changed")
    if protocol.get("min_memory_free_percent") != 70 or protocol.get("min_disk_free_bytes") != 30 * 1024**3:
        raise ValueError("resource admission changed")
    if protocol.get("lock_inode") != 175999365:
        raise ValueError("canonical lock inode changed")
    missing = [name for name in BINDINGS if name not in protocol]
    if missing:
        raise ValueError(f"missing explicit bindings: {missing}")
    old_path = Path(protocol["old_driver"]["path"])
    if not old_path.is_absolute():
        old_path = ROOT / old_path
    old = load_module("heldout_old_driver", old_path)
    _bound(old, protocol["old_driver"], "old driver")
    paths = {name: _bound(old, protocol[name], name) for name in BINDINGS if name != "old_driver"}
    if paths["runner"] != Path(__file__).resolve():
        raise ValueError("runner binding does not name this file")
    if protocol["checkpoint"].get("sha256") != CHECKPOINT_SHA or protocol["selection"].get("sha256") != SELECTION_SHA:
        raise ValueError("selected checkpoint provenance changed")
    if protocol["completion_review"].get("sha256") != COMPLETION_SHA:
        raise ValueError("completion review changed")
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
    _validate_excluded_case_ids(manifest, cases)
    ids = [case.get("id") for case in cases]
    if len(cases) != 768 or len(set(ids)) != 768:
        raise ValueError("held-out case coverage changed")
    if {bucket: sum(case.get("bucket") == bucket for case in cases) for bucket in BUCKETS} != {b: 192 for b in BUCKETS}:
        raise ValueError("held-out bucket counts changed")
    _validate_checkpoint_provenance(paths["checkpoint"], cases)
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
    return {"old": old, "paths": paths, "models": checked_models, "cases": cases, "manifest": manifest}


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


def evaluate_child(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch

    torch.mps.set_per_process_memory_fraction(0.75)
    helper = load_module("heldout_frozen_helper", validated["paths"]["frozen_helper"])
    implementation = helper.load_archived_implementation(protocol)
    data = load_module("heldout_curriculum_data", validated["paths"]["curriculum_data"])
    scorer = load_module("heldout_scorer", validated["paths"]["scorer"])
    if tuple(scorer.ARMS) != ARMS or tuple(scorer.BUCKETS) != BUCKETS:
        raise ValueError("scorer arm/bucket contract changed")
    checkpoint_before = validated["old"].file_sha(validated["paths"]["checkpoint"])
    exp = _experiment(protocol, output, implementation)
    exp.load(validated["paths"]["checkpoint"])
    if exp.mapper is None:
        raise ValueError("selected checkpoint has no mapper")
    for model in (exp.source, exp.target, exp.mapper):
        model.eval().requires_grad_(False)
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
        with torch.inference_mode():
            for external in ARMS:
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
    if validated["old"].file_sha(validated["paths"]["checkpoint"]) != checkpoint_before:
        raise ValueError("selected checkpoint changed during evaluation")
    combined = read_jsonl(combined_path)
    if len(combined) != 6144:
        raise ValueError("combined held-out coverage is incomplete")
    score = scorer.score_heldout(validated["cases"], combined)
    write_json(output / "heldout-score.json", score)
    return {"rows": len(combined), "arms": list(ARMS), "score": score,
            "checkpoint_sha256_before_after": checkpoint_before,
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


def orchestrate(protocol_path: Path, protocol: dict[str, Any], validated: dict[str, Any], output: Path,
                lock_fd: int, popen: Callable[..., Any] = subprocess.Popen) -> int:
    _validate_lock_fd(protocol, lock_fd)
    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "started_unix": time.time()})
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
