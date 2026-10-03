#!/usr/bin/env python3
"""Frozen training and development phase for the factual-diversity experiment."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import traceback
import time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCHEMA = "cross-family-long-context-diversity-training/v1"
BUCKETS = (90, 256, 512, 1024)
V8_SHA256 = "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad"
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
TRAINING = {
    "steps": 512, "epochs": 2, "questions_per_update": 8,
    "eval_milestones": [0, 128, 256, 384, 512], "lr": 1e-5,
    "eps": 1e-6, "weight_decay": 0.001, "mse_weight": 0.05,
    "clip_norm": 1.0, "all_queries": True,
}
RESERVE_BYTES = 30 * 1024**3
CHECKPOINT_MAX_BYTES = 320 * 1024**2
JOURNAL_MAX_BYTES = 256 * 1024**2
HEADROOM_BYTES = 1024**3
MIN_MEMORY_FREE_PERCENT = 70
CHILD_TIMEOUT_SECONDS = 43200


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def json_write(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _direct_binding(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or {"path", "sha256", "bytes"} - set(binding):
        raise ValueError(f"{label} binding incomplete")
    path = Path(binding["path"])
    path = path if path.is_absolute() else ROOT / path
    if (
        not path.is_file()
        or path.stat().st_size != binding["bytes"]
        or file_sha(path) != binding["sha256"]
    ):
        raise ValueError(f"{label} binding changed")
    return path


def _bound(probe: ModuleType, binding: Any, label: str) -> Path:
    return probe._binding(binding, label)


def _validate_model(probe: ModuleType, label: str, model: Any) -> None:
    if not isinstance(model, dict):
        raise ValueError(f"{label} model binding is required")
    root = Path(model.get("path", ""))
    files = model.get("files")
    if not root.is_dir() or not isinstance(files, list) or not files:
        raise ValueError(f"{label} inventory missing")
    declared = {
        _bound(probe, item, f"{label} file {i}") for i, item in enumerate(files)
    }
    if declared != {path for path in root.rglob("*") if path.is_file()}:
        raise ValueError(f"{label} inventory changed")
    tokenizers = model.get("tokenizer_files")
    if not isinstance(tokenizers, list) or not tokenizers:
        raise ValueError(f"{label} tokenizers missing")
    required = {_bound(probe, model.get("config"), f"{label} config")}
    required.update(_bound(probe, item, f"{label} tokenizer") for item in tokenizers)
    if not required <= declared:
        raise ValueError(f"{label} config/tokenizers absent from inventory")


def _bucket(case: dict[str, Any]) -> int:
    value = case.get("bucket", case.get("bucket_target_tokens"))
    if value not in BUCKETS:
        raise ValueError("unexpected bucket")
    return int(value)


def validate_case_schedule(
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
) -> None:
    if (len(train), len(dev)) != (256, 1024):
        raise ValueError("wrong case counts")
    for label, cases, per_bucket in (
        ("train", train, 64),
        ("dev", dev, 256),
    ):
        ids = [case.get("id") for case in cases]
        if any(not isinstance(x, str) or not x for x in ids) or len(ids) != len(
            set(ids)
        ):
            raise ValueError(f"{label} IDs invalid")
        if any(
            sum(_bucket(case) == bucket for case in cases) != per_bucket
            for bucket in BUCKETS
        ):
            raise ValueError(f"{label} buckets invalid")
    dev_ids = {case["evaluation_base_id"] for case in dev}
    groups: dict[str, set[int]] = {}
    for case in dev:
        base, index = case.get("evaluation_base_id"), case.get("evaluation_query_index")
        if (
            not isinstance(base, str)
            or not isinstance(index, int)
            or not 0 <= index < 8
        ):
            raise ValueError("expanded provenance invalid")
        if case.get("answer") == case.get("wrong_answer") or not isinstance(
            case.get("wrong_prefix"), str
        ):
            raise ValueError("counterfactual invalid")
        groups.setdefault(base, set()).add(index)
    if set(groups) != dev_ids or any(v != set(range(8)) for v in groups.values()):
        raise ValueError("expanded coverage invalid")

    base_buckets: dict[str, set[int]] = {}
    base_hashes: dict[str, str] = {}
    for case in train:
        base = case.get("base_id")
        facts = case.get("facts")
        if not isinstance(base, str) or not isinstance(facts, list) or len(facts) != 8:
            raise ValueError("training factual identity invalid")
        pairs = []
        for fact in facts:
            if (
                not isinstance(fact, dict)
                or set(fact) != {"name", "color"}
                or not isinstance(fact["name"], str)
                or not isinstance(fact["color"], str)
            ):
                raise ValueError("training fact invalid")
            pairs.append((fact["name"], fact["color"]))
        if len({name for name, _color in pairs}) != 8:
            raise ValueError("training facts require eight unique names")
        identity = canonical_sha(sorted(pairs))
        if case.get("base_facts_sha256") != identity:
            raise ValueError("training factual identity hash invalid")
        if base in base_hashes and base_hashes[base] != identity:
            raise ValueError("training base identity changed across buckets")
        base_hashes[base] = identity
        buckets = base_buckets.setdefault(base, set())
        if _bucket(case) in buckets:
            raise ValueError("training base repeated within bucket")
        buckets.add(_bucket(case))
    if (
        len(base_buckets) != 64
        or any(buckets != set(BUCKETS) for buckets in base_buckets.values())
        or len(set(base_hashes.values())) != 64
    ):
        raise ValueError("training factual identity matrix invalid")


def validate_epoch_order(order: list[list[int]], count: int = 256) -> None:
    if len(order) != 2 or any(
        len(epoch) != count or set(epoch) != set(range(count)) for epoch in order
    ):
        raise ValueError("epochs not permutations")


def make_epoch_order(count: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed + 100)
    result = []
    for _ in range(2):
        epoch = list(range(count))
        rng.shuffle(epoch)
        result.append(epoch)
    validate_epoch_order(result, count)
    return result


def validate_protocol(
    protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False
) -> dict[str, Any]:
    if (protocol.get("schema") != SCHEMA or protocol.get("development_only") is not True
            or protocol.get("quality_certified") is not False
            or protocol.get("route_qualification") is not False or protocol.get("seed") != 20261005
            or protocol.get("training") != TRAINING
            or protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
            or protocol.get("memory_fraction") != 0.75
            or protocol.get("min_disk_free_bytes") != RESERVE_BYTES
            or protocol.get("min_memory_free_percent") != MIN_MEMORY_FREE_PERCENT):
        raise ValueError("training execution contract changed")
    required = {
        "runner", "supervisor", "old_driver", "frozen_helper", "curriculum_data",
        "microbatch_training", "capture_storage", "codec", "scorer", "plan",
        "data_preparer", "data_review", "train_cases", "dev_documents", "dev_cases",
        "data_manifest", "capture_manifest", "capture_done", "capture_completion_review",
        "capture_process_release", "v8_checkpoint",
    }
    if missing := sorted(required - set(protocol)):
        raise ValueError(f"missing direct bindings: {missing}")
    old_path = _direct_binding(protocol["old_driver"], "old driver")
    probe = load_module("diversity_training_probe", old_path)
    paths = {name: _bound(probe, protocol[name], name) for name in required if name != "old_driver"}
    expected_paths = {
        "runner": Path(__file__).resolve(), "supervisor": HERE / "launch.py",
        "frozen_helper": ROOT / "results/cross-family-20260925/length-sweep-v1/run.py",
        "curriculum_data": HERE.parents[1] / "long-context-curriculum-v1/training-v1/curriculum_data.py",
        "microbatch_training": HERE.parents[1] / "long-context-curriculum-v1/training-v1/microbatch_training_v2.py",
        "capture_storage": HERE.parent / "capture_storage.py",
        "codec": HERE.parents[1] / "long-context-curriculum-v1/lossless-captures-v1/capture_codec.py",
        "scorer": HERE / "score_development.py", "plan": HERE.parent / "PLAN.md",
        "data_preparer": HERE.parent / "prepare_data.py",
    }
    for label, expected in expected_paths.items():
        if paths[label] != expected:
            raise ValueError(f"{label} path changed")
    implementation = protocol.get("implementation_files")
    if not isinstance(implementation, list) or len(implementation) != 4:
        raise ValueError("implementation bindings missing")
    observed = {}
    for index, binding in enumerate(implementation):
        path = _bound(probe, binding, f"implementation {index}")
        observed[path.name] = binding["sha256"]
    if observed != IMPLEMENTATION_SHAS:
        raise ValueError("archived implementation changed")
    for index, binding in enumerate(protocol.get("preparation_files", [])):
        _bound(probe, binding, f"preparation {index}")
    models = protocol.get("models")
    if not isinstance(models, dict) or set(models) != {"source", "target"}:
        raise ValueError("model bindings invalid")
    for label, model in models.items():
        _validate_model(probe, label, model)
    checkpoint = paths["v8_checkpoint"]
    if protocol["v8_checkpoint"].get("sha256") != V8_SHA256:
        raise ValueError("v8 checkpoint changed")
    train = json.loads(paths["train_cases"].read_text())
    dev_documents = json.loads(paths["dev_documents"].read_text())
    dev = json.loads(paths["dev_cases"].read_text())
    validate_case_schedule(train, dev)
    if not isinstance(dev_documents, list) or len(dev_documents) != 128:
        raise ValueError("development document coverage changed")
    data_manifest = json.loads(paths["data_manifest"].read_text())
    if (data_manifest.get("schema") != "cross-family-long-context-diversity-curriculum/v1"
            or data_manifest.get("cases") != {
                "train-cases.json": protocol["train_cases"]["sha256"],
                "dev-documents.json": protocol["dev_documents"]["sha256"],
                "dev-cases.json": protocol["dev_cases"]["sha256"],
            }):
        raise ValueError("data manifest bindings changed")
    data_review = json.loads(paths["data_review"].read_text())
    if (data_review.get("verdict") != "PASS_DATA_CPU_READINESS"
            or data_review.get("checks", {}).get("no_prior_overlap") is not True
            or data_review.get("checks", {}).get("no_train_dev_overlap_any_variant") is not True):
        raise ValueError("independent data prerequisite changed")
    capture_done = json.loads(paths["capture_done"].read_text())
    if (capture_done.get("captures") != 256 or capture_done.get("manifest_sha256")
            != protocol["capture_manifest"]["sha256"] or capture_done.get("training_performed") is not False):
        raise ValueError("durable capture completion changed")
    capture_review = json.loads(paths["capture_completion_review"].read_text())
    release = json.loads(paths["capture_process_release"].read_text())
    if (capture_review.get("schema") != "cross-family-diversity-capture-completion-review/v1"
            or capture_review.get("verdict") != "PASS_CAPTURE_EXECUTION"
            or capture_review.get("captures") != 256
            or capture_review.get("training_performed") is not False
            or capture_review.get("quality_certified") is not False
            or release.get("released") is not True or release.get("unlinked") is not False):
        raise ValueError("capture execution prerequisite changed")
    data = load_module("diversity_training_data", paths["curriculum_data"])
    storage = load_module("diversity_training_storage", paths["capture_storage"])
    codec = load_module("diversity_training_codec", paths["codec"])
    scorer = load_module("diversity_training_scorer", paths["scorer"])
    micro = load_module("diversity_training_micro", paths["microbatch_training"])
    geometry_validated = {"probe": probe, "models": models, "data_module": data}
    geometry = _capture_geometry(geometry_validated)
    capture_manifest = json.loads(paths["capture_manifest"].read_text())
    identity = {
        "source": models["source"]["path"], "target": models["target"]["path"],
        "train_cases_sha256": protocol["train_cases"]["sha256"],
        "checkpoint_sha256": V8_SHA256, "alignment": "overlap", "source_attention": "sdpa",
        "ordered_case_ids_sha256": storage.ordered_case_ids_sha256([case["id"] for case in train]),
    }
    store = storage.CompressedCaptureStore(
        paths["capture_manifest"], expected_case_ids=[case["id"] for case in train],
        expected_identity=identity, geometry=geometry, scratch_dir=paths["capture_manifest"].parent,
        codec=codec, capture_data=data, torch_module=SimpleNamespace(),
    )
    entries = capture_manifest.get("captures")
    if len(store) != 256 or not isinstance(entries, list):
        raise ValueError("compressed capture coverage changed")
    for entry, case in zip(entries, train, strict=True):
        if (entry.get("case_id") != case["id"]
                or entry.get("source_tokens") != case["source_prefix_tokens"]
                or entry.get("target_tokens") != case["target_prefix_tokens"]):
            raise ValueError("compressed capture case identity changed")
    max_raw_spool = max(entry["codec"]["raw"]["bytes"] for entry in entries)
    phase_required = (RESERVE_BYTES + 4 * CHECKPOINT_MAX_BYTES + max_raw_spool
                      + JOURNAL_MAX_BYTES + HEADROOM_BYTES)
    expected_budget = {
        "checkpoint_count": 4, "checkpoint_max_bytes": CHECKPOINT_MAX_BYTES,
        "decoded_spool_max_bytes": max_raw_spool, "journal_max_bytes": JOURNAL_MAX_BYTES,
        "reserve_bytes": RESERVE_BYTES, "concurrency_headroom_bytes": HEADROOM_BYTES,
        "phase_peak_bytes": phase_required,
    }
    if protocol.get("training_storage_budget") != expected_budget:
        raise ValueError("training resource bound changed")
    lock_path = probe.resolve(protocol.get("lock_path", ""))
    lock_stat = lock_path.stat()
    if (lock_path != ROOT / probe.CANONICAL_LOCK
            or (protocol.get("lock_device"), protocol.get("lock_inode"))
            != (lock_stat.st_dev, lock_stat.st_ino)):
        raise ValueError("canonical lock changed")
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive output exists")
    return {
        "probe": probe, "data_module": data, "micro_module": micro,
        "storage_module": storage, "codec_module": codec, "scorer_module": scorer,
        "paths": paths, "train": train, "dev": dev, "dev_documents": dev_documents,
        "checkpoint": checkpoint, "models": models, "geometry": geometry,
        "capture_identity": identity, "capture_entries": entries,
        "max_raw_spool_bytes": max_raw_spool,
    }

def _experiment(
    protocol: dict[str, Any], output: Path, implementation: ModuleType
) -> Any:
    args = SimpleNamespace(
        source=protocol["models"]["source"]["path"],
        target=protocol["models"]["target"]["path"],
        output=output,
        device="mps",
        seed=protocol["seed"],
        attention="eager",
        source_attention="sdpa",
        target_dtype="float16",
        alignment="overlap",
        rank=64,
        normalize_keys=False,
        lr=1e-5,
        mse_weight=0.05,
        max_new_tokens=8,
    )
    return implementation.Experiment(args)


def _capture_geometry(validated: dict[str, Any]) -> Any:
    probe, data = validated["probe"], validated["data_module"]
    configs = {}
    for label in ("source", "target"):
        configs[label] = json.loads(
            _bound(
                probe, validated["models"][label]["config"], f"{label} config"
            ).read_text()
        )

    def cache_width(config: dict[str, Any]) -> int:
        head_dim = config.get("head_dim")
        if head_dim is None:
            head_dim = config["hidden_size"] // config["num_attention_heads"]
        return 2 * int(config["num_key_value_heads"]) * int(head_dim)

    geometry = data.CaptureGeometry(
        int(configs["source"]["num_hidden_layers"]),
        cache_width(configs["source"]),
        int(configs["target"]["num_hidden_layers"]),
        cache_width(configs["target"]),
    )
    if (
        geometry.source_layers,
        geometry.source_width,
        geometry.target_layers,
        geometry.target_width,
    ) != (22, 512, 36, 2048):
        raise ValueError("frozen capture geometry changed")
    return geometry


def merge_seen_provenance(
    exp: Any, implementation: ModuleType, cases: list[dict[str, Any]]
) -> None:
    fingerprints = set(exp.seen_cases)
    prefixes = set(exp.seen_prefixes)
    for case in cases:
        fingerprints.add(
            implementation.digest(
                {key: case[key] for key in ("prefix", "suffix", "answer")}
            )
        )
        prefixes.add(implementation.digest(case["prefix"]))
        if "wrong_prefix" in case:
            fingerprints.add(
                implementation.digest(
                    {
                        "prefix": case["wrong_prefix"],
                        "suffix": case["suffix"],
                        "answer": case["wrong_answer"],
                    }
                )
            )
            prefixes.add(implementation.digest(case["wrong_prefix"]))
    exp.seen_cases = sorted(fingerprints)
    exp.seen_prefixes = sorted(prefixes)


def select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if [row.get("step") for row in candidates] != [0, 128, 256, 384, 512]:
        raise ValueError("candidate milestones invalid")
    for row in candidates:
        accuracy, nll = row.get("accuracy"), row.get("mean_gold_first_token_nll")
        if (
            isinstance(accuracy, bool)
            or not isinstance(accuracy, (int, float))
            or not math.isfinite(accuracy)
            or not 0 <= accuracy <= 1
            or isinstance(nll, bool)
            or not isinstance(nll, (int, float))
            or not math.isfinite(nll)
            or nll < 0
        ):
            raise ValueError("candidate metric invalid")
    best = candidates[0]
    score = (best["accuracy"], -best["mean_gold_first_token_nll"])
    for row in candidates[1:]:
        candidate = (row["accuracy"], -row["mean_gold_first_token_nll"])
        if candidate > score:
            best, score = row, candidate
    return dict(best)


class CaseTracker(list[int]):
    def __init__(self, cases: list[dict[str, Any]]) -> None:
        super().__init__()
        self.cases = cases
        self.position = -1

    @property
    def case(self) -> dict[str, Any]:
        if not 0 <= self.position < len(self.cases):
            raise RuntimeError("forward hook has no current development case")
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
        return int(cache[0][0].shape[-2])
    except (IndexError, TypeError, AttributeError):
        return None


def _input_ids(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    value = kwargs.get("input_ids", args[0] if args else None)
    if value is None or not hasattr(value, "shape") or len(value.shape) != 2:
        raise ValueError("model hook could not identify batched input_ids")
    return value


def _ids_sha(value: Any) -> str:
    ids = value.detach().cpu().reshape(-1).tolist()
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _semantic_rows(
    raw: list[dict[str, Any]], cases: list[dict[str, Any]], external: str, label: str,
) -> list[dict[str, Any]]:
    timing = {"ttft_ms", "total_ms", "prepare_ms"}
    semantic = []
    for row, case in zip(raw, cases, strict=True):
        terminated = row.get("terminated")
        answer = row.get("answer")
        if type(terminated) is not bool or not isinstance(answer, str):
            raise ValueError("archived evaluator returned invalid generation semantics")
        semantic.append({
            **{key: value for key, value in row.items() if key not in timing},
            "correct": terminated and answer == case["answer"],
            "counterfactual_correct": terminated and answer == case["wrong_answer"],
            "raw_arm": row.get("arm"), "arm": external, "measurement": label,
            "development_only": True, "quality_certified": False,
        })
    return semantic


def _strict_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("development measurement is empty")
    nlls: list[float] = []
    for row in rows:
        value = row.get("gold_first_token_nll")
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
        ):
            raise ValueError("development first-token NLL is invalid")
        nlls.append(float(value))
    return {
        "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
        "mean_gold_first_token_nll": sum(nlls) / len(nlls),
    }


def validate_measurement_evidence(
    scorer: Any, cases: list[dict[str, Any]], indexed: dict[str, dict[str, Any]],
    label: str, arm: str, measurement: dict[str, Any],
) -> None:
    validator: Any = getattr(scorer, "_validate_evidence", None)
    if not callable(validator):
        raise ValueError("bound development scorer lacks evidence validation")
    validator(cases, indexed, label, arm, measurement)


def evaluate_measurement(
    exp: Any, cases: list[dict[str, Any]], label: str, external: str,
    implementation: Any, data: ModuleType, state: dict[str, Any],
    output: Path, cleanup: Callable[[str], None], admission: Callable[[], None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    admission()
    internal = {"targetzero": "zero", "sourcezero": "mapped"}.get(external, external)
    tracker = CaseTracker(cases)
    exp.target_forward_lengths = tracker
    state.update(measurement=label, arm=external, tracker=tracker,
                 target_forwards=[], source_forwards=[], sourcezero_pre_mapper=[],
                 targetzero_pre_cache=[])
    context = data.source_zero_before_mapper(exp) if external == "sourcezero" else nullcontext()
    original_cache_builder = implementation.cache_from_content

    def audited_cache_builder(content: Any, *args: Any, **kwargs: Any) -> Any:
        if external == "targetzero":
            row = {
                "measurement": label, "arm": external, "case_id": tracker.case["id"],
                "target_content_abs_max": float(content.detach().float().abs().max().cpu()),
            }
            state["targetzero_pre_cache"].append(row)
            append_jsonl(output / "targetzero-pre-cache.jsonl", row)
        return original_cache_builder(content, *args, **kwargs)

    implementation.cache_from_content = audited_cache_builder
    try:
        with context:
            exp.evaluate(cases, label, (internal,))
    finally:
        implementation.cache_from_content = original_cache_builder
    raw = read_jsonl(output / f"{label}-rows.jsonl")
    if (len(raw) != len(cases) or [row.get("case") for row in raw] != [case["id"] for case in cases]
            or any(row.get("arm") != internal for row in raw)):
        raise ValueError(f"measurement row coverage changed: {label}")
    measurement = {
        "rows": _semantic_rows(raw, cases, external, label),
        "target_forwards": list(state["target_forwards"]),
        "source_forwards": list(state["source_forwards"]),
        "sourcezero_pre_mapper": list(state["sourcezero_pre_mapper"]),
        "targetzero_pre_cache": list(state["targetzero_pre_cache"]),
    }
    if external == "sourcezero" and (len(measurement["sourcezero_pre_mapper"]) != len(cases)
            or any(row["adapter_input_abs_max"] != 0 for row in measurement["sourcezero_pre_mapper"])):
        raise ValueError("sourcezero did not physically zero every mapper input")
    if external == "targetzero" and (len(measurement["targetzero_pre_cache"]) != len(cases)
            or any(row["target_content_abs_max"] != 0 for row in measurement["targetzero_pre_cache"])):
        raise ValueError("targetzero did not physically zero every cache input")
    validate_measurement_evidence(
        state["scorer"], cases, state["development_index"], label, external, measurement,
    )
    json_write(output / f"measurement-{label}.json", measurement)
    cleanup(label)
    return measurement, _strict_summary(measurement["rows"])


def expected_training_forwards(
    implementation: Any, exp: Any, questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    eos: Any = exp.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target requires a non-negative EOS token ID")
    expected = []
    for query_index, question in enumerate(questions):
        packed = implementation.pack_teacher_forcing(
            exp.target_tokenizer, [question], exp.device, eos,
        )
        ids = packed.get("input_ids")
        if ids is None or not hasattr(ids, "shape") or tuple(ids.shape[:1]) != (1,):
            raise ValueError("teacher-forcing packer returned invalid training input IDs")
        expected.append({
            "query_index": query_index, "input_tokens": int(ids.shape[-1]),
            "input_ids_sha256": _ids_sha(ids),
        })
    return expected


def validate_training_forwards(
    rows: list[dict[str, Any]], source_rows: list[dict[str, Any]],
    expected: list[dict[str, Any]], case: dict[str, Any], step: int,
) -> None:
    if source_rows:
        raise ValueError("training unexpectedly invoked the source model")
    if len(rows) != 8 or len(expected) != 8:
        raise ValueError("training target forward count changed")
    for row, wanted in zip(rows, expected, strict=True):
        if (
            row.get("step") != step or row.get("case_id") != case["id"]
            or row.get("query_index") != wanted["query_index"]
            or row.get("batch_size") != 1
            or row.get("input_tokens") != wanted["input_tokens"]
            or row.get("input_ids_sha256") != wanted["input_ids_sha256"]
            or row.get("has_cache") is not True
            or row.get("cache_length") != case["target_prefix_tokens"]
        ):
            raise ValueError("training target forward evidence changed")


class CommittedCheckpointError(RuntimeError):
    committed = True
    retry_permitted = False

    def __init__(
        self, destination: Path, temporary: Path, *, sha256: str, step: int,
        bytes_written: int, reason: BaseException,
    ) -> None:
        super().__init__(f"checkpoint committed at {destination}; {reason!r}")
        self.destination = destination
        self.temporary = temporary
        self.sha256 = sha256
        self.step = step
        self.bytes = bytes_written
        self.reason = repr(reason)


def _committed_checkpoint_failure(error: BaseException) -> dict[str, Any] | None:
    if getattr(error, "committed", False) is not True:
        return None
    return {
        "committed": True, "retry_permitted": False,
        "destination": str(getattr(error, "destination", "")),
        "temporary": str(getattr(error, "temporary", "")),
        "sha256": getattr(error, "sha256", None),
        "step": getattr(error, "step", None), "bytes": getattr(error, "bytes", None),
        "reason": getattr(error, "reason", repr(error)),
    }


def save_checkpoint_exclusive(exp: Any, destination: Path, step: int, max_bytes: int) -> str:
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError(destination if destination.exists() else temporary)
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    try:
        exp.save(temporary, step)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if temporary.stat().st_size > max_bytes:
            raise ValueError("checkpoint exceeded frozen size bound; partial preserved")
        bytes_written = temporary.stat().st_size
        digest = file_sha(temporary)
        os.link(temporary, destination)
    except BaseException:
        # The exclusively owned partial is evidence of any pre-commit failure.
        raise
    try:
        temporary.unlink()
    except BaseException as error:
        raise CommittedCheckpointError(
            destination, temporary, sha256=digest, step=step, bytes_written=bytes_written,
            reason=error,
        ) from error
    return digest


def _journal_bytes(output: Path) -> int:
    return sum(path.stat().st_size for path in output.rglob("*")
               if path.is_file() and path.suffix != ".pt" and "decoded-spool" not in path.parts)


def admit_training_resources(
    protocol: dict[str, Any], output: Path, checkpoints_remaining: int,
    *, free_bytes: int | None = None,
) -> dict[str, int]:
    if not 0 <= checkpoints_remaining <= 4:
        raise ValueError("remaining checkpoint count is invalid")
    budget = protocol["training_storage_budget"]
    required = (budget["reserve_bytes"] + checkpoints_remaining * budget["checkpoint_max_bytes"]
                + budget["decoded_spool_max_bytes"] + budget["journal_max_bytes"]
                + budget["concurrency_headroom_bytes"])
    free = (shutil.disk_usage(output).free if free_bytes is None else free_bytes)
    journals = _journal_bytes(output) if output.exists() else 0
    if free < required:
        raise RuntimeError(f"training disk admission failed: free={free}, required={required}")
    if journals > budget["journal_max_bytes"]:
        raise RuntimeError("training journals exceeded frozen allowance")
    return {"free_bytes": free, "required_bytes": required,
            "checkpoints_remaining": checkpoints_remaining, "journal_bytes": journals}


def runtime_metadata(
    exp: Any, protocol: dict[str, Any], *, python_version: str,
    torch_version: str, transformers_version: str,
) -> dict[str, Any]:
    def model_record(model: Any, expected_dtype: str, expected_attention: str) -> dict[str, Any]:
        parameters = list(model.parameters())
        dtypes = {str(parameter.dtype) for parameter in parameters}
        devices = {str(parameter.device) for parameter in parameters}
        if (
            not parameters or dtypes != {expected_dtype} or len(devices) != 1
            or model.training or any(parameter.requires_grad for parameter in parameters)
            or getattr(model.config, "_attn_implementation", None) != expected_attention
        ):
            raise ValueError("loaded base model runtime contract changed")
        return {
            "model_type": model.config.model_type, "device": next(iter(devices)),
            "dtype": next(iter(dtypes)), "attention": expected_attention,
            "training": False, "requires_grad": False,
        }

    mapper_parameters = list(exp.mapper.parameters())
    if not mapper_parameters or {str(parameter.dtype) for parameter in mapper_parameters} != {"torch.float32"}:
        raise ValueError("loaded mapper must remain entirely FP32")
    if getattr(exp.mapper, "down", None) is None or int(exp.mapper.down.shape[-1]) != 64:
        raise ValueError("loaded mapper rank changed")
    bindings = {
        key: protocol[key] for key in (
            "runner", "supervisor", "scorer", "microbatch_training", "capture_storage",
            "codec", "frozen_helper", "v8_checkpoint", "capture_manifest",
        )
    }
    return {
        "runtime": {
            "python": python_version, "torch": torch_version,
            "transformers": transformers_version,
        },
        "source": model_record(exp.source, "torch.bfloat16", "sdpa"),
        "target": model_record(exp.target, "torch.float16", "eager"),
        "mapper": {"dtype": "torch.float32", "rank": 64, "normalization": False},
        "alignment": "overlap",
        "bindings": {
            "protocol_schema": protocol["schema"],
            "protocol_canonical_sha256": canonical_sha(protocol),
            "source_model_inventory_sha256": canonical_sha(protocol["models"]["source"]),
            "target_model_inventory_sha256": canonical_sha(protocol["models"]["target"]),
            **bindings,
        },
    }


def training_stage(
    protocol: dict[str, Any], validated: dict[str, Any], output: Path,
) -> dict[str, Any]:
    import torch
    import transformers

    torch.mps.set_per_process_memory_fraction(0.75)
    probe, data, micro = validated["probe"], validated["data_module"], validated["micro_module"]
    helper = probe.load_helper(_bound(probe, protocol["frozen_helper"], "helper"))
    implementation = helper.load_archived_implementation(protocol)
    exp = _experiment(protocol, output, implementation)
    exp.load(validated["checkpoint"])
    if exp.mapper is None:
        raise ValueError("v8 checkpoint has no mapper")
    base_parameters = [parameter for model in (exp.source, exp.target) for parameter in model.parameters()]
    if any(parameter.requires_grad or parameter.grad is not None for parameter in base_parameters):
        raise ValueError("base model parameters are not frozen")
    json_write(output / "runtime.json", runtime_metadata(
        exp, protocol, python_version=sys.version, torch_version=torch.__version__,
        transformers_version=transformers.__version__,
    ))
    base_versions = [parameter._version for parameter in base_parameters]
    checkpoint_before = file_sha(validated["checkpoint"])
    train, dev = validated["train"], validated["dev"]
    merge_seen_provenance(exp, implementation, train + dev)
    scratch = output / "decoded-spool"
    scratch.mkdir(exist_ok=False)
    captures = validated["storage_module"].CompressedCaptureStore(
        validated["paths"]["capture_manifest"], expected_case_ids=[case["id"] for case in train],
        expected_identity=validated["capture_identity"], geometry=validated["geometry"],
        scratch_dir=scratch, codec=validated["codec_module"], capture_data=data,
        torch_module=torch,
    )
    scorer = validated["scorer_module"]
    state: dict[str, Any] = {
        "recording": False, "training_recording": False, "scorer": scorer,
        "development_index": scorer._validate_cases(dev),
    }
    measurements: dict[str, dict[str, Any]] = {}
    memory_context: dict[str, Any] = {"step": 0, "case_id": None}

    def observe_memory(event: dict[str, Any]) -> None:
        torch.mps.synchronize()
        append_jsonl(output / "memory-events.jsonl", {
            "step": memory_context["step"], "case_id": memory_context["case_id"], **event,
            "observed_unix": time.time(),
            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
            "memory_fraction": 0.75, "sample_not_hardware_peak": True,
        })

    def cleanup(label: str) -> None:
        observe_memory({"event": label + ":before-cleanup"})
        gc.collect()
        micro.release_mps_memory(exp.device, observe_memory, label=label + ":after-cleanup")

    def target_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if state.get("training_recording"):
            ids = _input_ids(args, kwargs)
            cache = kwargs.get("past_key_values")
            row = {
                "step": state["training_step"], "case_id": state["training_case"]["id"],
                "query_index": len(state["training_target_forwards"]),
                "batch_size": int(ids.shape[0]), "input_tokens": int(ids.shape[-1]),
                "input_ids_sha256": _ids_sha(ids), "has_cache": cache is not None,
                "cache_length": _cache_length(cache),
            }
            state["training_target_forwards"].append(row)
            append_jsonl(output / "training-target-forwards.jsonl", row)
            return
        if not state.get("recording"):
            return
        ids = _input_ids(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {
            "measurement": state["measurement"], "arm": state["arm"],
            "case_id": state["tracker"].case["id"], "batch_size": int(ids.shape[0]),
            "input_tokens": int(ids.shape[-1]), "input_ids_sha256": _ids_sha(ids),
            "has_cache": cache is not None, "cache_length": _cache_length(cache),
        }
        state["target_forwards"].append(row)
        append_jsonl(output / "target-forwards.jsonl", row)

    def source_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if state.get("training_recording"):
            ids = _input_ids(args, kwargs)
            row = {
                "step": state["training_step"], "case_id": state["training_case"]["id"],
                "batch_size": int(ids.shape[0]), "input_tokens": int(ids.shape[-1]),
                "input_ids_sha256": _ids_sha(ids),
            }
            state["training_source_forwards"].append(row)
            append_jsonl(output / "training-source-forwards.jsonl", row)
            return
        if not state.get("recording"):
            return
        ids = _input_ids(args, kwargs)
        cache = kwargs.get("past_key_values")
        row = {
            "measurement": state["measurement"], "arm": state["arm"],
            "case_id": state["tracker"].case["id"], "batch_size": int(ids.shape[0]),
            "input_tokens": int(ids.shape[-1]), "input_ids_sha256": _ids_sha(ids),
            "has_cache": cache is not None, "cache_length": _cache_length(cache),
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

    handles = [exp.target.register_forward_pre_hook(target_hook, with_kwargs=True),
               exp.source.register_forward_pre_hook(source_hook, with_kwargs=True),
               exp.mapper.register_forward_pre_hook(mapper_hook)]

    def load_evaluation_checkpoint(path: Path) -> None:
        exp.load(path)
        if exp.mapper is None:
            raise ValueError("evaluation checkpoint has no mapper")
        handles.append(exp.mapper.register_forward_pre_hook(mapper_hook))

    checkpoints_remaining = 4

    def admission(label: str) -> None:
        record = admit_training_resources(protocol, output, checkpoints_remaining)
        append_jsonl(output / "resource-admissions.jsonl", {"label": label, **record})

    def measure(label: str, arm: str) -> dict[str, Any]:
        state["recording"] = True
        try:
            measurement, summary = evaluate_measurement(
                exp, dev, label, arm, implementation, data, state, output, cleanup,
                lambda: admission(label),
            )
        finally:
            state["recording"] = False
        measurements[label] = measurement
        return summary

    try:
        admission("after-model-load")
        order = make_epoch_order(256, protocol["seed"])
        json_write(output / "training-order.json", {
            "seed": protocol["seed"], "indices": order,
            "epochs": [[train[index]["id"] for index in epoch] for epoch in order],
        })
        memory_context.update(step=0, case_id=None)
        baseline_label = "selection-step-00000-mapped"
        baseline = measure(baseline_label, "mapped")
        candidates = [{"step": 0, "path": str(validated["checkpoint"]),
                       "accuracy": baseline["accuracy"],
                       "mean_gold_first_token_nll": baseline["mean_gold_first_token_nll"]}]
        json_write(output / "selection-candidates.json", candidates)
        optimizer = torch.optim.AdamW(
            exp.mapper.parameters(), lr=1e-5, weight_decay=0.001, eps=1e-6, foreach=False,
        )
        coverage = {case["id"]: 0 for case in train}
        step = 0
        for epoch_index, epoch in enumerate(order, start=1):
            for document_index in epoch:
                step += 1
                case = train[document_index]
                admission(f"before-update-{step:05d}")
                memory_context.update(step=step, case_id=case["id"])
                questions = implementation.enumerate_training_questions(case)
                expected_forwards = expected_training_forwards(implementation, exp, questions)
                state.update(
                    training_recording=True, training_step=step, training_case=case,
                    training_target_forwards=[], training_source_forwards=[],
                )
                with captures.open_verified(document_index) as capture:
                    try:
                        record = micro.microbatch_training_step(
                            mapper=exp.mapper, target=exp.target,
                            target_tokenizer=exp.target_tokenizer, capture=capture,
                            questions=questions, optimizer=optimizer,
                            pack_teacher_forcing=implementation.pack_teacher_forcing,
                            cache_from_content=implementation.cache_from_content,
                            device=exp.device, normalize_keys=False, mse_weight=0.05,
                            max_grad_norm=1.0, memory_observer=observe_memory,
                        )
                        torch.mps.synchronize()
                        validate_training_forwards(
                            state["training_target_forwards"], state["training_source_forwards"],
                            expected_forwards, case, step,
                        )
                    finally:
                        state["training_recording"] = False
                    del capture
                    gc.collect()
                if list(scratch.iterdir()):
                    raise ValueError("decoded capture spool escaped optimizer update")
                coverage[case["id"]] += 8
                append_jsonl(output / "gradient-records.jsonl", {
                    "step": step, "epoch": epoch_index, "document_index": document_index,
                    "case_id": case["id"], **record,
                })
                json_write(output / "training-progress.json", {
                    "step": step, "epoch": epoch_index,
                    "total_supervised_questions": sum(coverage.values()), "coverage": coverage,
                })
                if step % 128 == 0:
                    admission(f"before-checkpoint-{step:05d}")
                    checkpoint = output / f"step-{step:05d}.pt"
                    checkpoint_sha = save_checkpoint_exclusive(
                        exp, checkpoint, step, CHECKPOINT_MAX_BYTES,
                    )
                    checkpoints_remaining -= 1
                    memory_context.update(case_id=None)
                    label = f"selection-step-{step:05d}-mapped"
                    mapped = measure(label, "mapped")
                    candidates.append({
                        "step": step, "path": str(checkpoint), "sha256": checkpoint_sha,
                        "accuracy": mapped["accuracy"],
                        "mean_gold_first_token_nll": mapped["mean_gold_first_token_nll"],
                    })
                    json_write(output / "selection-candidates.json", candidates)
        if (step != 512 or set(coverage.values()) != {16}
                or sum(coverage.values()) != 4096 or checkpoints_remaining != 0):
            raise ValueError("training update/question coverage changed")
        selection = select_candidate(candidates)
        selection.update(rule="accuracy, then NLL; baseline wins exact tie; earliest exact tie",
                         frozen_before_controls=True)
        json_write(output / "selection-frozen.json", selection)
        selection_sha = file_sha(output / "selection-frozen.json")
        del optimizer
        cleanup("after-training")

        load_evaluation_checkpoint(Path(selection["path"]))
        for arm in ("native", "split_native", "wrong_native", "targetzero", "no_context"):
            memory_context.update(step=selection["step"], case_id=None)
            measure(f"reference-{arm}", arm)
        load_evaluation_checkpoint(validated["checkpoint"])
        for arm in ("wrong_source", "sourcezero"):
            memory_context.update(step=0, case_id=None)
            measure(f"baseline-{arm}", arm)
        load_evaluation_checkpoint(Path(selection["path"]))
        for arm in ("wrong_source", "sourcezero"):
            memory_context.update(step=selection["step"], case_id=None)
            measure(f"selected-{arm}", arm)
        if file_sha(output / "selection-frozen.json") != selection_sha:
            raise ValueError("selection changed during controls")
        if sum(len(value["rows"]) for value in measurements.values()) != 14336:
            raise ValueError("unique development measurement accounting changed")
        if tuple(measurements) != tuple(validated["scorer_module"].measurement_labels()):
            raise ValueError("development measurement labels/order changed")
        reuse = validated["scorer_module"].expected_reuse(selection["step"])
        json_write(output / "measurement-reuse.json", reuse)
        score = validated["scorer_module"].score_development(
            dev, measurements, selected_step=selection["step"], reuse=reuse,
        )
        json_write(output / "development-score.json", score)
        if any(parameter.requires_grad or parameter.grad is not None
               for parameter in base_parameters) or [p._version for p in base_parameters] != base_versions:
            raise ValueError("base model parameters changed during training/evaluation")
        if file_sha(validated["checkpoint"]) != checkpoint_before:
            raise ValueError("original v8 checkpoint changed")
        admission("final")
        return {"stage": "training-development", "steps": 512,
                "supervised_questions": 4096, "unique_development_rows": 14336,
                "selected_step": selection["step"], "selection_sha256": selection_sha,
                "development_only": True, "quality_certified": False}
    finally:
        for handle in handles:
            handle.remove()
        if scratch.exists() and not any(scratch.iterdir()):
            scratch.rmdir()
def execute_stage(output: Path, operation: Callable[[], dict[str, Any]]) -> int:
    output.mkdir(parents=True, exist_ok=False)
    json_write(output / "RUN.json", {"stage": "training", "pid": os.getpid()})
    try:
        result = operation()
        json_write(output / "DONE.json", result)
        json_write(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        failure: dict[str, Any] = {
            "stage": "training", "error": repr(error), "traceback": traceback.format_exc(),
        }
        committed = _committed_checkpoint_failure(error)
        if committed is not None:
            failure["committed_checkpoint"] = committed
        json_write(output / "FAILED.json", failure)
        json_write(output / "exit.json", {"status": "failed", "exit_code": 1})
        return 1


def _completed(path: Path) -> bool:
    try:
        record = json.loads((path / "exit.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return ((path / "DONE.json").is_file() and record == {"exit_code": 0, "status": "done"})


def _admit_resources(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    free_disk = shutil.disk_usage(output.parent if output.parent.exists() else ROOT).free
    required = protocol["training_storage_budget"]["phase_peak_bytes"]
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None:
        raise RuntimeError("could not parse memory_pressure -Q")
    free_memory = int(match.group(1))
    if free_disk < required or free_memory < protocol["min_memory_free_percent"]:
        raise RuntimeError(f"training admission failed: free={free_disk}/{required}, memory={free_memory}%")
    return {"disk_free_bytes": free_disk, "required_free_bytes": required,
            "memory_free_percent": free_memory}


def _reap_owned_process(process: Any) -> None:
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
    json_write(output / "RUN.json", {"pid": os.getpid(), "stage": "training-development"})
    admission = _admit_resources(protocol, output)
    json_write(output / "admission.json", admission)
    child = output / "training"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--protocol",
               str(protocol_path.resolve()), "--output", str(child), "--lock-fd", str(lock_fd)]
    environment = os.environ.copy()
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
    try:
        process = popen(command, cwd=ROOT, env=environment, pass_fds=(lock_fd,))
        try:
            code = process.wait(timeout=CHILD_TIMEOUT_SECONDS)
        except BaseException as error:
            _reap_owned_process(process)
            raise RuntimeError("training child timeout or wait failure") from error
        if code != 0 or not _completed(child):
            raise RuntimeError(f"training child lacks durable completion: {code}")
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
    validated = validate_protocol(protocol, args.output, output_may_exist=args.child)
    if args.validate_only:
        print(json.dumps({"valid": True, "gpu_used": False, "updates": 512,
                          "unique_development_rows": 14336}, sort_keys=True))
        return 0
    if args.lock_fd is None:
        raise ValueError("inherited canonical lock fd required")
    validated["probe"]._validated_lock_fd(protocol, args.lock_fd)
    if args.run:
        return orchestrate(args.protocol, protocol, args.output, args.lock_fd)
    return execute_stage(args.output, lambda: training_stage(protocol, validated, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
