#!/usr/bin/env python3
"""Memory-lifecycle repair with verified existing captures and unchanged curriculum."""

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
SCHEMA = "cross-family-long-context-training/v2"
BUCKETS = (90, 256, 512, 1024)
V8_SHA256 = "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad"
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
OLD_DRIVER_SHA256 = "93ee29255108d652d8a5f9f6d8703c83c14efa1446940cb43130d4c1a3f8b6cd"
TRAINING = {
    "steps": 512,
    "epochs": 4,
    "documents": 128,
    "questions_per_step": 8,
    "total_supervised_questions": 4096,
    "eval_every": 128,
    "lr": 1e-5,
    "adamw_eps": 1e-6,
    "weight_decay": 0.001,
    "mse_weight": 0.05,
    "max_grad_norm": 1.0,
    "target_dtype": "float16",
    "target_attention": "eager",
    "source_attention": "sdpa",
    "alignment": "overlap",
    "rank": 64,
    "memory_fraction": 0.75,
}
PREREQUISITE_KEYS = {
    "completion_review",
    "observation",
    "parent_exit",
    "child_exit",
    "process_release",
}
MIN_DISK_FREE_BYTES = 30 * 1024**3
MIN_MEMORY_FREE_PERCENT = 70
STAGE_TIMEOUTS_SECONDS = {"capture": 3600, "training": 43200}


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


def _support() -> tuple[ModuleType, ModuleType, ModuleType]:
    return (
        load_module("training_probe_ro", HERE.parent / "memory_probe.py"),
        load_module("training_data", HERE / "curriculum_data.py"),
        load_module("training_micro", HERE / "microbatch_training_v2.py"),
    )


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
    expanded: list[dict[str, Any]],
) -> None:
    if (len(train), len(dev), len(expanded)) != (128, 32, 256):
        raise ValueError("wrong case counts")
    for label, cases, per_bucket in (
        ("train", train, 32),
        ("dev", dev, 8),
        ("expanded", expanded, 64),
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
    dev_ids = {case["id"] for case in dev}
    groups: dict[str, set[int]] = {}
    for case in expanded:
        base, index = case.get("evaluation_base_id"), case.get("evaluation_query_index")
        if (
            not isinstance(base, str)
            or base not in dev_ids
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
        len(base_buckets) != 32
        or any(buckets != set(BUCKETS) for buckets in base_buckets.values())
        or len(set(base_hashes.values())) != 32
    ):
        raise ValueError("training factual identity matrix invalid")


def validate_epoch_order(order: list[list[int]], count: int = 128) -> None:
    if len(order) != 4 or any(
        len(epoch) != count or set(epoch) != set(range(count)) for epoch in order
    ):
        raise ValueError("epochs not permutations")


def make_epoch_order(count: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed + 100)
    result = []
    for _ in range(4):
        epoch = list(range(count))
        rng.shuffle(epoch)
        result.append(epoch)
    validate_epoch_order(result, count)
    return result


def validate_stage_timeouts(value: Any) -> None:
    if value != STAGE_TIMEOUTS_SECONDS:
        raise ValueError("stage timeouts changed")


def validate_protocol(
    protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False
) -> dict[str, Any]:
    old_driver = _direct_binding(protocol.get("old_driver"), "old driver")
    if (
        old_driver != HERE.parent / "memory_probe.py"
        or file_sha(old_driver) != OLD_DRIVER_SHA256
    ):
        raise ValueError("old driver changed")
    probe, data, micro = _support()
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("development_only") is not True
        or protocol.get("quality_certified") is not False
    ):
        raise ValueError("protocol status invalid")
    if protocol.get("training") != TRAINING:
        raise ValueError("training schedule changed")
    if protocol.get("seed") != 20261003:
        raise ValueError("seed changed")
    disk_minimum = protocol.get("min_disk_free_bytes")
    memory_minimum = protocol.get("min_memory_free_percent")
    if (
        isinstance(disk_minimum, bool)
        or not isinstance(disk_minimum, int)
        or disk_minimum < MIN_DISK_FREE_BYTES
        or isinstance(memory_minimum, bool)
        or not isinstance(memory_minimum, int)
        or not MIN_MEMORY_FREE_PERCENT <= memory_minimum <= 100
    ):
        raise ValueError("resource admission bounds changed")
    expected = {
        "launcher": Path(__file__).resolve(),
        "old_driver": HERE.parent / "memory_probe.py",
        "curriculum_data": HERE / "curriculum_data.py",
        "microbatch_training": HERE / "microbatch_training_v2.py",
        "capture_reuse": HERE / "capture_reuse.py",
        "sustained_execution": HERE / "sustained_execution.py",
        "scorer": HERE / "score_development.py",
        "frozen_helper": ROOT / "results/cross-family-20260925/length-sweep-v1/run.py",
    }
    for label, path in expected.items():
        if _bound(probe, protocol.get(label), label) != path:
            raise ValueError(f"{label} path changed")
    implementation = protocol.get("implementation_files")
    if not isinstance(implementation, list) or len(implementation) != 4:
        raise ValueError("implementation bindings missing")
    observed = {}
    for i, binding in enumerate(implementation):
        path = _bound(probe, binding, f"implementation {i}")
        observed[path.name] = binding["sha256"]
    if observed != IMPLEMENTATION_SHAS:
        raise ValueError("implementation changed")
    checkpoint = _bound(probe, protocol.get("checkpoint"), "v8 checkpoint")
    if protocol["checkpoint"].get("step") != 512 or file_sha(checkpoint) != V8_SHA256:
        raise ValueError("v8 checkpoint changed")
    prerequisites = protocol.get("prerequisites")
    if not isinstance(prerequisites, dict) or set(prerequisites) != PREREQUISITE_KEYS:
        raise ValueError("microbatch prerequisite bindings invalid")
    evidence = {
        label: json.loads(_bound(probe, binding, label).read_text())
        for label, binding in prerequisites.items()
    }
    review = evidence["completion_review"]
    observation = evidence["observation"]
    training_result = observation.get("training_result", {})
    if (
        review.get("verdict") != "PASS_EXECUTION_MEMORY_ONLY"
        or review.get("observation_sha256")
        != prerequisites["observation"].get("sha256")
        or training_result.get("target_forwards") != 8
        or training_result.get("optimizer_steps") != 1
        or training_result.get("finite_grad_norm") is not True
        or observation.get("capture", {}).get("target_tokens", 0) < 1024
        or any(
            evidence[label].get("status") != "done"
            or evidence[label].get("exit_code") != 0
            for label in ("parent_exit", "child_exit")
        )
        or evidence["process_release"].get("all_owned_processes_exited") is not True
    ):
        raise ValueError("passing microbatch execution-memory prerequisite required")
    models = protocol.get("models")
    if not isinstance(models, dict) or set(models) != {"source", "target"}:
        raise ValueError("models invalid")
    for label, model in models.items():
        _validate_model(probe, label, model)
    required_data = {
        "manifest",
        "train_cases",
        "dev_cases",
        "expanded_dev",
        "expanded_dev_audit",
    }
    bindings = protocol.get("data")
    if not isinstance(bindings, dict) or set(bindings) != required_data:
        raise ValueError("data bindings invalid")
    paths = {
        label: _bound(probe, binding, label) for label, binding in bindings.items()
    }
    train, dev, expanded = (
        json.loads(paths[name].read_text())
        for name in ("train_cases", "dev_cases", "expanded_dev")
    )
    validate_case_schedule(train, dev, expanded)
    data_manifest = json.loads(paths["manifest"].read_text())
    if (
        data_manifest.get("schema") != "cross-family-long-context-curriculum/v1"
        or data_manifest.get("cases", {}).get("train-cases.json")
        != bindings["train_cases"].get("sha256")
        or data_manifest.get("cases", {}).get("dev-cases.json")
        != bindings["dev_cases"].get("sha256")
        or data_manifest.get("tokenizers", {}).get("source", {}).get("path")
        != models["source"]["path"]
        or data_manifest.get("tokenizers", {}).get("target", {}).get("path")
        != models["target"]["path"]
    ):
        raise ValueError("curriculum data manifest identity invalid")
    expanded_audit = json.loads(paths["expanded_dev_audit"].read_text())
    if (
        expanded_audit.get("schema")
        != "long-context-expanded-development-data-audit/v2"
        or expanded_audit.get("count") != 256
        or expanded_audit.get("all_target_suffix_token_counts_correct") is not True
        or expanded_audit.get("cases", {}).get("sha256")
        != bindings["expanded_dev"].get("sha256")
    ):
        raise ValueError("expanded development v2 audit invalid")
    lock_path = probe.resolve(protocol.get("lock_path", ""))
    lock_stat = lock_path.stat()
    if lock_path != ROOT / probe.CANONICAL_LOCK or (
        protocol.get("lock_device"),
        protocol.get("lock_inode"),
    ) != (lock_stat.st_dev, lock_stat.st_ino):
        raise ValueError("canonical lock changed")
    timeouts = protocol.get("stage_timeouts_seconds")
    validate_stage_timeouts(timeouts)
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive output exists")
    validated = {
        "probe": probe,
        "data_module": data,
        "micro_module": micro,
        "scorer_module": load_module("training_scorer", expected["scorer"]),
        "sustained_module": load_module("training_sustained", expected["sustained_execution"]),
        "paths": paths,
        "train": train,
        "dev": dev,
        "expanded": expanded,
        "checkpoint": checkpoint,
        "models": models,
    }
    reuse = protocol.get("capture_reuse_inputs")
    if not isinstance(reuse, dict) or set(reuse) != {"root", "bindings"}:
        raise ValueError("capture reuse inputs missing")
    capture_root = (ROOT / reuse["root"]).resolve()
    if capture_root != HERE / "mps-v1" / "capture":
        raise ValueError("capture reuse must name the verified original capture")
    reuse_module = load_module("training_capture_reuse", expected["capture_reuse"])
    receipt = reuse_module.validate_reusable_capture(
        capture_root=capture_root,
        expected_case_ids=[case["id"] for case in train],
        geometry=_capture_geometry(validated),
        expected_identity={
            "source": models["source"]["path"],
            "target": models["target"]["path"],
            "train_cases_sha256": canonical_sha(train),
            "checkpoint_sha256": V8_SHA256,
            "alignment": "overlap",
            "source_attention": "sdpa",
        },
        expected_bindings=reuse["bindings"],
        binding_root=ROOT,
    )
    validated["capture_reuse_root"] = capture_root
    validated["capture_reuse_receipt"] = receipt
    return validated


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


def capture_stage(
    protocol: dict[str, Any], validated: dict[str, Any], output: Path
) -> dict[str, Any]:
    del protocol
    receipt = validated["capture_reuse_receipt"]
    json_write(output / "capture-reuse-receipt.json", receipt)
    return {
        "stage": "capture",
        "captures": 128,
        "reused": True,
        "source_capture_root": str(validated["capture_reuse_root"]),
        "manifest_sha256": file_sha(validated["capture_reuse_root"] / "capture-manifest.json"),
        "receipt_sha256": file_sha(output / "capture-reuse-receipt.json"),
        "gpu_used": False,
    }


def _capture_sequence(
    validated: dict[str, Any], capture_output: Path
) -> tuple[Any, list[dict[str, Any]]]:
    data = validated["data_module"]
    path = capture_output / "capture-manifest.json"
    done = json.loads((capture_output / "DONE.json").read_text())
    if done.get("manifest_sha256") != file_sha(path):
        raise ValueError("capture manifest differs from durable capture completion")
    manifest = json.loads(path.read_text())
    entries = manifest["captures"]
    if len(entries) != 128:
        raise ValueError("capture count changed")
    geometry = _capture_geometry(validated)
    for entry, case in zip(entries, validated["train"], strict=True):
        if (
            entry.get("case_id") != case["id"]
            or entry.get("source_tokens") != case["source_prefix_tokens"]
            or entry.get("target_tokens") != case["target_prefix_tokens"]
        ):
            raise ValueError("capture token metadata changed")
    expected_identity = {
        "source": validated["models"]["source"]["path"],
        "target": validated["models"]["target"]["path"],
        "train_cases_sha256": canonical_sha(validated["train"]),
        "checkpoint_sha256": V8_SHA256,
        "alignment": "overlap",
        "source_attention": "sdpa",
    }
    if manifest.get("identity") != expected_identity:
        raise ValueError("capture identity changed")
    sequence = data.DiskCaptureSequence(
        path, expected_case_ids=[c["id"] for c in validated["train"]], geometry=geometry
    )
    return sequence, entries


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


def load_verified_capture(
    sequence: Any, entries: list[dict[str, Any]], capture_output: Path, index: int
) -> dict[str, Any]:
    entry = entries[index]
    path = capture_output / entry["path"]
    if path.stat().st_size != entry["bytes"] or file_sha(path) != entry["sha256"]:
        raise ValueError(f"capture shard changed on access: {index}")
    return sequence[index]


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


def validate_selection_evaluation(
    cases: list[dict[str, Any]], rows_path: Path, forwards: list[dict[str, Any]]
) -> None:
    rows = read_jsonl(rows_path)
    by_id = {case["id"]: case for case in cases}
    if len(rows) != 256 or {row.get("case") for row in rows} != set(by_id):
        raise ValueError("selection development coverage invalid")
    expected_forwards: list[int] = []
    initial_cache_lengths: list[tuple[int, int]] = []
    for row in rows:
        case = by_id[row["case"]]
        lengths = row.get("target_forward_lengths")
        suffix = case.get("target_suffix_tokens")
        if (
            row.get("arm") != "mapped"
            or row.get("target_context_prefilled") is not False
            or row.get("target_prefix_tokens") != case.get("target_prefix_tokens")
            or row.get("target_input_tokens") != suffix
            or not isinstance(lengths, list)
            or not lengths
            or lengths[0] != suffix
            or any(length != 1 for length in lengths[1:])
        ):
            raise ValueError("selection evaluation was not declared suffix-only")
        initial_cache_lengths.append(
            (len(expected_forwards), case["target_prefix_tokens"])
        )
        expected_forwards.extend(lengths)
    if [row["input_tokens"] for row in forwards] != expected_forwards or any(
        row["batch_size"] != 1
        or row["has_past_key_values"] is not True
        or not isinstance(row["cache_length"], int)
        or row["cache_length"] <= 0
        for row in forwards
    ):
        raise ValueError("selection cache hook audit invalid")
    if any(
        forwards[index]["cache_length"] != expected
        for index, expected in initial_cache_lengths
    ):
        raise ValueError("selection cache length differs from declared prefix")


def evaluate_four_arms(
    exp: Any,
    cases: list[dict[str, Any]],
    label: str,
    data: ModuleType,
    audit: list[dict[str, Any]],
    state: dict[str, str],
    after_arm: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    combined = {}
    combined_rows = exp.args.output / f"{label}-combined-rows.jsonl"
    for external in ("native", "mapped", "wrong_source", "sourcezero"):
        state.update(stage=label, arm=external)
        internal = "mapped" if external == "sourcezero" else external
        audit_start = len(audit)
        context = (
            data.source_zero_before_mapper(exp)
            if external == "sourcezero"
            else nullcontext()
        )
        with context:
            combined[external] = exp.evaluate(
                cases, f"{label}-{external}", (internal,)
            )[internal]
        raw_path = exp.args.output / f"{label}-{external}-rows.jsonl"
        for line in raw_path.read_text().splitlines():
            raw = json.loads(line)
            append_jsonl(
                combined_rows,
                {
                    **raw,
                    "raw_arm": raw.get("arm"),
                    "arm": external,
                    "checkpoint_label": label,
                },
            )
        if external == "sourcezero" and (
            len(audit) - audit_start != len(cases)
            or any(row["adapter_input_abs_max"] != 0 for row in audit[audit_start:])
        ):
            raise ValueError("sourcezero adapter input invalid")
        if after_arm is not None:
            after_arm(f"{label}-{external}")
    combined.update(development_only=True, quality_certified=False)
    json_write(exp.args.output / f"{label}-combined-summary.json", combined)
    return combined


def validate_target_forwards(rows: list[dict[str, Any]]) -> None:
    suffix_rows = [row for row in rows if row["arm"] != "native"]
    if not suffix_rows or any(
        row["batch_size"] != 1
        or row["has_past_key_values"] is not True
        or not isinstance(row["cache_length"], int)
        or row["cache_length"] <= 0
        or row["input_tokens"] >= row["cache_length"]
        for row in suffix_rows
    ):
        raise ValueError("target suffix/cache audit invalid")


def validate_source_forwards(rows: list[dict[str, Any]]) -> None:
    if not rows or any(
        row["arm"] == "native" or row["batch_size"] != 1 or row["input_tokens"] <= 0
        for row in rows
    ):
        raise ValueError("source-only forward audit invalid")


def training_stage(
    protocol: dict[str, Any],
    validated: dict[str, Any],
    output: Path,
    capture_output: Path,
) -> dict[str, Any]:
    import torch

    torch.mps.set_per_process_memory_fraction(0.75)
    probe, data, micro = (
        validated["probe"],
        validated["data_module"],
        validated["micro_module"],
    )
    helper = probe.load_helper(_bound(probe, protocol["frozen_helper"], "helper"))
    implementation = helper.load_archived_implementation(protocol)
    exp = _experiment(protocol, output, implementation)
    exp.load(validated["checkpoint"])
    captures, capture_entries = _capture_sequence(validated, capture_output)
    if any(
        p.requires_grad
        for model in (exp.source, exp.target)
        for p in model.parameters()
    ):
        raise ValueError("base model trainable")
    train, dev = validated["train"], validated["expanded"]
    merge_seen_provenance(exp, implementation, train + dev)
    target_forwards: list[dict[str, Any]] = []
    source_forwards: list[dict[str, Any]] = []
    forward_state = {"stage": "selection-baseline", "arm": "mapped"}
    memory_context: dict[str, Any] = {"step": 0, "case_id": None}

    def observe_memory(event: dict[str, Any]) -> None:
        torch.mps.synchronize()
        append_jsonl(output / "memory-events.jsonl", {
            **forward_state, **memory_context, **event,
            "observed_unix": time.time(),
            "current_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "recommended_max_bytes": torch.mps.recommended_max_memory(),
            "memory_fraction": 0.75,
            "sample_not_hardware_peak": True,
        })

    def cleanup(label: str) -> None:
        observe_memory({"event": label + ":before-cleanup"})
        gc.collect()
        micro.release_mps_memory(exp.device, observe_memory, label=label + ":after-cleanup")

    def target_pre(_module: Any, call_args: Any, call_kwargs: Any) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is None:
            return
        cache = call_kwargs.get("past_key_values")
        cache_length = None
        if cache is not None:
            cache_length = int(implementation.pairs(cache)[0][0].shape[-2])
        target_forwards.append(
            {
                **forward_state,
                "input_tokens": int(ids.shape[-1]),
                "batch_size": int(ids.shape[0]),
                "has_past_key_values": cache is not None,
                "cache_length": cache_length,
            }
        )
        append_jsonl(output / "target-forward-events.jsonl", target_forwards[-1])

    exp.target.register_forward_pre_hook(target_pre, with_kwargs=True)

    def source_pre(_module: Any, call_args: Any, call_kwargs: Any) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is not None:
            source_forwards.append(
                {
                    **forward_state,
                    "input_tokens": int(ids.shape[-1]),
                    "batch_size": int(ids.shape[0]),
                }
            )
            append_jsonl(output / "source-forward-events.jsonl", source_forwards[-1])

    exp.source.register_forward_pre_hook(source_pre, with_kwargs=True)
    order = make_epoch_order(128, protocol["seed"])
    json_write(
        output / "training-order.json",
        {
            "seed": protocol["seed"],
            "indices": order,
            "epochs": [[train[i]["id"] for i in epoch] for epoch in order],
        },
    )
    selection_start = len(target_forwards)
    selection_label = "selection-baseline-v8-mapped"
    cleanup("baseline:before-evaluation")
    baseline = exp.evaluate(dev, selection_label, ("mapped",))["mapped"]
    validate_selection_evaluation(
        dev,
        output / f"{selection_label}-rows.jsonl",
        target_forwards[selection_start:],
    )
    cleanup("baseline:after-evaluation")
    candidates = [
        {
            "step": 0,
            "path": str(validated["checkpoint"]),
            "accuracy": baseline["accuracy"],
            "mean_gold_first_token_nll": baseline["mean_gold_first_token_nll"],
        }
    ]
    optimizer = torch.optim.AdamW(
        exp.mapper.parameters(), lr=1e-5, weight_decay=0.001, eps=1e-6, foreach=False
    )
    coverage = {case["id"]: 0 for case in train}
    step = 0
    for epoch_index, epoch in enumerate(order):
        for document_index in epoch:
            step += 1
            case = train[document_index]
            questions = implementation.enumerate_training_questions(case)
            forward_state.update(stage=f"update-{step:05d}", arm="mapped")
            memory_context.update(step=step, case_id=case["id"])
            record = micro.microbatch_training_step(
                mapper=exp.mapper,
                target=exp.target,
                target_tokenizer=exp.target_tokenizer,
                capture=load_verified_capture(
                    captures, capture_entries, capture_output, document_index
                ),
                questions=questions,
                optimizer=optimizer,
                pack_teacher_forcing=implementation.pack_teacher_forcing,
                cache_from_content=implementation.cache_from_content,
                device=exp.device,
                normalize_keys=False,
                mse_weight=0.05,
                max_grad_norm=1.0,
                memory_observer=observe_memory,
            )
            coverage[case["id"]] += 8
            append_jsonl(
                output / "gradient-records.jsonl",
                {
                    "step": step,
                    "epoch": epoch_index + 1,
                    "document_index": document_index,
                    "case_id": case["id"],
                    **record,
                },
            )
            json_write(
                output / "training-progress.json",
                {
                    "step": step,
                    "epoch": epoch_index + 1,
                    "total_supervised_questions": sum(coverage.values()),
                    "coverage": coverage,
                },
            )
            if step == 129:
                expected_ids = [train[index]["id"] for index in order[0]]
                expected_ids.append(train[order[1][0]]["id"])
                execution = validated["sustained_module"].audit_sustained_execution(
                    output, validated["checkpoint"], expected_ids,
                    [case["id"] for case in dev],
                )
                execution["progress_snapshot"] = json.loads((output / "training-progress.json").read_text())
                execution["candidates_snapshot"] = json.loads((output / "selection-candidates.json").read_text())
                execution["append_only_binding_prefixes"] = ["gradients", "memory"]
                json_write(output / "sustained-execution-129.json", execution)
            if step % 128 == 0:
                checkpoint = output / f"step-{step:05d}.pt"
                exp.save(checkpoint, step)
                forward_state.update(stage=f"selection-{step:05d}", arm="mapped")
                memory_context.update(case_id=None)
                selection_start = len(target_forwards)
                selection_label = f"selection-step-{step:05d}-mapped"
                mapped = exp.evaluate(dev, selection_label, ("mapped",))["mapped"]
                validate_selection_evaluation(
                    dev,
                    output / f"{selection_label}-rows.jsonl",
                    target_forwards[selection_start:],
                )
                cleanup(f"selection-{step:05d}:after-evaluation")
                candidates.append(
                    {
                        "step": step,
                        "path": str(checkpoint),
                        "sha256": file_sha(checkpoint),
                        "accuracy": mapped["accuracy"],
                        "mean_gold_first_token_nll": mapped[
                            "mean_gold_first_token_nll"
                        ],
                    }
                )
                json_write(output / "selection-candidates.json", candidates)
    if step != 512 or set(coverage.values()) != {32} or sum(coverage.values()) != 4096:
        raise ValueError("coverage invalid")
    selection = select_candidate(candidates)
    selection.update(
        rule="accuracy, then NLL; baseline wins exact tie; earliest exact tie",
        frozen_before_controls=True,
    )
    json_write(output / "selection-frozen.json", selection)
    selection_hash = file_sha(output / "selection-frozen.json")
    del optimizer
    torch.mps.empty_cache()
    audit: list[dict[str, Any]] = []
    state = forward_state

    def mapper_pre(_module: Any, args: Any) -> None:
        if state["arm"] == "sourcezero":
            audit.append(
                {
                    "stage": state["stage"],
                    "adapter_input_abs_max": float(args[0].abs().max().item()),
                }
            )
            append_jsonl(output / "sourcezero-events.jsonl", audit[-1])

    exp.load(validated["checkpoint"])
    exp.mapper.register_forward_pre_hook(mapper_pre)
    memory_context.update(step=0, case_id=None)
    evaluate_four_arms(exp, dev, "controls-baseline-v8", data, audit, state, cleanup)
    exp.load(Path(selection["path"]))
    exp.mapper.register_forward_pre_hook(mapper_pre)
    memory_context.update(step=selection["step"])
    evaluate_four_arms(exp, dev, "controls-selected", data, audit, state, cleanup)
    if file_sha(output / "selection-frozen.json") != selection_hash:
        raise ValueError("selection changed during controls")
    json_write(output / "sourcezero-before-mapper.json", audit)
    validate_target_forwards(target_forwards)
    validate_source_forwards(source_forwards)
    json_write(output / "target-forward-audit.json", target_forwards)
    json_write(output / "source-forward-audit.json", source_forwards)
    development = validated["scorer_module"].score_development(
        dev,
        read_jsonl(output / "controls-baseline-v8-combined-rows.jsonl"),
        read_jsonl(output / "controls-selected-combined-rows.jsonl"),
    )
    json_write(output / "development-advancement.json", development)
    return {
        "stage": "training",
        "steps": 512,
        "supervised_questions": 4096,
        "selected_step": selection["step"],
        "selection_sha256": selection_hash,
        "development_count_gates_passed": development["development_count_gates_passed"],
        "development_only": True,
        "quality_certified": False,
    }


def execute_stage(
    stage: str, output: Path, operation: Callable[[], dict[str, Any]]
) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(output / "RUN.json", {"stage": stage, "pid": os.getpid()})
    try:
        result = operation()
        json_write(output / "DONE.json", result)
        json_write(
            output / "exit.json", {"stage": stage, "status": "done", "exit_code": 0}
        )
        return 0
    except BaseException as error:
        json_write(
            output / "FAILED.json",
            {"stage": stage, "error": repr(error), "traceback": traceback.format_exc()},
        )
        json_write(
            output / "exit.json", {"stage": stage, "status": "failed", "exit_code": 1}
        )
        return 1


def _completed(path: Path) -> bool:
    try:
        record = json.loads((path / "exit.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        (path / "DONE.json").is_file()
        and record.get("status") == "done"
        and record.get("exit_code") == 0
    )


def _admit_resources(protocol: dict[str, Any], output: Path) -> dict[str, int]:
    probe_path = output.parent if output.parent.exists() else ROOT
    free_disk = shutil.disk_usage(probe_path).free
    pressure = subprocess.run(
        ["memory_pressure", "-Q"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None:
        raise RuntimeError("could not parse memory_pressure -Q")
    free_memory = int(match.group(1))
    if free_disk < protocol["min_disk_free_bytes"]:
        raise RuntimeError(f"insufficient free disk: {free_disk} bytes")
    if free_memory < protocol["min_memory_free_percent"]:
        raise RuntimeError(f"insufficient free memory: {free_memory}%")
    return {
        "disk_free_bytes": free_disk,
        "memory_free_percent": free_memory,
        "minimum_disk_free_bytes": protocol["min_disk_free_bytes"],
        "minimum_memory_free_percent": protocol["min_memory_free_percent"],
    }


def orchestrate(
    protocol_path: Path,
    protocol: dict[str, Any],
    output: Path,
    lock_fd: int,
    child_call: Callable[[str, Path, int], int] | None = None,
    admission_check: Callable[
        [dict[str, Any], Path], dict[str, int]
    ] = _admit_resources,
) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(
        output / "RUN.json", {"pid": os.getpid(), "stages": ["capture", "training"]}
    )
    for stage in ("capture", "training"):
        stage_output = output / stage
        try:
            admission = admission_check(protocol, stage_output)
        except BaseException as error:
            json_write(
                output / "FAILED.json",
                {
                    "stage": stage,
                    "error": repr(error),
                    "remaining_stages_aborted": ["training"]
                    if stage == "capture"
                    else [],
                },
            )
            json_write(output / "exit.json", {"status": "failed", "exit_code": 1})
            return 1
        json_write(output / f"admission-{stage}.json", admission)
        if child_call is None:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                stage,
                "--protocol",
                str(protocol_path),
                "--output",
                str(output),
                "--lock-fd",
                str(lock_fd),
            ]
            try:
                code = subprocess.run(
                    command,
                    check=False,
                    pass_fds=(lock_fd,),
                    timeout=protocol["stage_timeouts_seconds"][stage],
                ).returncode
            except subprocess.TimeoutExpired:
                code = 124
        else:
            code = child_call(stage, stage_output, lock_fd)
        if code or not _completed(stage_output):
            json_write(
                output / "FAILED.json",
                {
                    "stage": stage,
                    "exit_code": code,
                    "remaining_stages_aborted": ["training"]
                    if stage == "capture"
                    else [],
                },
            )
            json_write(
                output / "exit.json", {"status": "failed", "exit_code": code or 1}
            )
            return code or 1
    json_write(
        output / "DONE.json",
        {
            "stages": ["capture", "training"],
            "development_only": True,
            "quality_certified": False,
        },
    )
    json_write(output / "exit.json", {"status": "done", "exit_code": 0})
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", choices=("capture", "training"))
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock-fd", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    protocol = json.loads(args.protocol.read_text())
    validated = validate_protocol(
        protocol, args.output, output_may_exist=args.child is not None
    )
    if args.validate_only:
        print(
            json.dumps(
                {"valid": True, "gpu_used": False, "stages": 2, "updates": 512},
                sort_keys=True,
            )
        )
        return 0
    if args.lock_fd is None:
        raise ValueError("inherited canonical lock fd required")
    validated["probe"]._validated_lock_fd(protocol, args.lock_fd)
    if args.run:
        return orchestrate(args.protocol, protocol, args.output, args.lock_fd)
    assert args.child is not None
    stage_output = args.output / args.child
    if args.child == "capture":
        return execute_stage(
            "capture",
            stage_output,
            lambda: capture_stage(protocol, validated, stage_output),
        )
    return execute_stage(
        "training",
        stage_output,
        lambda: training_stage(
            protocol, validated, stage_output, validated["capture_reuse_root"]
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
