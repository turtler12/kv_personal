#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Frozen-protocol preparation and fail-closed GPU benchmark scoring.

Preparation is CPU-only.  ``--run`` validates the immutable preparation and the
exclusive-job guard before importing any model code.  The measured driver is kept
separate so this file can be reviewed and tested without loading MPS models.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARMS = (
    "dense-sequential-cold",
    "sparse-sequential-cold",
    "sparse-overlap-cold",
    "dense-metadata-hit",
    "sparse-metadata-hit",
)
CONTROLS = (
    "mapped", "native", "split_native", "wrong_native", "no_context",
    "sourcezero", "targetzero", "wrongsource",
)
OPTIMIZED_ARMS = ARMS[1:]
BUCKETS = (256, 512, 1024)
DEFAULT_BINDINGS = {
    "benchmark_gpu": Path(__file__).resolve(),
    "benchmark_gpu_tests": HERE / "test_benchmark_gpu.py",
    "length_protocol": ROOT / "results/cross-family-20260925/length-sweep-v1/protocol.json",
    "length_runner": ROOT / "results/cross-family-20260925/length-sweep-v1/run.py",
    "length_cases": ROOT / "results/cross-family-20260925/mps-length-sweep-v1/frozen-protocol.json",
    "heldout_protocol": ROOT / "results/cross-family-20260925/mps-heldout-v3/frozen-protocol.json",
    "heldout_cases": ROOT / "results/cross-family-20260925/mps-heldout-v3/test-cases.json",
    "length_rows": ROOT / "results/cross-family-20260925/mps-length-sweep-v1/length-sweep-rows.jsonl",
    "heldout_rows": ROOT / "results/cross-family-20260925/mps-heldout-v3/heldout-rows.jsonl",
    "checkpoint": ROOT / "results/cross-family-20260925/mps-train-v8-lower-lr/best.pt",
    "archived_source": ROOT / "results/cross-family-20260925/mps-heldout-v3/execution-source.py",
    "archived_alignment": ROOT / "results/cross-family-20260925/mps-heldout-v3/execution-alignment.py",
    "archived_training": ROOT / "results/cross-family-20260925/mps-heldout-v3/execution-training.py",
    "archived_transport": ROOT / "results/cross-family-20260925/mps-heldout-v3/execution-transport.py",
    "fast_pipeline": ROOT / "research/router/research/real_kv_transfer/cross_family_fast_pipeline.py",
    "preprocessing": ROOT / "research/router/research/real_kv_transfer/cross_family_preprocessing.py",
    "sparse_alignment": ROOT / "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "dense_alignment": ROOT / "research/router/research/real_kv_transfer/cross_family_alignment.py",
}
FROZEN_SHA256 = {
    "length_protocol": "989aa5cc7f45990b31fb851e477b690eab3904d9bfa43560f02901075391cf4f",
    "length_cases": "989aa5cc7f45990b31fb851e477b690eab3904d9bfa43560f02901075391cf4f",
    "length_runner": "21bc76dd7299fb21d759c3f902c0adeb9459ff192bc971adf5b1b261d7c5a89b",
    "heldout_protocol": "67b3a195dc423c339500a88f8829d1b094470f12e39a1ddb91c4ad364dbf1537",
    "heldout_cases": "4f12652cd1ab0c627b9e68bdc6482d3c93cc6b79face0e202fe0847569ffe4b0",
    "length_rows": "a99f8ad4a95b96a9e2716c5b3a673b2920bfe4ccb7656a737faa6e5ab48cb56a",
    "heldout_rows": "aa58a70cf753bc3167ea3dee1021dcf35d0ee7c93d02b83ed3ad663e1d7422ff",
    "checkpoint": "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad",
    "archived_source": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "archived_alignment": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "dense_alignment": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "archived_training": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "archived_transport": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def balanced_orders(count: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    result: list[list[str]] = []
    while len(result) < count:
        block: list[str] = list(ARMS)
        rng.shuffle(block)
        rotations = list(range(len(block)))
        rng.shuffle(rotations)
        result.extend(block[n:] + block[:n] for n in rotations)
    return result[:count]


def prepare_protocol(output: Path, bindings: dict[str, Path] | None = None) -> dict[str, Any]:
    use_frozen_defaults = bindings is None
    paths = dict(DEFAULT_BINDINGS if use_frozen_defaults else bindings)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing frozen bindings: {missing}")
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        raise FileExistsError("prepared protocol already exists; do not overwrite it")
    if use_frozen_defaults:
        changed = [name for name, expected in FROZEN_SHA256.items()
                   if file_sha(paths[name]) != expected]
        if changed:
            raise ValueError(f"frozen source bindings changed: {changed}")
    length = json.loads(paths["length_cases"].read_text())
    heldout = json.loads(paths["heldout_cases"].read_text())
    if len(length.get("cases", [])) != 64 or len(heldout) != 192:
        raise ValueError("expected all 64 length probes and 192 original held-out cases")
    case_ids = [case["id"] for case in length["cases"] + heldout]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("length and held-out case identifiers must be globally unique")
    length_rows = [json.loads(line) for line in paths["length_rows"].read_text().splitlines()]
    heldout_rows = [json.loads(line) for line in paths["heldout_rows"].read_text().splitlines()]
    if use_frozen_defaults:
        if (sum(row["correct"] for row in heldout_rows if row["arm"] == "native") != 192
                or sum(row["correct"] for row in heldout_rows if row["arm"] == "mapped") != 187):
            raise ValueError("frozen held-out native/mapped baselines changed")
        expected_length_correct = {90: 16, 256: 11, 512: 11, 1024: 11}
        observed_length_correct = {
            bucket: sum(row["correct"] for row in length_rows
                        if row["arm"] == "mapped"
                        and row["bucket_target_tokens"] == bucket)
            for bucket in expected_length_correct
        }
        if observed_length_correct != expected_length_correct:
            raise ValueError("frozen mapped length baselines changed")
    historic_outputs = []
    for row in length_rows:
        historic_outputs.append({"case_id": row["case_id"], "control": row["arm"],
                                 "generated_ids": row["generated_tokens"],
                                 "eos": row["terminated_with_eos"], "answer": row["answer"]})
    heldout_control = {"mapped": "mapped", "native": "native",
                       "split_native": "split_native", "wrong_native": "wrong_native",
                       "no_context": "no_context", "zero": "targetzero",
                       "wrong_source": "wrongsource"}
    for row in heldout_rows:
        historic_outputs.append({"case_id": row["case"],
                                 "control": heldout_control[row["arm"]],
                                 "generated_ids": row["generated_tokens"],
                                 "eos": row["terminated"], "answer": row["answer"]})
    heldout_contract = json.loads(paths["heldout_protocol"].read_text())
    protocol = {
        "schema": "cache-alignment-gpu-benchmark/v1",
        "quality_certified": False,
        "training_allowed": False,
        "network_allowed": False,
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "excluded_warmups": length.get("warmups", []),
        "length_cases": length["cases"],
        "heldout_cases": heldout,
        "orders": balanced_orders(len(length["cases"]) + len(heldout), 20260928),
        "thresholds": {"first_logit_max_abs": 0.05, "kl_dense_to_optimized": 1e-5,
                       "paired_cold_overlap_ratio": 0.95},
        "historic_baselines": {"short_native_correct": "192/192",
                               "short_mapped_correct": "187/192",
                               "length_90_mapped": "16/16",
                               "length_256_512_1024_mapped_each": "11/16",
                               "long_qualified": False},
        "historic_outputs": historic_outputs,
        "execution_contract": {
            "max_new_tokens": 8,
            "source_dtype": heldout_contract["source_dtype"],
            "target_dtype": heldout_contract["target_dtype"],
            "source_attention": heldout_contract["source_attention"],
            "target_attention": heldout_contract["target_attention"],
        },
        "bindings": {name: {"path": str(path), "sha256": file_sha(path)}
                     for name, path in sorted(paths.items())},
        "timing_contract": {
            "warmups_excluded": True,
            "cache_clear_and_prepopulate_untimed": True,
            "mapped_controls_execute_actual_source_prefill": True,
            "native_and_no_context_are_unmodified_qwen_references": True,
            "synchronize_only_whole_first_logit_pipeline_boundaries": True,
            "metadata_hit_is_not_source_cache_hit": True,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    output.with_suffix(output.suffix + ".sha256").write_text(file_sha(output) + "\n")
    return protocol


def validate_prepared(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != file_sha(path):
        raise ValueError("prepared protocol hash is missing or changed")
    protocol = json.loads(path.read_text())
    if (protocol.get("schema") != "cache-alignment-gpu-benchmark/v1"
            or protocol.get("arms") != list(ARMS)
            or protocol.get("controls") != list(CONTROLS)
            or protocol.get("training_allowed") is not False):
        raise ValueError("prepared protocol contract changed")
    for name, binding in protocol["bindings"].items():
        path_value = Path(binding["path"])
        if not path_value.is_file() or file_sha(path_value) != binding["sha256"]:
            raise ValueError(f"frozen binding changed: {name}")
    return protocol


def assert_exclusive_gpu_job(processes: str | None = None) -> None:
    listing = processes
    if listing is None:
        listing = subprocess.check_output(["ps", "-axo", "pid=,ppid=,command="], text=True)
    conflicts = []
    markers = ("mesh_campaign", "cross_family_prefill", "benchmark_gpu.py --run",
               "length-sweep-v1/run.py",
               "run-multiquery-memory", "--device mps", "MPS_HIGH_WATERMARK",
               "AutoModelForCausalLM")
    parsed: list[tuple[int, int, str]] = []
    for line in listing.splitlines():
        fields = line.strip().split(maxsplit=2)
        if not fields or not fields[0].isdigit():
            continue
        if len(fields) >= 3 and fields[1].isdigit():
            parsed.append((int(fields[0]), int(fields[1]), fields[2]))
        else:  # Test/synthetic listings may omit PPID.
            parsed.append((int(fields[0]), 0, " ".join(fields[1:])))
    parents = {pid: ppid for pid, ppid, _ in parsed}
    excluded = {os.getpid()}
    cursor = os.getpid()
    while cursor in parents and parents[cursor] not in excluded:
        cursor = parents[cursor]
        excluded.add(cursor)
    excluded.add(os.getppid())
    for pid, _, command in parsed:
        if pid in excluded:
            continue
        if (pid == 24431 or any(marker in command for marker in markers)
                or ("benchmark_gpu.py" in command and "--run" in command)):
            conflicts.append(f"{pid} {command}")
    if conflicts:
        raise RuntimeError("exclusive MPS lane is occupied: " + " | ".join(conflicts))


def _errors(reference: list[float], actual: list[float]) -> tuple[float, float]:
    if len(reference) != len(actual) or not reference:
        raise ValueError("comparison vectors must have equal nonzero length")
    if not all(math.isfinite(value) for value in (*reference, *actual)):
        raise ValueError("comparison vectors must be finite")
    differences = [abs(a - b) for a, b in zip(reference, actual, strict=True)]
    return max(differences), math.sqrt(statistics.mean(value * value for value in differences))


@contextlib.contextmanager
def exclusive_run_lock(output: Path) -> Any:
    # One lane for every output. Keep the inode so waiting and new callers
    # cannot acquire locks on different files after an unlink.
    lock_path = HERE / ".mps-benchmark.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        stream.truncate()
        stream.write(f"{os.getpid()} {output}\n")
        stream.flush()
        yield
    finally:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def _kl(reference: list[float], actual: list[float]) -> float:
    import torch

    dense = torch.tensor(reference, dtype=torch.float32)
    optimized = torch.tensor(actual, dtype=torch.float32)
    if dense.shape != optimized.shape or dense.numel() == 0:
        raise ValueError("KL vectors must have equal nonzero shape")
    if not bool(torch.isfinite(dense).all() and torch.isfinite(optimized).all()):
        raise ValueError("KL vectors must be finite")
    dense_log = dense.log_softmax(-1)
    optimized_log = optimized.log_softmax(-1)
    value = torch.sum(dense_log.exp() * (dense_log - optimized_log))
    if not bool(torch.isfinite(value)):
        raise ValueError("KL result is non-finite")
    return max(0.0, float(value))


def _row_logits(row: dict[str, Any]) -> list[float]:
    values = row.get("first_logits")
    if isinstance(values, list):
        return [float(value) for value in values]
    evidence = row.get("logits_evidence")
    if not isinstance(evidence, str):
        raise ValueError("row lacks full first logits or logits evidence")
    path = Path(evidence)
    if file_sha(path) != row.get("logits_sha256"):
        raise ValueError("first-logit evidence hash changed")
    import torch

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    return loaded["first_logits"].float().flatten().tolist()


def _content_errors(
    dense: dict[str, Any], optimized: dict[str, Any], field: str
) -> tuple[float, float]:
    if isinstance(dense.get(field), list) and isinstance(optimized.get(field), list):
        return _errors(dense[field], optimized[field])
    maximum = optimized.get(f"{field}_max_abs")
    rms = optimized.get(f"{field}_rms")
    if not isinstance(maximum, (int, float)) or not isinstance(rms, (int, float)):
        raise ValueError(f"row lacks {field} comparison evidence")
    if not math.isfinite(maximum) or not math.isfinite(rms):
        raise ValueError(f"row has non-finite {field} comparison evidence")
    return float(maximum), float(rms)


def score_rows(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    evidence: list[dict[str, Any]] = []
    cases = protocol["length_cases"] + protocol["heldout_cases"]
    case_by_id = {case["id"]: case for case in cases}
    if len(case_by_id) != len(cases):
        errors.append("protocol case identifiers are not unique")
    expected_keys = {
        (case_id, control, arm)
        for case_id in case_by_id
        for control in CONTROLS
        for arm in ARMS
    }
    observed_keys = [
        (row.get("case_id"), row.get("control"), row.get("arm")) for row in rows
    ]
    if len(set(observed_keys)) != len(observed_keys):
        errors.append("duplicate benchmark rows")
    observed_set = set(observed_keys)
    missing = expected_keys.difference(observed_set)
    extra = observed_set.difference(expected_keys)
    if missing:
        errors.append(f"missing {len(missing)} expected benchmark rows")
    if extra:
        errors.append(f"found {len(extra)} unexpected benchmark rows")
    indexed = {key: row for key, row in zip(observed_keys, rows, strict=True)}
    for row in rows:
        latency = row.get("pipeline_ms")
        if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency <= 0:
            errors.append(f"non-positive or non-finite timing for {row.get('case_id')}")
    case_ids = list(case_by_id)
    for case_id in case_ids:
        case = case_by_id[case_id]
        for control in CONTROLS:
            dense = indexed.get((case_id, control, ARMS[0]))
            if dense is None:
                continue
            expected_gold = case.get("wrong_answer") if control in {"wrongsource", "wrong_native"} \
                else case.get("answer")
            if dense.get("gold") != expected_gold:
                errors.append(f"{case_id}/{control} has wrong frozen gold")
            expected_classification = (
                "counterfactual" if control in {"wrongsource", "wrong_native"}
                else "original"
            )
            if dense.get("control_classification") != expected_classification:
                errors.append(f"{case_id}/{control} has wrong control classification")
            expected_normalized = str(dense.get("answer", "")).lower().strip(". !\n")
            if dense.get("normalized") != expected_normalized:
                errors.append(f"{case_id}/{control} has inconsistent normalization")
            if dense.get("correct_original") != (
                dense.get("eos") is True and expected_normalized == case.get("answer")
            ):
                errors.append(f"{case_id}/{control} has wrong original classification")
            if dense.get("correct_counterfactual") != (
                dense.get("eos") is True and expected_normalized == case.get("wrong_answer")
            ):
                errors.append(f"{case_id}/{control} has wrong counterfactual classification")
            if control in {"mapped", "sourcezero", "targetzero", "wrongsource"}:
                trace = dense.get("target_forward_lengths")
                suffix_tokens = dense.get("suffix_tokens")
                if (not isinstance(trace, list) or not trace or trace[0] != suffix_tokens
                        or any(length != 1 for length in trace[1:])
                        or dense.get("target_prefix_forwarded") is not False):
                    errors.append(f"{case_id}/{control} replayed receiver prefix")
            for arm in OPTIMIZED_ARMS:
                optimized = indexed.get((case_id, control, arm))
                if optimized is None:
                    continue
                for field in (
                    "generated_ids", "eos", "answer", "normalized", "gold",
                    "correct_original", "correct_counterfactual", "control_classification",
                    "target_forward_lengths", "target_prefix_forwarded",
                ):
                    if optimized.get(field) != dense.get(field):
                        errors.append(f"{case_id}/{control}/{arm} differs in {field}")
                dense_logits = _row_logits(dense)
                optimized_logits = _row_logits(optimized)
                max_abs, _ = _errors(dense_logits, optimized_logits)
                kl = _kl(dense_logits, optimized_logits)
                item = {"case_id": case_id, "control": control, "arm": arm,
                        "first_logit_max_abs": max_abs, "kl_dense_to_optimized": kl,
                        "logits_sha256": optimized.get(
                            "logits_sha256", canonical_sha(optimized_logits)
                        )}
                for field in ("raw", "aligned", "mapped"):
                    item[f"{field}_max_abs"], item[f"{field}_rms"] = _content_errors(
                        dense, optimized, field
                    )
                evidence.append(item)
                if max_abs > 0.05 or kl > 1e-5:
                    errors.append(f"{case_id}/{control}/{arm} numerical gate failed")
    for historic in protocol.get("historic_outputs", []):
        dense = indexed.get((historic["case_id"], historic["control"], ARMS[0]))
        if dense is None:
            errors.append(
                f"missing dense historical comparison {historic['case_id']}/{historic['control']}"
            )
            continue
        for field in ("generated_ids", "eos", "answer"):
            if dense.get(field) != historic[field]:
                errors.append(
                    f"new dense differs from frozen row for "
                    f"{historic['case_id']}/{historic['control']}/{field}"
                )
    speed: dict[str, Any] = {}
    for bucket in BUCKETS:
        bucket_cases = [case["id"] for case in protocol["length_cases"]
                        if case.get("bucket_target_tokens") == bucket]
        ratios = []
        for case_id in bucket_cases:
            dense = indexed.get((case_id, "mapped", ARMS[0]))
            optimized = indexed.get((case_id, "mapped", "sparse-overlap-cold"))
            if dense is not None and optimized is not None and dense["pipeline_ms"] > 0:
                ratios.append(optimized["pipeline_ms"] / dense["pipeline_ms"])
        ratio = statistics.median(ratios) if ratios else None
        passed = len(ratios) == len(bucket_cases) and bool(bucket_cases) \
            and ratio is not None and ratio < 0.95
        speed[str(bucket)] = {"count": len(ratios), "median_paired_ratio": ratio,
                              "expected_count": len(bucket_cases), "passed": passed}
        if not passed:
            errors.append(f"bucket {bucket} speed gate failed")
    return {"schema": "cache-alignment-gpu-score/v1", "passed": not errors,
            "errors": errors, "speed": speed, "evidence": evidence,
            "rows_sha256": canonical_sha(rows),
            "historic_baselines": protocol["historic_baselines"]}


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _tensor_errors(reference: Any, actual: Any) -> tuple[float, float]:
    left = reference.detach().float().cpu()
    right = actual.detach().float().cpu()
    if left.shape != right.shape:
        raise ValueError("dense and optimized evidence tensor shapes differ")
    if left.numel() == 0:
        return 0.0, 0.0
    difference = (left - right).abs()
    return float(difference.max()), float(difference.square().mean().sqrt())


def _finalize_evidence(
    row: dict[str, Any], tensors: Any, dense_tensors: Any,
    evidence_directory: Path, evidence_name: str,
) -> dict[str, Any]:
    import torch

    for field, reference, actual in zip(
        ("raw", "aligned", "mapped"), dense_tensors[1:], tensors[1:], strict=True
    ):
        row[f"{field}_max_abs"], row[f"{field}_rms"] = _tensor_errors(reference, actual)
    evidence = evidence_directory / evidence_name
    torch.save({"first_logits": tensors[0]}, evidence)
    row["logits_evidence"] = str(evidence)
    row["logits_sha256"] = file_sha(evidence)
    return row


def validate_execution_args(args: Any, protocol: dict[str, Any], length: dict[str, Any]) -> None:
    contract = protocol["execution_contract"]
    # The archived source-model loader hardcodes BF16, independently of args.
    if contract["source_dtype"] != "bfloat16":
        raise ValueError("archived source model requires bfloat16")
    expected = {
        "device": "mps", "source": length["models"]["source"]["path"],
        "target": length["models"]["target"]["path"], "seed": length["seed"],
        "alignment": "overlap", "normalize_keys": False, "rank": 64,
        "max_new_tokens": contract["max_new_tokens"],
        "target_dtype": contract["target_dtype"], "attention": contract["target_attention"],
        "source_attention": contract["source_attention"],
    }
    mismatched = [name for name, value in expected.items() if getattr(args, name, None) != value]
    if mismatched:
        raise ValueError(f"runtime arguments differ from frozen protocol: {mismatched}")


def _execute_gpu(protocol: dict[str, Any], prepared_path: Path, output: Path) -> None:
    """Execute the reviewed resident-model benchmark; caller owns launch policy."""

    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if output.exists():
        raise FileExistsError("output exists; benchmark evidence is immutable")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    research = str(ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer.cross_family_fast_pipeline import mapped_prefill
    from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor

    runner = _load_module("cache_alignment_frozen_length_runner",
                          Path(protocol["bindings"]["length_runner"]["path"]))
    length_protocol_path = Path(protocol["bindings"]["length_protocol"]["path"])
    length_protocol = json.loads(length_protocol_path.read_text())
    runner.validate_protocol(length_protocol)
    output.mkdir(parents=True)
    snapshots = output / "snapshots"
    snapshots.mkdir()
    shutil.copy2(prepared_path, snapshots / "prepared-protocol.json")
    shutil.copy2(prepared_path.with_suffix(prepared_path.suffix + ".sha256"),
                 snapshots / "prepared-protocol.json.sha256")
    for name in ("benchmark_gpu", "fast_pipeline", "preprocessing", "sparse_alignment", "dense_alignment"):
        source = Path(protocol["bindings"][name]["path"])
        shutil.copy2(source, snapshots / f"{name}{source.suffix}")
    implementation = runner.load_archived_implementation(length_protocol)
    experiment_args = runner.experiment_args(length_protocol, output, "mps")
    validate_execution_args(experiment_args, protocol, length_protocol)
    exp = implementation.Experiment(experiment_args)
    exp.load(Path(protocol["bindings"]["checkpoint"]["path"]))
    runner.freeze_experiment(exp)
    source_fingerprint = canonical_sha(length_protocol["models"]["source"])
    target_fingerprint = canonical_sha(length_protocol["models"]["target"])
    preprocessors: dict[str, Any] = {}
    try:
        for alignment in ("dense", "sparse"):
            preprocessors[alignment] = PrefixPreprocessor(
                exp.source_tokenizer, exp.target_tokenizer,
                source_fingerprint=source_fingerprint, target_fingerprint=target_fingerprint,
                renderer_version="frozen-native-prefix/v1", alignment=alignment,
            )
        evidence_directory = output / "first-logits"
        evidence_directory.mkdir()
        rows_path = output / "raw-rows.jsonl"

        def run_arm(case: dict[str, Any], control: str, arm: str) -> tuple[dict[str, Any], Any]:
            alignment = "dense" if arm.startswith("dense-") else "sparse"
            preprocessor = preprocessors[alignment]
            prefix = case["wrong_prefix"] if control == "wrongsource" else case["prefix"]
            mapped_control = control in {"mapped", "sourcezero", "targetzero", "wrongsource"}
            result = None
            if mapped_control:
                preprocessor.clear()
                if not arm.endswith("-cold"):
                    preprocessor.prepare(prefix)
            exp.target_forward_lengths.clear()
            exp.sync()
            started = time.perf_counter()
            if mapped_control:
                pipeline_control = "mapped" if control == "wrongsource" else control
                result = mapped_prefill(
                    exp, implementation, preprocessor, prefix, case["suffix"],
                    overlap=arm == "sparse-overlap-cold", control=pipeline_control,
                )
                first_output = result.output
                tensors = (result.raw_content, result.aligned_content, result.mapped_content)
                suffix_tokens = result.suffix_tokens
            else:
                cache = None
                native = None
                if control == "native":
                    text = case["prefix"] + case["suffix"]
                elif control == "wrong_native":
                    text = case["wrong_prefix"] + case["suffix"]
                elif control == "no_context":
                    text = case["empty"]
                elif control == "split_native":
                    native = exp.target(
                        input_ids=exp.ids(exp.target_tokenizer, case["prefix"]),
                        use_cache=True, logits_to_keep=1,
                    )
                    cache = native.past_key_values
                    text = case["suffix"]
                else:
                    raise ValueError(f"unknown reference control: {control}")
                ids = exp.ids(exp.target_tokenizer, text)
                suffix_tokens = int(ids.shape[-1])
                first_output = exp.target(input_ids=ids, past_key_values=cache,
                                          use_cache=True, logits_to_keep=1)
                del ids, cache, native
                empty = torch.empty(0, dtype=torch.float32)
                tensors = (empty, empty, empty)
            exp.sync()
            pipeline_ms = (time.perf_counter() - started) * 1000.0
            first_logits = first_output.logits[:, -1].detach().float().cpu()
            generated: list[int] = []
            eos = False
            termination_ids = runner.eos_ids(exp.target)
            current = first_output
            token = None
            for index in range(exp.args.max_new_tokens):
                token = current.logits[:, -1].argmax(-1)
                if int(token) in termination_ids:
                    eos = True
                    break
                generated.append(int(token))
                if index + 1 < exp.args.max_new_tokens:
                    current = exp.target(input_ids=token[:, None],
                                         past_key_values=current.past_key_values,
                                         use_cache=True, logits_to_keep=1)
            answer = exp.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
            normalized = answer.lower().strip(". !\n")
            target_forward_lengths = exp.target_forward_lengths.copy()
            gold = case["wrong_answer"] if control in {"wrongsource", "wrong_native"} \
                else case["answer"]
            cpu_tensors = tuple(tensor.detach().float().cpu().clone() for tensor in tensors)
            row = {"case_id": case["id"], "bucket": case.get("bucket_target_tokens", 0),
                   "control": control, "arm": arm, "generated_ids": generated,
                   "eos": eos, "answer": answer, "normalized": normalized, "gold": gold,
                   "correct_original": eos and normalized == case["answer"],
                   "correct_counterfactual": eos and normalized == case["wrong_answer"],
                   "control_classification": (
                       "counterfactual" if control in {"wrongsource", "wrong_native"}
                       else "original"
                   ),
                   "pipeline_ms": pipeline_ms, "suffix_tokens": suffix_tokens,
                   "target_forward_lengths": target_forward_lengths,
                   "target_prefix_forwarded": control in {
                       "native", "split_native", "wrong_native"
                   }}
            del current, first_output, tensors
            if token is not None:
                del token
            if result is not None:
                del result
            torch.mps.empty_cache()
            return row, (first_logits, *cpu_tensors)

        heldout_protocol = json.loads(
            Path(protocol["bindings"]["heldout_protocol"]["path"]).read_text()
        )
        heldout_cases = protocol["heldout_cases"]
        if any(not {"empty", "wrong_prefix", "wrong_answer"} <= set(case)
               for case in heldout_cases):
            regenerated = implementation.make_cases(
                exp.target_tokenizer, heldout_protocol["test_generator_seed"],
                heldout_protocol["test_count"], 8,
            )
            by_id = {case["id"]: case for case in regenerated}
            heldout_cases = [{**case, **{key: by_id[case["id"]][key]
                                        for key in ("empty", "wrong_prefix", "wrong_answer")}}
                             for case in heldout_cases]
        cases = protocol["length_cases"] + heldout_cases
        with torch.inference_mode():
            for warmup in protocol["excluded_warmups"]:
                for arm in ARMS:
                    run_arm(warmup, "mapped", arm)
            all_rows: list[dict[str, Any]] = []
            for case_index, case in enumerate(cases):
                for control in CONTROLS:
                    rows_by_arm: dict[str, dict[str, Any]] = {}
                    dense_tensors = None
                    pending: dict[str, Path] = {}

                    for arm in protocol["orders"][case_index]:
                        row, tensors = run_arm(case, control, arm)
                        if arm == ARMS[0]:
                            dense_tensors = tensors
                            rows_by_arm[arm] = _finalize_evidence(
                                row, tensors, dense_tensors, evidence_directory,
                                f"{case_index:04d}-{control}-{arm}.pt",
                            )
                            for pending_arm, pending_path in list(pending.items()):
                                saved = torch.load(
                                    pending_path, map_location="cpu", weights_only=True
                                )
                                rows_by_arm[pending_arm] = _finalize_evidence(
                                    saved["row"], saved["tensors"], dense_tensors,
                                    evidence_directory,
                                    f"{case_index:04d}-{control}-{pending_arm}.pt",
                                )
                                pending_path.unlink()
                                del saved
                            pending.clear()
                        elif dense_tensors is None:
                            pending_path = output / f".pending-{case_index}-{control}-{arm}.pt"
                            torch.save({"row": row, "tensors": tensors}, pending_path)
                            pending[arm] = pending_path
                        else:
                            rows_by_arm[arm] = _finalize_evidence(
                                row, tensors, dense_tensors, evidence_directory,
                                f"{case_index:04d}-{control}-{arm}.pt",
                            )
                        del tensors
                    if pending or dense_tensors is None:
                        raise RuntimeError("balanced arm order did not execute dense reference")
                    for arm in ARMS:
                        row = rows_by_arm[arm]
                        all_rows.append(row)
                        with rows_path.open("a") as stream:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                    del rows_by_arm, dense_tensors
        report = score_rows(all_rows, protocol)
        (output / "score.json").write_text(json.dumps(report, indent=2) + "\n")
        marker = "DONE.json" if report["passed"] else "FAILED.json"
        (output / marker).write_text(json.dumps({"passed": report["passed"],
                                                 "rows": len(all_rows)}) + "\n")
        if not report["passed"]:
            raise RuntimeError("benchmark preservation or speed gates failed")
    except BaseException as exc:
        (output / "FAILED.json").write_text(json.dumps({
            "passed": False, "error_type": type(exc).__name__, "error": str(exc)
        }, indent=2) + "\n")
        raise
    finally:
        for preprocessor in preprocessors.values():
            preprocessor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare_protocol(args.protocol)
        return
    protocol = validate_prepared(args.protocol)
    if args.score:
        if args.rows is None or args.output is None:
            parser.error("--score requires --rows and --output")
        rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
        report = score_rows(rows, protocol)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        raise SystemExit(0 if report["passed"] else 1)
    if args.output is None:
        parser.error("--run requires --output")
    with exclusive_run_lock(args.output):
        assert_exclusive_gpu_job()
        try:
            _execute_gpu(protocol, args.protocol, args.output)
        except BaseException as exc:
            if args.output.exists() and not (args.output / "FAILED.json").exists():
                (args.output / "FAILED.json").write_text(json.dumps({
                    "passed": False, "error_type": type(exc).__name__, "error": str(exc)
                }, indent=2) + "\n")
            raise


if __name__ == "__main__":
    main()
