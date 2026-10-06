# pyright: reportMissingImports=false
"""Development-only precision diagnostic for frozen 72B mapper checkpoints.

This script deliberately reads only the frozen development cases.  Its timing
fields are synchronized diagnostics and are not serving-latency measurements.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
import traceback
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from router.research.real_kv_transfer import cross_family_scale72
from router.research.real_kv_transfer.cross_family_optimized import (
    OptimizedSerialRuntime,
    SERIAL_VARIANTS,
    fold_mapper,
    mapper_precision,
)
from router.research.real_kv_transfer.cross_family_scale_eval import evaluate_one
from router.research.real_kv_transfer.cross_family_speed_experiments import (
    _EvaluationAdapter,
    _fingerprints,
)


SCHEMA_VERSION = "cross-family-scale72-precision-diagnostic/v1"
SOURCE_VERSION = "src-v4"
PAIRED_CASES_SHA256 = "1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1"
CHECKPOINTS = (
    {
        "name": "v4_step512",
        "campaign": "campaign-v4",
        "step": 512,
        "file": "step-00512.pt",
        "sha256": "f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e",
    },
    {
        "name": "v5_step384",
        "campaign": "campaign-v5",
        "step": 384,
        "file": "step-00384.pt",
        "sha256": "1c5251b00aaaea14b31e348fa5929395d1d5d894a49e1d229716918cd932ecc6",
    },
)
VARIANTS = (
    ("reference_fp32", "reference_fp32"),
    # The runtime has no folded-TF32 form. This is the existing unfused FP32
    # mapper under TF32 matmul policy, with optimized dense metadata/cache paths.
    ("optimized_tf32_dense_unfolded", "optimized_tf32"),
    ("optimized_bf16_dense_chunk8", "optimized_bf16_chunk8"),
    ("optimized_tf32_sparse_unfolded", "optimized_sparse_tf32"),
    ("optimized_bf16_sparse_chunk8", "optimized_sparse_bf16_chunk8"),
)
BUCKETS = (1024, 8192)
QUESTIONS_PER_BASE = 8
EXPECTED_REQUESTS = len(CHECKPOINTS) * len(VARIANTS) * len(BUCKETS) * QUESTIONS_PER_BASE


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_exclusive(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def tensor_range(tensor: torch.Tensor, *, chunk_elements: int = 4_000_000) -> dict[str, Any]:
    flat = tensor.detach().reshape(-1)
    minimum = math.inf
    maximum = -math.inf
    maximum_absolute = 0.0
    finite = True
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start : start + chunk_elements]
        finite = finite and bool(torch.isfinite(chunk).all().item())
        minimum = min(minimum, float(chunk.min().item()))
        maximum = max(maximum, float(chunk.max().item()))
        maximum_absolute = max(maximum_absolute, float(chunk.abs().max().item()))
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "finite": finite,
        "min": minimum,
        "max": maximum,
        "max_abs": maximum_absolute,
    }


def prediction_comparison(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    chunk_elements: int = 2_000_000,
) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise ValueError("prediction shapes differ")
    left = reference.detach().reshape(-1)
    right = candidate.detach().reshape(-1)
    count = left.numel()
    absolute_sum = 0.0
    squared_error_sum = 0.0
    reference_squared_sum = 0.0
    candidate_squared_sum = 0.0
    dot_sum = 0.0
    max_absolute = 0.0
    finite = True
    for start in range(0, count, chunk_elements):
        a = left[start : start + chunk_elements].float()
        b = right[start : start + chunk_elements].float()
        finite = finite and bool(torch.isfinite(b).all().item())
        difference = b - a
        absolute_sum += float(difference.abs().sum(dtype=torch.float64).item())
        squared_error_sum += float(difference.square().sum(dtype=torch.float64).item())
        reference_squared_sum += float(a.square().sum(dtype=torch.float64).item())
        candidate_squared_sum += float(b.square().sum(dtype=torch.float64).item())
        dot_sum += float((a * b).sum(dtype=torch.float64).item())
        max_absolute = max(max_absolute, float(difference.abs().max().item()))
        del a, b, difference
    rmse = math.sqrt(squared_error_sum / count)
    reference_rms = math.sqrt(reference_squared_sum / count)
    candidate_rms = math.sqrt(candidate_squared_sum / count)
    denominator = math.sqrt(reference_squared_sum * candidate_squared_sum)
    return {
        "shape": list(reference.shape),
        "candidate_finite": finite,
        "mean_absolute_error": absolute_sum / count,
        "max_absolute_error": max_absolute,
        "rmse": rmse,
        "reference_rms": reference_rms,
        "candidate_rms": candidate_rms,
        "relative_rmse": rmse / reference_rms if reference_rms else None,
        "cosine_similarity": dot_sum / denominator if denominator else None,
    }


def frozen_development_cases(root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    paths = {
        campaign: root / campaign / "development" / "paired-cases.json"
        for campaign in ("campaign-v4", "campaign-v5")
    }
    hashes = {campaign: sha(path) for campaign, path in paths.items()}
    if set(hashes.values()) != {PAIRED_CASES_SHA256}:
        raise ValueError(f"frozen development paired-case hashes differ: {hashes}")
    cases = read(paths["campaign-v5"])
    if not isinstance(cases, list) or len(cases) != 256:
        raise ValueError("frozen development diagnostic requires 256 paired cases")
    selected: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        bucket_cases = [case for case in cases if int(case.get("bucket", -1)) == bucket]
        if len(bucket_cases) != 64:
            raise ValueError(f"development bucket {bucket} does not contain 64 questions")
        base_id = bucket_cases[0].get("base_id")
        questions = [case for case in bucket_cases if case.get("base_id") == base_id]
        if len(questions) != QUESTIONS_PER_BASE:
            raise ValueError(f"first development base at {bucket} does not have eight questions")
        if len({case["prefix"] for case in questions}) != 1:
            raise ValueError("questions from one development base changed prefix")
        if [case["id"].rsplit("-q", 1)[-1] for case in questions] != [str(i) for i in range(8)]:
            raise ValueError("development questions are not the frozen q0..q7 order")
        selected.extend(questions)
    if len(selected) != 16 or len({case["id"] for case in selected}) != 16:
        raise ValueError("diagnostic case selection differs from the fixed 16 questions")
    return selected, hashes


def verify_source(root: Path) -> dict[str, Any]:
    source_root = root / SOURCE_VERSION
    manifest_path = source_root / "deployment-manifest.json"
    manifest = read(manifest_path)
    if manifest.get("version") != SOURCE_VERSION:
        raise ValueError("diagnostic requires immutable src-v4")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("src-v4 deployment manifest is invalid")
    actual = {name: sha(source_root / name) for name in files}
    if actual != files:
        raise ValueError("src-v4 source hashes differ from deployment manifest")
    imported = Path(cross_family_scale72.__file__).resolve()
    expected = (source_root / "research/router/research/real_kv_transfer/cross_family_scale72.py").resolve()
    if imported != expected:
        raise ValueError(f"cross_family_scale72 imported from {imported}, expected {expected}")
    return {
        "source_version": SOURCE_VERSION,
        "manifest_sha256": sha(manifest_path),
        "files": files,
    }


def checkpoint_state(root: Path, specification: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    campaign_root = root / specification["campaign"]
    checkpoint = campaign_root / "train/checkpoints" / specification["file"]
    if sha(checkpoint) != specification["sha256"]:
        raise ValueError(f"checkpoint hash differs for {specification['name']}")
    config_path = campaign_root / "config.json"
    config = read(config_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        int(state.get("step", -1)) != specification["step"]
        or state.get("source") != config.get("source")
        or state.get("target") != config.get("target")
        or int(state.get("rank", -1)) != int(config.get("rank", -2))
        or state.get("config") != config
    ):
        raise ValueError(f"checkpoint payload/config mismatch for {specification['name']}")
    return state, {
        **specification,
        "checkpoint_path": str(checkpoint),
        "config_path": str(config_path),
        "config_sha256": sha(config_path),
    }


@torch.no_grad()
def mapper_diagnostic(runtime: Any, cases: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "mapper": {
            "x_scale": tensor_range(runtime.mapper.x_scale),
            "y_scale": tensor_range(runtime.mapper.y_scale),
            "weight": tensor_range(runtime.mapper.weight),
            "bias": tensor_range(runtime.mapper.bias),
            "down": tensor_range(runtime.mapper.down),
            "up": tensor_range(runtime.mapper.up),
        },
        "folded": {},
        "predictions": {},
    }
    folded_modules: dict[str, Any] = {}
    for name, dtype, chunk_size in (
        ("fp32", torch.float32, 0),
        ("bf16_chunk8", torch.bfloat16, 8),
    ):
        folded = fold_mapper(runtime.mapper, dtype, layer_chunk_size=chunk_size)
        folded_modules[name] = folded
        result["folded"][name] = {
            field: tensor_range(getattr(folded, field))
            for field in (
                "linear_weight",
                "linear_bias",
                "down_weight",
                "down_bias",
                "up_weight",
            )
        }
    first_by_bucket = {bucket: next(case for case in cases if int(case["bucket"]) == bucket) for bucket in BUCKETS}
    for bucket, case in first_by_bucket.items():
        capture = runtime.capture_source(case["prefix"], instrument=False)
        with mapper_precision("fp32"):
            reference = runtime.mapper(capture.features)
        comparisons: dict[str, Any] = {}
        with mapper_precision("tf32"):
            candidate = runtime.mapper(capture.features)
        comparisons["unfolded_tf32"] = prediction_comparison(reference, candidate)
        del candidate
        for name, folded in folded_modules.items():
            if name == "fp32":
                with mapper_precision("fp32"):
                    candidate = folded(capture.features)
            else:
                candidate = folded(capture.features)
            comparisons[f"folded_{name}"] = prediction_comparison(reference, candidate)
            del candidate
        result["predictions"][str(bucket)] = {
            "case": case["id"],
            "source_tokens": int(capture.source_tokens),
            "target_tokens": int(capture.target_tokens),
            "comparisons_to_unfolded_fp32": comparisons,
        }
        del capture, reference
        torch.cuda.empty_cache()
    del folded_modules
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for checkpoint in (item["name"] for item in CHECKPOINTS):
        summaries[checkpoint] = {}
        for label, _ in VARIANTS:
            summaries[checkpoint][label] = {}
            for bucket in BUCKETS:
                selected = [
                    row
                    for row in rows
                    if row["checkpoint"] == checkpoint
                    and row["diagnostic_variant"] == label
                    and int(row["bucket"]) == bucket
                ]
                if len(selected) != QUESTIONS_PER_BASE:
                    raise ValueError("diagnostic result matrix is incomplete")
                summaries[checkpoint][label][str(bucket)] = {
                    "correct": sum(bool(row["correct"]) for row in selected),
                    "questions": len(selected),
                    "accuracy": sum(bool(row["correct"]) for row in selected) / len(selected),
                    "terminated": sum(bool(row["terminated"]) for row in selected),
                    "finite_logits": all(bool(row["finite_logits"]) for row in selected),
                }
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        if not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
            raise RuntimeError("diagnostic requires exactly CUDA_VISIBLE_DEVICES=0,1,2,3")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        if (root / "campaign-v4/final").exists() or (root / "campaign-v5/final").exists():
            raise RuntimeError("final evaluation must remain unused")
        source_provenance = verify_source(root)
        cases, paired_case_hashes = frozen_development_cases(root)
        public = read(root / "public-model-manifest.json")
        v5_config = read(root / "campaign-v5/config.json")
        source = Path(public["source"]["path"])
        target = Path(public["target"]["path"])
        if str(source) != v5_config.get("source") or str(target) != v5_config.get("target"):
            raise ValueError("public model manifest differs from frozen campaign config")
        runtime_args = Namespace(source=source, target=target, rank=int(v5_config["rank"]))
        runtime = cross_family_scale72._load_runtime(runtime_args)
        runtime_placement = cross_family_scale72._runtime_placement(runtime)
        source_fp, target_fp, renderer_fp = _fingerprints(source, target)
        rows: list[dict[str, Any]] = []
        checkpoint_records: list[dict[str, Any]] = []
        numerical: dict[str, Any] = {}
        rows_path = output / "rows.jsonl"
        with rows_path.open("x") as stream:
            for specification in CHECKPOINTS:
                state, record = checkpoint_state(root, specification)
                runtime.mapper.load_state_dict(state["state_dict"], strict=True)
                checkpoint_records.append(record)
                numerical[specification["name"]] = mapper_diagnostic(runtime, cases)
                del state
                for label, variant_name in VARIANTS:
                    optimized = OptimizedSerialRuntime(
                        runtime,
                        SERIAL_VARIANTS[variant_name],
                        source_fingerprint=source_fp,
                        target_fingerprint=target_fp,
                        renderer_version=renderer_fp,
                    )
                    adapter = _EvaluationAdapter(optimized)
                    try:
                        for case in cases:
                            row = evaluate_one(
                                adapter,
                                case,
                                "mapped",
                                max_new_tokens=8,
                                instrument=True,
                            )
                            row.update(
                                {
                                    "diagnostic_schema_version": SCHEMA_VERSION,
                                    "checkpoint": specification["name"],
                                    "checkpoint_sha256": specification["sha256"],
                                    "campaign_config_sha256": record["config_sha256"],
                                    "diagnostic_variant": label,
                                    "runtime_variant": variant_name,
                                    "variant_config": asdict(SERIAL_VARIANTS[variant_name]),
                                    "measurement": "synchronized_development_diagnostic_not_fair_benchmark",
                                }
                            )
                            rows.append(row)
                            stream.write(json.dumps(row, sort_keys=True) + "\n")
                            stream.flush()
                    finally:
                        optimized.close()
                    del adapter, optimized
                    gc.collect()
                    torch.cuda.empty_cache()
        if len(rows) != EXPECTED_REQUESTS:
            raise ValueError(f"expected {EXPECTED_REQUESTS} requests, observed {len(rows)}")
        result = {
            "schema_version": SCHEMA_VERSION,
            "time": time.time(),
            "purpose": "diagnose checkpoint-specific FP32/TF32/BF16 and dense/sparse development behavior",
            "final_data_read": False,
            "timing_warning": "All timing is synchronized diagnostic output, not a fair serving benchmark.",
            "request_count": len(rows),
            "expected_request_count": EXPECTED_REQUESTS,
            "buckets": list(BUCKETS),
            "questions_per_bucket": QUESTIONS_PER_BASE,
            "selected_case_ids": [case["id"] for case in cases],
            "paired_case_sha256": paired_case_hashes,
            "source_provenance": source_provenance,
            "runtime_placement": runtime_placement,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "diagnostic_script_sha256": sha(Path(__file__)),
            "public_model_manifest_sha256": sha(root / "public-model-manifest.json"),
            "checkpoints": checkpoint_records,
            "variants": [
                {"label": label, "runtime_variant": name, "config": asdict(SERIAL_VARIANTS[name])}
                for label, name in VARIANTS
            ],
            "numerical_diagnostics": numerical,
            "summary": summarize(rows),
            "rows_sha256": sha(rows_path),
        }
        write_exclusive(output / "result.json", result)
        write_exclusive(
            output / "DONE.json",
            {
                "schema_version": SCHEMA_VERSION,
                "result_sha256": sha(output / "result.json"),
                "rows_sha256": sha(rows_path),
                "request_count": len(rows),
                "final_data_read": False,
            },
        )
        print(json.dumps(result["summary"], indent=2, sort_keys=True))
    except BaseException as error:
        write_exclusive(
            output / "ERROR.json",
            {
                "schema_version": SCHEMA_VERSION,
                "time": time.time(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
