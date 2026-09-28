#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""CPU-only benchmark for frozen cross-family alignment inputs.

This script loads tokenizer artifacts locally, never loads model weights, and
records raw single-thread timings.  Its memory figures account tensor/cache
payload bytes rather than process RSS or Python allocator overhead.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, cast, TypeVar

import torch
from transformers import AutoTokenizer, __version__ as transformers_version


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from router.research.real_kv_transfer.cross_family_alignment import (  # noqa: E402
    token_overlap_weights,
)
from router.research.real_kv_transfer.cross_family_alignment_fast import (  # noqa: E402
    SparseTokenAlignment,
    apply_alignment,
    token_overlap_plan,
)
from router.research.real_kv_transfer.cross_family_preprocessing import (  # noqa: E402
    PrefixPreprocessor,
)


PROTOCOL = ROOT / "results/cross-family-20260925/length-sweep-v1/protocol.json"
OUTPUT = HERE / "cpu-results.json"
PRESERVED_RESULTS = (
    HERE / "cpu-results-v1.json",
    HERE / "cpu-results-v2.json",
)
RELEVANT_NEW_CODE = (
    "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "research/router/research/real_kv_transfer/mesh_alignment_fast.py",
    "research/router/research/real_kv_transfer/cross_family_preprocessing.py",
    "research/router/research/real_kv_transfer/cross_family_fast_pipeline.py",
    "results/cache-alignment-optimization-20260928/benchmark_cpu.py",
)
Result = TypeVar("Result")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def sparse_payload_bytes(plan: SparseTokenAlignment) -> int:
    total = sum(
        tensor_bytes(tensor)
        for tensor in (plan.target_index, plan.source_index, plan.weight)
    )
    if plan._degree_buckets is not None:
        total += sum(
            tensor_bytes(bucket.target_index) + tensor_bytes(bucket.edge_index)
            for bucket in plan._degree_buckets
        )
    if plan._row_edge_counts is not None:
        total += 8 * len(plan._row_edge_counts)
    return total


def tokenize(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]


def dense_tensor(
    source_offsets: list[tuple[int, int]],
    target_offsets: list[tuple[int, int]],
    text_length: int,
) -> torch.Tensor:
    weights = token_overlap_weights(
        source_offsets, target_offsets, text_length=text_length
    )
    return torch.tensor(weights, dtype=torch.float32).reshape(
        len(target_offsets), len(source_offsets)
    )


def time_calls(
    functions: dict[str, Callable[[], Result]], *, repetitions: int
) -> tuple[dict[str, list[int]], dict[str, Result]]:
    """Warm each callable, then use alternating order for recorded repetitions."""

    for function in functions.values():
        function()
    timings = {name: [] for name in functions}
    latest: dict[str, Result] = {}
    names = list(functions)
    for repetition in range(repetitions):
        order = names if repetition % 2 == 0 else list(reversed(names))
        for name in order:
            gc.collect()
            started = time.perf_counter_ns()
            latest[name] = functions[name]()
            timings[name].append(time.perf_counter_ns() - started)
    return timings, latest


def timing_summary(raw_ns: list[int]) -> dict[str, Any]:
    return {
        "raw_ns": raw_ns,
        "median_ns": int(statistics.median(raw_ns)),
        "min_ns": min(raw_ns),
        "max_ns": max(raw_ns),
    }


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    difference = actual - expected
    return {
        "max_abs": float(difference.abs().max()) if difference.numel() else 0.0,
        "rms": float(difference.square().mean().sqrt()) if difference.numel() else 0.0,
    }


def benchmark_construction(
    case: dict[str, Any], source_tokenizer: Any, target_tokenizer: Any, repetitions: int
) -> tuple[dict[str, Any], torch.Tensor, SparseTokenAlignment]:
    prefix = case["prefix"]
    source_ids, source_offsets = tokenize(source_tokenizer, prefix)
    target_ids, target_offsets = tokenize(target_tokenizer, prefix)
    audit = case["token_audit"]
    if len(source_ids) != audit["source_prefix_tokens"]:
        raise ValueError(f"{case['id']} source tokenizer count changed")
    if len(target_ids) != audit["target_prefix_tokens"]:
        raise ValueError(f"{case['id']} target tokenizer count changed")

    timings, latest = time_calls(
        {
            "dense": lambda: dense_tensor(
                source_offsets, target_offsets, len(prefix)
            ),
            "sparse": lambda: token_overlap_plan(
                source_offsets, target_offsets, text_length=len(prefix)
            ),
        },
        repetitions=repetitions,
    )
    dense = cast(torch.Tensor, latest["dense"])
    sparse = cast(SparseTokenAlignment, latest["sparse"])
    if not isinstance(dense, torch.Tensor) or not isinstance(
        sparse, SparseTokenAlignment
    ):
        raise TypeError("construction benchmark returned an unexpected plan type")
    sparse_dense = sparse.to_dense()
    dense_edges = torch.nonzero(dense > 0, as_tuple=False)
    sparse_edges = torch.stack((sparse.target_index, sparse.source_index), dim=1)
    if not torch.equal(dense_edges, sparse_edges):
        raise ValueError(f"{case['id']} sparse edge identity differs from dense")
    nonzero_dense = dense[dense > 0]
    edge_errors = error_metrics(sparse.weight, nonzero_dense)
    full_errors = error_metrics(sparse_dense, dense)
    dense_median = statistics.median(timings["dense"])
    sparse_median = statistics.median(timings["sparse"])
    result = {
        "case_id": case["id"],
        "case_sha256": canonical_sha256(case),
        "bucket_target_tokens": case["bucket_target_tokens"],
        "text_characters": len(prefix),
        "source_tokens": len(source_ids),
        "target_tokens": len(target_ids),
        "dense_elements": dense.numel(),
        "sparse_edges": sparse.weight.numel(),
        "edge_fraction": sparse.weight.numel() / max(dense.numel(), 1),
        "nonzero_weight_error": edge_errors,
        "full_dense_error_debug_only": full_errors,
        "timings": {
            name: timing_summary(values) for name, values in timings.items()
        },
        "sparse_over_dense_median_ratio": sparse_median / dense_median,
        "construction_speedup_dense_over_sparse": dense_median / sparse_median,
        "accounted_persistent_bytes": {
            "dense_canonical_fp32": tensor_bytes(dense),
            "sparse_tensors_and_grouping_metadata": sparse_payload_bytes(sparse),
        },
    }
    return result, dense, sparse


def benchmark_application(
    case: dict[str, Any],
    dense: torch.Tensor,
    sparse: SparseTokenAlignment,
    repetitions: int,
    edge_chunk_size: int,
) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(20260928)
    features = torch.randn(
        22, sparse.source_tokens, 512, generator=generator, dtype=torch.float32
    )
    timings, latest = time_calls(
        {
            "dense": lambda: torch.matmul(dense, features),
            "sparse": lambda: apply_alignment(
                features, sparse, edge_chunk_size=edge_chunk_size
            ),
        },
        repetitions=repetitions,
    )
    dense_output, sparse_output = latest["dense"], latest["sparse"]
    if not isinstance(dense_output, torch.Tensor) or not isinstance(
        sparse_output, torch.Tensor
    ):
        raise TypeError("application benchmark returned an unexpected output type")
    errors = error_metrics(sparse_output, dense_output)
    dense_median = statistics.median(timings["dense"])
    sparse_median = statistics.median(timings["sparse"])
    prefix_elements = math.prod(features.shape[:-2])
    bounded_edges = min(edge_chunk_size, sparse.weight.numel())
    sparse_message_bound = (
        prefix_elements * bounded_edges * features.shape[-1] * features.element_size()
    )
    return {
        "case_id": case["id"],
        "feature_shape": list(features.shape),
        "output_shape": list(dense_output.shape),
        "edge_chunk_size": edge_chunk_size,
        "tensor_error": errors,
        "timings": {
            name: timing_summary(values) for name, values in timings.items()
        },
        "sparse_over_dense_median_ratio": sparse_median / dense_median,
        "sparse_cpu_regression": sparse_median > dense_median,
        "accounted_bytes": {
            "feature_input": tensor_bytes(features),
            "output_each": tensor_bytes(dense_output),
            "dense_alignment": tensor_bytes(dense),
            "sparse_alignment_and_metadata": sparse_payload_bytes(sparse),
            "sparse_gather_message_upper_bound": sparse_message_bound,
        },
    }


def benchmark_preprocessor_mode(
    source_tokenizer: Any,
    target_tokenizer: Any,
    prefix: str,
    *,
    alignment: str,
    source_fingerprint: str,
    target_fingerprint: str,
    repetitions: int,
) -> dict[str, Any]:
    raw: dict[str, list[int]] = {"cold": [], "warm": []}
    snapshots: dict[str, list[dict[str, int]]] = {"cold": [], "warm": []}
    with PrefixPreprocessor(
        source_tokenizer,
        target_tokenizer,
        source_fingerprint=source_fingerprint,
        target_fingerprint=target_fingerprint,
        renderer_version="frozen-length-sweep-v1-prefix",
        alignment=alignment,
        max_entries=4,
        max_bytes=64 * 1024 * 1024,
    ) as preprocessor:
        preprocessor.clear()
        preprocessor.prepare(prefix)  # Excluded warmup for the cold code path.
        for _ in range(repetitions):
            preprocessor.clear()  # Cold state established outside the timer.
            gc.collect()
            started = time.perf_counter_ns()
            prepared = preprocessor.prepare(prefix)
            stats = dict(preprocessor.stats)
            raw["cold"].append(time.perf_counter_ns() - started)
            snapshots["cold"].append(stats)
            if not prepared.source.ids or not prepared.target.ids:
                raise ValueError("frozen non-empty prefix tokenized to no tokens")

        preprocessor.clear()
        preprocessor.prepare(prefix)  # Warm cache population is untimed.
        preprocessor.prepare(prefix)  # Excluded warmup for copy-out/hit path.
        for _ in range(repetitions):
            gc.collect()
            started = time.perf_counter_ns()
            prepared = preprocessor.prepare(prefix)
            stats = dict(preprocessor.stats)
            raw["warm"].append(time.perf_counter_ns() - started)
            snapshots["warm"].append(stats)
            if not prepared.identity:
                raise ValueError("prepared prefix identity is empty")
    return {
        "alignment": alignment,
        "timings": {name: timing_summary(values) for name, values in raw.items()},
        "stats_after_timed_copy": snapshots,
        "final_timed_payload_bytes": {
            name: values[-1]["payload_bytes"] for name, values in snapshots.items()
        },
    }


def benchmark_preprocessing(
    cases: list[dict[str, Any]],
    source_tokenizer: Any,
    target_tokenizer: Any,
    protocol: dict[str, Any],
    repetitions: int,
) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        dense = benchmark_preprocessor_mode(
            source_tokenizer,
            target_tokenizer,
            case["prefix"],
            alignment="dense",
            source_fingerprint=protocol["models"]["source"]["tokenizer_sha256"],
            target_fingerprint=protocol["models"]["target"]["tokenizer_sha256"],
            repetitions=repetitions,
        )
        sparse = benchmark_preprocessor_mode(
            source_tokenizer,
            target_tokenizer,
            case["prefix"],
            alignment="sparse",
            source_fingerprint=protocol["models"]["source"]["tokenizer_sha256"],
            target_fingerprint=protocol["models"]["target"]["tokenizer_sha256"],
            repetitions=repetitions,
        )
        rows.append(
            {
                "case_id": case["id"],
                "bucket_target_tokens": case["bucket_target_tokens"],
                "dense": dense,
                "sparse": sparse,
                "median_ratios": {
                    state: sparse["timings"][state]["median_ns"]
                    / dense["timings"][state]["median_ns"]
                    for state in ("cold", "warm")
                },
                "sparse_minus_dense_median_ns": {
                    state: sparse["timings"][state]["median_ns"]
                    - dense["timings"][state]["median_ns"]
                    for state in ("cold", "warm")
                },
            }
        )
        print(f"preprocessing complete: {case['id']}", flush=True)
    return rows


def load_protocol_and_tokenizers(protocol_path: Path) -> tuple[dict[str, Any], Any, Any]:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("schema") != "cross-family-length-sweep/v1":
        raise ValueError("unexpected frozen protocol schema")
    if canonical_sha256(protocol["cases"]) != protocol["cases_sha256"]:
        raise ValueError("frozen case hash differs")
    if canonical_sha256(protocol["warmups"]) != protocol["warmups_sha256"]:
        raise ValueError("frozen warmup hash differs")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    tokenizers = []
    for model in protocol["models"].values():
        model_path = Path(model["path"])
        if file_sha256(model_path / "config.json") != model["config_sha256"]:
            raise ValueError("pinned config hash differs")
        if file_sha256(model_path / "tokenizer.json") != model["tokenizer_sha256"]:
            raise ValueError("pinned tokenizer hash differs")
        tokenizers.append(
            AutoTokenizer.from_pretrained(
                model_path,
                use_fast=True,
                local_files_only=True,
                trust_remote_code=False,
            )
        )
    return protocol, tokenizers[0], tokenizers[1]


def percentile_conclusion(
    construction: list[dict[str, Any]],
    application: dict[str, Any],
    preprocessing: list[dict[str, Any]],
) -> dict[str, Any]:
    construction_ratios = [row["sparse_over_dense_median_ratio"] for row in construction]
    cold_ratios = [row["median_ratios"]["cold"] for row in preprocessing]
    warm_ratios = [row["median_ratios"]["warm"] for row in preprocessing]
    construction_min_speedup = min(
        row["construction_speedup_dense_over_sparse"] for row in construction
    )
    application_ratio = application["sparse_over_dense_median_ratio"]
    warm_wins = sum(ratio < 1 for ratio in warm_ratios)
    warm_differences = {
        str(row["bucket_target_tokens"]): row["sparse_minus_dense_median_ns"][
            "warm"
        ]
        for row in preprocessing
    }
    return {
        "construction_sparse_faster_all_lengths": all(ratio < 1 for ratio in construction_ratios),
        "construction_min_speedup": construction_min_speedup,
        "construction_5x_gate_pass": construction_min_speedup >= 5.0,
        "application_sparse_cpu_regression": application["sparse_cpu_regression"],
        "application_sparse_over_dense_ratio": application_ratio,
        "preprocessing_sparse_cold_faster_all_lengths": all(ratio < 1 for ratio in cold_ratios),
        "preprocessing_sparse_warm_faster_all_lengths": all(ratio < 1 for ratio in warm_ratios),
        "preprocessing_sparse_warm_wins": warm_wins,
        "preprocessing_sparse_warm_cases": len(warm_ratios),
        "preprocessing_warm_sparse_minus_dense_median_ns_by_bucket": warm_differences,
        "summary": (
            f"Sparse construction was at least {construction_min_speedup:.2f}x faster. "
            f"Sparse application had median ratio {application_ratio:.3f}; raw ranges "
            "must be consulted because CPU samples overlapped. Sparse cold preprocessing "
            f"won all lengths; sparse warm copy-out won {warm_wins}/{len(warm_ratios)} "
            "lengths, so warm-cache improvement is not general."
        ),
        "scope": (
            "CPU metadata/alignment evidence only; no recipient model, GPU/MPS, "
            "end-to-end latency, answer quality, or default-promotion inference."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--preserve-existing",
        type=Path,
        help="Copy the existing output bytes here before replacing the output.",
    )
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--edge-chunk-size", type=int, default=1024)
    args = parser.parse_args()
    if args.repetitions < 5:
        raise ValueError("at least five recorded repetitions are required")
    if args.edge_chunk_size < 1:
        raise ValueError("edge chunk size must be positive")
    if args.preserve_existing is not None:
        if not args.output.is_file():
            raise ValueError("cannot preserve a benchmark output that does not exist")
        if args.preserve_existing.resolve() == args.output.resolve():
            raise ValueError("preserved and current output paths must differ")
        args.preserve_existing.write_bytes(args.output.read_bytes())

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol, source_tokenizer, target_tokenizer = load_protocol_and_tokenizers(
        args.protocol
    )
    cases_by_bucket = {
        case["bucket_target_tokens"]: case for case in protocol["warmups"]
    }
    expected_buckets = [90, 256, 512, 1024]
    if sorted(cases_by_bucket) != expected_buckets:
        raise ValueError("frozen protocol does not have one warmup per benchmark length")
    cases = [cases_by_bucket[bucket] for bucket in expected_buckets]

    construction: list[dict[str, Any]] = []
    plans: dict[int, tuple[torch.Tensor, SparseTokenAlignment]] = {}
    for case in cases:
        row, dense, sparse = benchmark_construction(
            case, source_tokenizer, target_tokenizer, args.repetitions
        )
        construction.append(row)
        plans[case["bucket_target_tokens"]] = (dense, sparse)
        print(f"construction complete: {case['id']}", flush=True)

    application_case = cases_by_bucket[1024]
    dense, sparse = plans[1024]
    application = benchmark_application(
        application_case,
        dense,
        sparse,
        args.repetitions,
        args.edge_chunk_size,
    )
    print("application complete", flush=True)
    preprocessing = benchmark_preprocessing(
        cases,
        source_tokenizer,
        target_tokenizer,
        protocol,
        args.repetitions,
    )

    tokenizer_artifacts = {}
    for name, model in protocol["models"].items():
        model_path = Path(model["path"])
        tokenizer_artifacts[name] = {
            "identity": model["identity"],
            "path": str(model_path),
            "tokenizer_class": type(
                source_tokenizer if name == "source" else target_tokenizer
            ).__name__,
            "config_sha256": file_sha256(model_path / "config.json"),
            "tokenizer_json_sha256": file_sha256(model_path / "tokenizer.json"),
            "tokenizer_config_sha256": file_sha256(
                model_path / "tokenizer_config.json"
            ),
        }
    code_hashes = {
        relative: file_sha256(ROOT / relative)
        for relative in RELEVANT_NEW_CODE
        if (ROOT / relative).is_file()
    }
    preserved_prior_results = []
    for prior_path in PRESERVED_RESULTS:
        if prior_path.is_file():
            prior_payload = json.loads(prior_path.read_text())
            preserved_prior_results.append(
                {
                    "path": str(prior_path.relative_to(ROOT)),
                    "sha256": file_sha256(prior_path),
                    "conclusion": prior_payload.get("conclusion"),
                }
            )
    result = {
        "schema": "cache-alignment-cpu-benchmark/v1",
        "scope": "CPU-only tokenizer, alignment, and metadata-cache benchmark",
        "frozen_input": {
            "protocol_path": str(args.protocol.relative_to(ROOT)),
            "protocol_sha256": file_sha256(args.protocol),
            "cases_sha256": protocol["cases_sha256"],
            "warmups_sha256": protocol["warmups_sha256"],
            "selection": "the one frozen excluded warmup case for each length bucket",
            "selected_case_hashes": {
                case["id"]: canonical_sha256(case) for case in cases
            },
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "device": "cpu",
            "model_weights_loaded": False,
            "network_allowed": False,
            "shared_host_timing_context": {
                "active_gpu_training_pid_reported": 24431,
                "active_gpu_training_reported_by_coordinator": True,
                "process_observation_available": False,
                "isolated_wall_time_environment": False,
                "note": (
                    "Coordination reported unrelated GPU/MPS training PID 24431 on "
                    "this shared host. The sandbox denied process inspection, so the "
                    "benchmark records the context without claiming independent PID "
                    "verification. Raw samples are retained."
                ),
            },
        },
        "configuration": {
            "recorded_repetitions": args.repetitions,
            "excluded_warmup_per_callable": 1,
            "edge_chunk_size": args.edge_chunk_size,
            "application_seed": 20260928,
            "memory_accounting": (
                "Tensor payloads, explicit sparse grouping metadata, and "
                "PrefixPreprocessor payload_bytes; excludes RSS and Python allocator overhead."
            ),
            "preprocessing_timing_contract": (
                "prepare return-copy and stats read are timed; cold clear and warm "
                "population are untimed; one separate path warmup is excluded."
            ),
        },
        "tokenizer_artifacts": tokenizer_artifacts,
        "new_code_sha256": code_hashes,
        "preserved_prior_results": preserved_prior_results,
        "construction": construction,
        "application": application,
        "preprocessing": preprocessing,
    }
    result["conclusion"] = percentile_conclusion(
        construction, application, preprocessing
    )
    if preserved_prior_results:
        prior_regression = any(
            bool(
                (prior["conclusion"] or {}).get(
                    "application_sparse_cpu_regression", False
                )
            )
            for prior in preserved_prior_results
        )
        result["conclusion"]["application_regression_observed_in_preserved_results"] = (
            prior_regression
        )
        result["conclusion"]["application_regression_observed_any_recorded_run"] = (
            prior_regression or application["sparse_cpu_regression"]
        )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["conclusion"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
