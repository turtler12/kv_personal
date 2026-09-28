#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""CPU component-parity benchmark for direct sparse mesh alignment."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

import torch
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from router.research.real_kv_transfer.mesh_alignment_fast import (  # noqa: E402
    sparse_alignment_plan,
)
from router.research.real_kv_transfer.mesh_rendering import (  # noqa: E402
    AlignmentPlan,
    alignment_plan,
    render_case,
)


MANIFEST = ROOT / "results/four-model-communication-20260926/candidate-v3-frozen-local.json"
DEV_CASES = ROOT / "results/four-model-communication-20260926/data-v1/dev.json"
OUTPUT = HERE / "mesh-cpu-results.json"
REPETITIONS = 5
RTOL = 1e-5
ATOL = 1e-6


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def artifact_hash(model: dict[str, Any], name: str) -> str:
    for item in model["artifact_manifest"]["files"]:
        if item["path"] == name:
            return str(item["sha256"])
    raise ValueError(f"artifact manifest lacks {name}")


def tensor_error(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    if actual.shape != expected.shape:
        return {"max_abs": float("inf"), "rms": float("inf")}
    difference = actual - expected
    return {
        "max_abs": float(difference.abs().max()) if difference.numel() else 0.0,
        "rms": float(difference.square().mean().sqrt()) if difference.numel() else 0.0,
    }


def timing(raw_ns: list[int]) -> dict[str, Any]:
    return {
        "raw_ns": raw_ns,
        "median_ns": int(statistics.median(raw_ns)),
        "min_ns": min(raw_ns),
        "max_ns": max(raw_ns),
    }


def timed_plans(
    source: dict[str, Any], target: dict[str, Any]
) -> tuple[dict[str, list[int]], AlignmentPlan, AlignmentPlan]:
    builders: dict[str, Callable[[], AlignmentPlan]] = {
        "dense_reference": lambda: alignment_plan(source, target),
        "direct_sparse": lambda: sparse_alignment_plan(source, target),
    }
    for builder in builders.values():
        builder()  # Excluded warmup.
    raw = {name: [] for name in builders}
    latest: dict[str, AlignmentPlan] = {}
    names = list(builders)
    for repetition in range(REPETITIONS):
        order = names if repetition % 2 == 0 else list(reversed(names))
        for name in order:
            gc.collect()
            started = time.perf_counter_ns()
            latest[name] = builders[name]()
            raw[name].append(time.perf_counter_ns() - started)
    return raw, latest["dense_reference"], latest["direct_sparse"]


def compare_route(
    case: dict[str, Any],
    source_name: str,
    target_name: str,
    renders: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    raw, reference, sparse = timed_plans(
        renders[source_name]["geometry"], renders[target_name]["geometry"]
    )
    target_exact = torch.equal(reference.target_index, sparse.target_index)
    source_exact = torch.equal(reference.source_index, sparse.source_index)
    weight_error = tensor_error(sparse.weight, reference.weight)
    geometry_error = tensor_error(sparse.edge_geometry, reference.edge_geometry)
    weight_close = torch.allclose(sparse.weight, reference.weight, rtol=RTOL, atol=ATOL)
    geometry_close = torch.allclose(
        sparse.edge_geometry, reference.edge_geometry, rtol=RTOL, atol=ATOL
    )
    passed = target_exact and source_exact and weight_close and geometry_close
    return {
        "case_id": case["id"],
        "category": case["category"],
        "source": source_name,
        "target": target_name,
        "source_tokens": reference.source_tokens,
        "target_tokens": reference.target_tokens,
        "edges": reference.weight.numel(),
        "checks": {
            "target_index_exact": target_exact,
            "source_index_exact": source_exact,
            "weights_close": weight_close,
            "geometry_close": geometry_close,
            "rtol": RTOL,
            "atol": ATOL,
        },
        "weight_error": weight_error,
        "geometry_error": geometry_error,
        "timings": {name: timing(values) for name, values in raw.items()},
        "sparse_over_reference_median_ratio": statistics.median(raw["direct_sparse"])
        / statistics.median(raw["dense_reference"]),
        "passed": passed,
    }


def select_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = [case for case in cases if case.get("category") == "lookup"]
    prose_or_lookup = [
        case for case in cases if case.get("category") in {"prose", "lookup"}
    ]
    if not lookup or not prose_or_lookup:
        raise ValueError("stored dev set lacks required lookup/prose cases")
    shortest_lookup = min(lookup, key=lambda case: (len(case["document"]), case["id"]))
    longest = max(
        prose_or_lookup, key=lambda case: (len(case["document"]), case["id"])
    )
    if shortest_lookup["id"] == longest["id"]:
        raise ValueError("fixed case selectors produced one case")
    return [shortest_lookup, longest]


def load_tokenizers(
    manifest: dict[str, Any], failures: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    tokenizers: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for name, model in sorted(manifest["models"].items()):
        try:
            model_path = Path(model["path"])
            tokenizer_path = model_path / "tokenizer.json"
            config_path = model_path / "tokenizer_config.json"
            expected_tokenizer = artifact_hash(model, "tokenizer.json")
            expected_config = artifact_hash(model, "tokenizer_config.json")
            observed_tokenizer = file_sha256(tokenizer_path)
            observed_config = file_sha256(config_path)
            if observed_tokenizer != expected_tokenizer or observed_config != expected_config:
                raise ValueError("pinned tokenizer artifact hash differs")
            tokenizers[name] = AutoTokenizer.from_pretrained(
                model_path,
                use_fast=True,
                local_files_only=True,
                trust_remote_code=False,
            )
            provenance[name] = {
                "identity": model["identity"],
                "path": str(model_path),
                "class": type(tokenizers[name]).__name__,
                "tokenizer_json_sha256": observed_tokenizer,
                "tokenizer_config_sha256": observed_config,
                "model_weights_loaded": False,
            }
        except Exception as exc:
            failures.append(
                {"stage": "tokenizer_load", "model": name, "error": repr(exc)}
            )
    return tokenizers, provenance


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    renders_summary: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    tokenizer_provenance: dict[str, Any] = {}

    try:
        manifest = json.loads(MANIFEST.read_text())
        cases = json.loads(DEV_CASES.read_text())
        selected = select_cases(cases)
        tokenizers, tokenizer_provenance = load_tokenizers(manifest, failures)
        if len(tokenizers) != 4:
            raise ValueError("not all four pinned tokenizers are locally available")

        for case in selected:
            renders: dict[str, dict[str, Any]] = {}
            for name, tokenizer in tokenizers.items():
                try:
                    renders[name] = render_case(tokenizer, case)
                    renders_summary.append(
                        {
                            "case_id": case["id"],
                            "model": name,
                            "prefix_tokens": len(renders[name]["prefix_ids"]),
                            "geometry_sha256": canonical_sha256(
                                renders[name]["geometry"]
                            ),
                        }
                    )
                except Exception as exc:
                    failures.append(
                        {
                            "stage": "render",
                            "case_id": case["id"],
                            "model": name,
                            "error": repr(exc),
                        }
                    )
            if len(renders) != 4:
                continue
            for source_name in sorted(renders):
                for target_name in sorted(renders):
                    if source_name == target_name:
                        continue
                    try:
                        row = compare_route(
                            case, source_name, target_name, renders
                        )
                        rows.append(row)
                        if not row["passed"]:
                            failures.append(
                                {
                                    "stage": "parity",
                                    "case_id": case["id"],
                                    "source": source_name,
                                    "target": target_name,
                                    "checks": row["checks"],
                                }
                            )
                    except Exception as exc:
                        failures.append(
                            {
                                "stage": "alignment",
                                "case_id": case["id"],
                                "source": source_name,
                                "target": target_name,
                                "error": repr(exc),
                            }
                        )
    except Exception as exc:
        failures.append({"stage": "setup", "error": repr(exc)})

    expected_rows = 12 * len(selected)
    speedups = [
        1.0 / row["sparse_over_reference_median_ratio"] for row in rows
    ]
    result = {
        "schema": "mesh-alignment-cpu-component-parity/v1",
        "scope": (
            "CPU construction parity for mesh alignment components only; no model "
            "weights, answers, receiver behavior, GPU latency, or route qualification."
        ),
        "configuration": {
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "recorded_repetitions": REPETITIONS,
            "excluded_warmup_per_builder": 1,
            "rtol": RTOL,
            "atol": ATOL,
            "model_weights_loaded": False,
            "network_allowed": False,
        },
        "inputs": {
            "manifest_path": str(MANIFEST.relative_to(ROOT)),
            "manifest_sha256": file_sha256(MANIFEST) if MANIFEST.is_file() else None,
            "stored_dev_cases_path": str(DEV_CASES.relative_to(ROOT)),
            "stored_dev_cases_sha256": (
                file_sha256(DEV_CASES) if DEV_CASES.is_file() else None
            ),
            "case_selection": (
                "lexicographically stable shortest lookup and longest document "
                "among prose/lookup stored dev cases"
            ),
            "selected_cases": [
                {
                    "id": case["id"],
                    "category": case["category"],
                    "document_characters": len(case["document"]),
                    "sha256": canonical_sha256(case),
                }
                for case in selected
            ],
        },
        "tokenizers": tokenizer_provenance,
        "rendered_geometries": renders_summary,
        "routes": rows,
        "failures": failures,
        "new_code_sha256": {
            "research/router/research/real_kv_transfer/mesh_alignment_fast.py": file_sha256(
                ROOT / "research/router/research/real_kv_transfer/mesh_alignment_fast.py"
            ),
            "research/router/research/real_kv_transfer/mesh_rendering.py": file_sha256(
                ROOT / "research/router/research/real_kv_transfer/mesh_rendering.py"
            ),
            "results/cache-alignment-optimization-20260928/benchmark_mesh_cpu.py": file_sha256(
                Path(__file__).resolve()
            ),
        },
        "conclusion": {
            "expected_route_case_checks": expected_rows,
            "completed_route_case_checks": len(rows),
            "all_component_parity_checks_passed": (
                len(rows) == expected_rows and not failures
            ),
            "minimum_dense_reference_over_direct_sparse_speedup": (
                min(speedups) if speedups else None
            ),
            "maximum_weight_abs_error": (
                max(row["weight_error"]["max_abs"] for row in rows) if rows else None
            ),
            "maximum_geometry_abs_error": (
                max(row["geometry_error"]["max_abs"] for row in rows) if rows else None
            ),
            "route_qualification_inference": False,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["conclusion"], indent=2, sort_keys=True))
    if failures:
        print(json.dumps({"failures": failures}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
