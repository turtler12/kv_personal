#!/usr/bin/env python3
"""Token-length preflight for the scaled four-model mesh data.

Loads tokenizers only. No model weights, cache tensors, or accelerators are used.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "research"))

from transformers import AutoTokenizer  # noqa: E402

from router.research.real_kv_transfer.mesh_rendering import (  # noqa: E402
    render_case,
    render_natural,
)


ROOT = REPO / "results/four-model-communication-20260926"
DATA = ROOT / "data-scale-v1"
MANIFEST_PATH = ROOT / "candidate-v3-frozen-local.json"
OUTPUT = Path(__file__).with_name("report.json")
SPLITS = ("train", "dev")
PREFIX_LIMIT = 1536
TOTAL_LIMIT = 2048
EXACT_MAX_NEW_TOKENS = 32
NATURAL_CONTINUATION_TOKENS = 65  # one seed plus 64 scored tokens
QWEN_LAYERS = 36
QWEN_CONTENT_WIDTH = 2048  # concatenated K/V content width
FP16_BYTES = 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_tokenizer_artifacts(spec: dict[str, Any]) -> dict[str, Any]:
    names = {
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    }
    records = [
        record
        for record in spec["artifact_manifest"]["files"]
        if Path(record["path"]).name in names
    ]
    if not records:
        raise ValueError(f"{spec['identity']} has no frozen tokenizer artifacts")
    total_bytes = 0
    for record in records:
        path = Path(spec["path"]) / record["path"]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"tokenizer artifact verification failed: {path}")
        total_bytes += record["bytes"]
    return {
        "verified": True,
        "files": len(records),
        "bytes": total_bytes,
        "paths": sorted(record["path"] for record in records),
    }


def quantile(values: list[int], probability: float) -> float:
    """Linear interpolation matching the common type-7 sample quantile."""

    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires observations")
    location = (len(ordered) - 1) * probability
    lower = math.floor(location)
    upper = math.ceil(location)
    if lower == upper:
        return float(ordered[lower])
    fraction = location - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(values: list[int]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "p50": quantile(values, 0.50),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
    }


def render_lengths(tokenizer: Any, case: dict[str, Any], counterfactual: bool) -> dict[str, int]:
    if "continuation" in case:
        if counterfactual:
            raise ValueError("natural cases have no counterfactual rendering")
        rendered = render_natural(tokenizer, case, scored_tokens=64)
        prefix = len(rendered["prefix_ids"])
        following = len(rendered["continuation_ids"])
        if following != NATURAL_CONTINUATION_TOKENS:
            raise AssertionError("natural renderer did not return one seed plus 64 targets")
    else:
        rendered = render_case(tokenizer, case, counterfactual=counterfactual)
        prefix = len(rendered["prefix_ids"])
        following = len(rendered["suffix_ids"]) + EXACT_MAX_NEW_TOKENS
    return {"prefix": prefix, "following": following, "total": prefix + following}


def main() -> None:
    started = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text())
    if int(manifest["maximum_prefix_tokens"]) != PREFIX_LIMIT:
        raise ValueError("manifest prefix limit differs from the preflight contract")
    if int(manifest["maximum_total_tokens"]) != TOTAL_LIMIT:
        raise ValueError("manifest total limit differs from the preflight contract")
    datasets = {split: json.loads((DATA / f"{split}.json").read_text()) for split in SPLITS}

    report: dict[str, Any] = {
        "schema": "mesh-scale-token-preflight/v1",
        "scope": "tokenizer-only development preflight; no data truncation or mutation",
        "inputs": {
            "manifest": {
                "path": str(MANIFEST_PATH.relative_to(REPO)),
                "sha256": sha256(MANIFEST_PATH),
            },
            "datasets": {
                split: {
                    "path": str((DATA / f"{split}.json").relative_to(REPO)),
                    "sha256": sha256(DATA / f"{split}.json"),
                    "cases": len(datasets[split]),
                    "exact_cases": sum("continuation" not in case for case in datasets[split]),
                    "natural_cases": sum("continuation" in case for case in datasets[split]),
                }
                for split in SPLITS
            },
        },
        "limits": {
            "maximum_prefix_tokens": PREFIX_LIMIT,
            "maximum_total_tokens": TOTAL_LIMIT,
            "exact_total_definition": "prefix + native question/generation suffix + 32 generated tokens",
            "natural_total_definition": "prefix + one decoder seed + 64 scored continuation tokens",
        },
        "models": {},
        "offenders": [],
    }

    qwen_capture: dict[str, Any] = {}
    for alias, spec in manifest["models"].items():
        tokenizer = AutoTokenizer.from_pretrained(
            spec["path"], use_fast=True, trust_remote_code=False, local_files_only=True
        )
        model_report: dict[str, Any] = {
            "identity": spec["identity"],
            "model_type": spec["model_type"],
            "artifact_manifest_sha256": spec["artifact_manifest"]["manifest_sha256"],
            "tokenizer_artifacts": verify_tokenizer_artifacts(spec),
            "splits": {},
        }
        for split in SPLITS:
            measurements: list[dict[str, Any]] = []
            primary_prefixes: list[tuple[str, str, int]] = []
            by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for index, case in enumerate(datasets[split]):
                category = "natural" if "continuation" in case else str(case["category"])
                variants = ("original",) if category == "natural" else ("original", "counterfactual")
                for variant in variants:
                    lengths = render_lengths(tokenizer, case, variant == "counterfactual")
                    row = {
                        "case_id": case["id"],
                        "case_index": index,
                        "category": category,
                        "variant": variant,
                        **lengths,
                    }
                    measurements.append(row)
                    by_category[category].append(row)
                    if variant == "original":
                        primary_prefixes.append((case["id"], category, lengths["prefix"]))
                    prefix_exceeded = lengths["prefix"] > PREFIX_LIMIT
                    total_exceeded = lengths["total"] > TOTAL_LIMIT
                    if prefix_exceeded or total_exceeded:
                        report["offenders"].append(
                            {
                                "model": alias,
                                "split": split,
                                **row,
                                "prefix_limit_exceeded": prefix_exceeded,
                                "total_limit_exceeded": total_exceeded,
                                "prefix_excess": max(0, lengths["prefix"] - PREFIX_LIMIT),
                                "total_excess": max(0, lengths["total"] - TOTAL_LIMIT),
                            }
                        )
            split_report = {
                "renderings": len(measurements),
                "original_renderings": len(datasets[split]),
                "counterfactual_renderings": sum(
                    "continuation" not in case for case in datasets[split]
                ),
                "prefix_tokens": summarize([row["prefix"] for row in measurements]),
                "following_tokens": summarize([row["following"] for row in measurements]),
                "total_tokens": summarize([row["total"] for row in measurements]),
                "by_category": {
                    category: {
                        "renderings": len(rows),
                        "prefix_tokens": summarize([row["prefix"] for row in rows]),
                        "total_tokens": summarize([row["total"] for row in rows]),
                    }
                    for category, rows in sorted(by_category.items())
                },
                "maximum_prefix": max(measurements, key=lambda row: row["prefix"]),
                "maximum_total": max(measurements, key=lambda row: row["total"]),
                "prefix_offenders": sum(row["prefix"] > PREFIX_LIMIT for row in measurements),
                "total_offenders": sum(row["total"] > TOTAL_LIMIT for row in measurements),
                "any_limit_offenders": sum(
                    row["prefix"] > PREFIX_LIMIT or row["total"] > TOTAL_LIMIT
                    for row in measurements
                ),
            }
            model_report["splits"][split] = split_report
            if alias == "qwen3":
                bytes_by_category: dict[str, int] = defaultdict(int)
                for _case_id, category, prefix in primary_prefixes:
                    bytes_by_category[category] += (
                        QWEN_LAYERS * prefix * QWEN_CONTENT_WIDTH * FP16_BYTES
                    )
                per_case = [
                    {
                        "case_id": case_id,
                        "category": category,
                        "prefix_tokens": prefix,
                        "predicted_payload_bytes": (
                            QWEN_LAYERS * prefix * QWEN_CONTENT_WIDTH * FP16_BYTES
                        ),
                    }
                    for case_id, category, prefix in primary_prefixes
                ]
                qwen_capture[split] = {
                    "cases": len(primary_prefixes),
                    "formula": "36 layers * prefix tokens * 2048 K/V-content values * 2 fp16 bytes",
                    "excludes": "torch serialization/container overhead",
                    "predicted_payload_bytes": sum(row["predicted_payload_bytes"] for row in per_case),
                    "predicted_payload_gib": sum(
                        row["predicted_payload_bytes"] for row in per_case
                    ) / 1024**3,
                    "by_category_bytes": dict(sorted(bytes_by_category.items())),
                    "maximum_case": max(per_case, key=lambda row: row["predicted_payload_bytes"]),
                }
        report["models"][alias] = model_report
        print(f"rendered {alias}", flush=True)

    report["offender_summary"] = {
        "count": len(report["offenders"]),
        "by_model": {
            alias: sum(row["model"] == alias for row in report["offenders"])
            for alias in manifest["models"]
        },
        "all_renderings_within_limits": not report["offenders"],
    }
    split_renderings = {
        split: sum(
            model["splits"][split]["renderings"] for model in report["models"].values()
        )
        for split in SPLITS
    }
    report["global_summary"] = {
        "renderings_checked": sum(split_renderings.values()),
        "renderings_by_split": split_renderings,
        "minimum_prefix_headroom": min(
            PREFIX_LIMIT - model["splits"][split]["prefix_tokens"]["max"]
            for model in report["models"].values()
            for split in SPLITS
        ),
        "minimum_total_headroom": min(
            TOTAL_LIMIT - model["splits"][split]["total_tokens"]["max"]
            for model in report["models"].values()
            for split in SPLITS
        ),
    }
    report["qwen3_source_fp16_capture_prediction"] = qwen_capture
    report["runtime"] = {
        "seconds": time.time() - started,
        "language_models_loaded": False,
        "gpu_used": False,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "offenders": len(report["offenders"]),
                "qwen_train_capture_gib": qwen_capture["train"]["predicted_payload_gib"],
                "qwen_dev_capture_gib": qwen_capture["dev"]["predicted_payload_gib"],
                "seconds": report["runtime"]["seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
