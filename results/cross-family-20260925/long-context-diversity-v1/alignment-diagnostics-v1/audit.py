#!/usr/bin/env python3
"""Offline token-overlap diagnostics for frozen diversity train/dev prefixes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


HERE = Path(__file__).resolve().parent
DIVERSITY = HERE.parent
DATA = DIVERSITY / "data-v1"
DEFAULT_TRAIN = DATA / "train-cases.json"
DEFAULT_DEV = DATA / "dev-cases.json"
DEFAULT_MANIFEST = DATA / "manifest.json"
DEFAULT_ALIGNMENT = DIVERSITY.parent / "mps-heldout-v3/execution-alignment.py"
BUCKETS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {"path": str(resolved), "bytes": resolved.stat().st_size,
            "sha256": file_sha(resolved)}


def verify_tokenizer_artifacts(value: Any, label: str) -> tuple[Path, dict[str, dict[str, Any]]]:
    if (not isinstance(value, dict) or not isinstance(value.get("path"), str)
            or not isinstance(value.get("artifacts"), dict) or not value["artifacts"]):
        raise ValueError(f"{label} tokenizer inventory is invalid")
    root = Path(value["path"]).resolve(strict=True)
    actual: dict[str, dict[str, Any]] = {}
    for name, expected_sha in sorted(value["artifacts"].items()):
        if (not isinstance(name, str) or Path(name).name != name
                or not isinstance(expected_sha, str) or len(expected_sha) != 64):
            raise ValueError(f"{label} tokenizer artifact declaration is invalid")
        path = root / name
        artifact = binding(path)
        if artifact["sha256"] != expected_sha:
            raise ValueError(f"{label} tokenizer artifact changed: {name}")
        actual[name] = artifact
    return root, actual


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fact_spans(prefix: str, facts: Sequence[Mapping[str, str]]) -> list[tuple[int, int]]:
    spans = []
    for fact in facts:
        line = f"The {fact['name']} box is {fact['color']}."
        start = prefix.find(line)
        if start < 0 or prefix.find(line, start + 1) >= 0:
            raise ValueError("fact line must occur exactly once in prefix")
        spans.append((start, start + len(line)))
    if len(spans) != 8 or len(set(spans)) != 8:
        raise ValueError("exactly eight distinct fact spans are required")
    return spans


def analyze_offsets(
    source_offsets: Sequence[Sequence[int]], target_offsets: Sequence[Sequence[int]],
    spans: Sequence[tuple[int, int]], weights: Sequence[Sequence[float]],
) -> dict[str, float | int]:
    if len(weights) != len(target_offsets) or any(len(row) != len(source_offsets) for row in weights):
        raise ValueError("overlap matrix geometry changed")
    result: dict[str, float | int] = {
        "fact_spans": len(spans), "target_fact_tokens": 0,
        "multi_positive_source_tokens": 0, "positive_source_links": 0,
        "right_edge_lookahead_chars": 0, "right_edge_lag_chars": 0,
        "right_edge_lookahead_tokens": 0, "right_edge_lag_tokens": 0,
        "weighted_pooling_mass_outside_fact": 0.0,
    }
    for fact_start, fact_end in spans:
        for target_index, target in enumerate(target_offsets):
            target_start, target_end = int(target[0]), int(target[1])
            if target_start == target_end or min(target_end, fact_end) <= max(target_start, fact_start):
                continue
            positives = [index for index, value in enumerate(weights[target_index]) if value > 0]
            if not positives:
                raise ValueError("fact token has no positive source alignment")
            result["target_fact_tokens"] += 1
            result["positive_source_links"] += len(positives)
            if len(positives) > 1:
                result["multi_positive_source_tokens"] += 1
            chosen_end = int(source_offsets[positives[-1]][1])
            delta = chosen_end - target_end
            if delta > 0:
                result["right_edge_lookahead_tokens"] += 1
                result["right_edge_lookahead_chars"] += delta
            elif delta < 0:
                result["right_edge_lag_tokens"] += 1
                result["right_edge_lag_chars"] += -delta
            result["weighted_pooling_mass_outside_fact"] += sum(
                float(weights[target_index][index]) for index in positives
                if int(source_offsets[index][0]) < fact_start
                or int(source_offsets[index][1]) > fact_end
            )
    return result


def _merge(total: dict[str, float | int], row: Mapping[str, float | int]) -> None:
    for key, value in row.items():
        total[key] = total.get(key, 0) + value


def _finalize(total: Mapping[str, float | int], prefixes: int) -> dict[str, Any]:
    tokens = int(total.get("target_fact_tokens", 0))
    multi = int(total.get("multi_positive_source_tokens", 0))
    mass = float(total.get("weighted_pooling_mass_outside_fact", 0.0))
    return {
        "unique_prefixes": prefixes, **total,
        "multi_positive_fraction": multi / tokens if tokens else None,
        "outside_fact_mass_per_target_fact_token": mass / tokens if tokens else None,
    }


def audit_cases(
    cases_by_split: Mapping[str, Sequence[dict[str, Any]]], source_tokenizer: Any,
    target_tokenizer: Any, alignment: ModuleType,
) -> dict[str, Any]:
    aggregates: dict[tuple[str, int, str], dict[str, float | int]] = defaultdict(dict)
    prefix_counts: dict[tuple[str, int, str], int] = defaultdict(int)
    input_counts: dict[str, int] = {}
    unique_counts: dict[str, int] = {}
    zero_offsets = {"source": 0, "target": 0}
    for split, cases in cases_by_split.items():
        input_counts[split] = len(cases)
        unique: dict[str, dict[str, Any]] = {}
        for case in cases:
            digest = hashlib.sha256(case["prefix"].encode()).hexdigest()
            previous = unique.setdefault(digest, case)
            if previous["prefix"] != case["prefix"]:
                raise ValueError("prefix digest collision")
        unique_counts[split] = len(unique)
        for case in unique.values():
            prefix = case["prefix"]
            source = source_tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
            target = target_tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
            source_offsets = source.get("offset_mapping")
            target_offsets = target.get("offset_mapping")
            if not isinstance(source_offsets, list) or not isinstance(target_offsets, list):
                raise ValueError("fast tokenizer offset mappings are required; no fallback is permitted")
            zero_offsets["source"] += sum(start == end for start, end in source_offsets)
            zero_offsets["target"] += sum(start == end for start, end in target_offsets)
            weights = alignment.token_overlap_weights(
                source_offsets, target_offsets, text_length=len(prefix))
            row = analyze_offsets(source_offsets, target_offsets,
                                  fact_spans(prefix, case["facts"]), weights)
            key = (split, int(case["bucket"]), str(case["placement"]))
            _merge(aggregates[key], row)
            prefix_counts[key] += 1
    strata = {
        split: {str(bucket): {placement: _finalize(
            aggregates[(split, bucket, placement)], prefix_counts[(split, bucket, placement)])
            for placement in PLACEMENTS} for bucket in BUCKETS}
        for split in cases_by_split
    }
    return {"input_cases": input_counts, "unique_prefixes": unique_counts,
            "zero_width_offsets": zero_offsets, "strata": strata}


def run(train: Path, dev: Path, manifest_path: Path, alignment_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    cases = {"train": json.loads(train.read_text()), "dev": json.loads(dev.read_text())}
    source_path, source_artifacts = verify_tokenizer_artifacts(
        manifest.get("tokenizers", {}).get("source"), "source")
    target_path, target_artifacts = verify_tokenizer_artifacts(
        manifest.get("tokenizers", {}).get("target"), "target")
    from transformers import AutoTokenizer
    source = AutoTokenizer.from_pretrained(str(source_path),
                                           local_files_only=True, trust_remote_code=False)
    target = AutoTokenizer.from_pretrained(str(target_path),
                                           local_files_only=True, trust_remote_code=False)
    alignment = load_module("diversity_alignment_diagnostic_frozen", alignment_path)
    analysis = audit_cases(cases, source, target, alignment)
    return {
        "schema": "cross-family-diversity-token-alignment-diagnostic/v1",
        "quality_certified": False, "causal_claim": False,
        "candidate_selection_performed": False,
        "inputs": {"train": binding(train), "dev": binding(dev),
                   "manifest": binding(manifest_path), "alignment": binding(alignment_path),
                   "source_tokenizer": {"path": str(source_path), "artifacts": source_artifacts},
                   "target_tokenizer": {"path": str(target_path), "artifacts": target_artifacts}},
        "analysis": analysis,
        "limitations": [
            "Direct tokenizer-offset semantics only; no model activations, loss, inference, or outcomes are used.",
            "Development cases sharing an identical prefix are deduplicated before aggregation.",
            "Zero-width special offsets are handled ordinally by the frozen alignment implementation and excluded from fact-token metrics.",
            "Fast offset mappings are required and the audit fails closed; there is no slow-tokenizer fallback.",
            "weighted_pooling_mass_outside_fact sums whole alignment weights for source tokens that cross a fact boundary; it is not the fraction of characters outside the fact or a norm of latent information.",
            "Strata quantify overlap mechanics and do not establish a causal quality effect.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = run(args.train, args.dev, args.manifest, args.alignment)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        with args.output.open("x") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
