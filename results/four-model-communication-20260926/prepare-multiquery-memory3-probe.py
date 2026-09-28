"""Derive a long-prefix and geometry-diverse stress subset without changing captures."""

from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

import torch
from transformers import AutoTokenizer

from router.research.real_kv_transfer.mesh_campaign import training_queries
from router.research.real_kv_transfer.mesh_rendering import (
    alignment_plan,
    render_case,
    render_natural,
)


BASE = Path(__file__).resolve().parent
PARENT = BASE / "mps-capture-qwen3-train-scale-v1"
OLD_PROBE = BASE / "mps-capture-qwen3-train-multiquery-memory2-probe-v1"
OLD_SELECTION_PATH = BASE / "multiquery-memory2-probe-selection.json"
DESTINATION = BASE / "mps-capture-qwen3-train-multiquery-memory3-probe-v1"
SELECTION_PATH = BASE / "multiquery-memory3-probe-selection.json"
MANIFEST_PATH = BASE / "candidate-v3-frozen-local.json"
AMENDMENT_PATH = BASE / "multiquery-memory3-amendment.json"
HYPOTHESIS_PATH = BASE / "iteration-multiquery-v1-hypothesis.json"
CAMPAIGN_PATH = (
    BASE.parents[1]
    / "research/router/research/real_kv_transfer/mesh_campaign.py"
)
FAILED_CASE_IDS = {
    "mesh-relation-32-d7f7bca41690130e492545e4",
    "mesh-relation-32-2f0b917ef0c8106fcfaf15e3",
}
EXPECTED_CAMPAIGN_SHA256 = "c9dfb8e74fd0d99c6e340918e82acf3003cc4e42c9160aeee74a6a7be64a496f"
LONG_PREFIX_MINIMUM = 1200
SEED = 20260926
VISITS = 4
QUERIES_PER_PREFIX = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def exact_training_suffix_tokens(
    tokenizer: Any, rendered: dict[str, Any], answer: str
) -> int:
    """Return suffix plus answer-prefix tokens, excluding the appended EOS label."""

    prompt_ids = rendered["prefix_ids"] + rendered["suffix_ids"]
    completed = tokenizer.encode(
        rendered["prefix"] + rendered["suffix"] + answer,
        add_special_tokens=False,
    )
    if completed[: len(prompt_ids)] != prompt_ids or len(completed) <= len(prompt_ids):
        raise ValueError("answer boundary changes native prompt tokens")
    return len(rendered["suffix_ids"]) + len(completed) - len(prompt_ids)


def target_metrics(
    tokenizer: Any, case: dict[str, Any], source_geometry: dict[str, Any]
) -> dict[str, Any]:
    if "continuation" in case:
        rendered = render_natural(tokenizer, case)
        query_tokens = [64]
        query_keys: list[str | None] = [None]
    else:
        rendered = render_case(tokenizer, case)
        if case["category"] == "comparison":
            query_tokens = [
                exact_training_suffix_tokens(tokenizer, rendered, case["answer"])
            ]
            query_keys = [None]
        else:
            query_tokens = []
            query_keys = []
            seen: set[str] = set()
            for visit in range(1, VISITS + 1):
                for view in training_queries(case, visit, QUERIES_PER_PREFIX):
                    key = view["training_query_key"]
                    if key in seen:
                        continue
                    seen.add(key)
                    query_keys.append(key)
                    query_tokens.append(
                        exact_training_suffix_tokens(
                            tokenizer, render_case(tokenizer, view), view["answer"]
                        )
                    )
            if seen != {record["key"] for record in case["records"]}:
                raise AssertionError(f"stored factual queries not covered: {case['id']}")
    prefix_tokens = len(rendered["prefix_ids"])
    if rendered["geometry"]["token_count"] != prefix_tokens:
        raise AssertionError(f"target geometry mismatch: {case['id']}")
    plan = alignment_plan(source_geometry, rendered["geometry"])
    edge_count = int(plan.weight.numel())
    source_tokens = int(source_geometry["token_count"])
    maximum_query_tokens = max(query_tokens)
    total_tokens = prefix_tokens + maximum_query_tokens
    return {
        "case_id": case["id"],
        "category": case.get("category", "natural"),
        "source_prefix_tokens": source_tokens,
        "target_prefix_tokens": prefix_tokens,
        "alignment_edges": edge_count,
        "alignment_edges_per_target": edge_count / prefix_tokens,
        "alignment_edges_per_smaller_side": edge_count
        / min(source_tokens, prefix_tokens),
        "target_minus_source_tokens": prefix_tokens - source_tokens,
        "maximum_training_query_tokens": maximum_query_tokens,
        "target_prefix_plus_maximum_query_tokens": total_tokens,
        "attention_proxy": maximum_query_tokens * total_tokens,
        "stored_query_count": len(query_tokens),
        "stored_query_keys": query_keys,
    }


def argmax_case(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    return min(rows, key=lambda row: (-row[field], row["case_id"]))


def argmin_case(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    return min(rows, key=lambda row: (row[field], row["case_id"]))


def main() -> None:
    if DESTINATION.exists() or SELECTION_PATH.exists():
        raise FileExistsError("memory3 probe outputs already exist")
    torch.set_num_threads(4)
    campaign_sha256 = sha256(CAMPAIGN_PATH)
    if campaign_sha256 != EXPECTED_CAMPAIGN_SHA256:
        raise ValueError("frozen split-MSE campaign source changed")
    amendment = json.loads(AMENDMENT_PATH.read_text())
    if amendment["frozen_campaign_sha256"] != campaign_sha256:
        raise ValueError("memory3 amendment does not bind the frozen campaign")
    hypothesis_sha256 = sha256(HYPOTHESIS_PATH)
    if amendment["scientific_hypothesis_sha256"] != hypothesis_sha256:
        raise ValueError("memory3 amendment hypothesis binding changed")
    parent_metadata = {
        name: sha256(PARENT / name)
        for name in ("config.json", "cases.json", "index.json", "DONE.json")
    }
    old_probe_metadata = {
        name: sha256(OLD_PROBE / name)
        for name in ("config.json", "cases.json", "index.json", "DONE.json")
    }
    cases = json.loads((PARENT / "cases.json").read_text())
    index = json.loads((PARENT / "index.json").read_text())
    by_case = {case["id"]: case for case in cases}
    by_index = {row["case_id"]: row for row in index}
    if len(by_case) != len(cases) or len(by_index) != len(index):
        raise ValueError("parent cases or capture index contains duplicate IDs")

    manifest = json.loads(MANIFEST_PATH.read_text())
    phi = manifest["models"]["phi3"]
    tokenizer = AutoTokenizer.from_pretrained(
        phi["path"], use_fast=True, trust_remote_code=False, local_files_only=True
    )
    tokenizer_hashes = {}
    for artifact in phi["artifact_manifest"]["files"]:
        if artifact["path"].startswith(
            ("tokenizer", "special_tokens", "added_tokens")
        ):
            artifact_path = Path(phi["path"]) / artifact["path"]
            actual = sha256(artifact_path)
            if actual != artifact["sha256"]:
                raise ValueError(f"Phi tokenizer artifact changed: {artifact['path']}")
            tokenizer_hashes[artifact["path"]] = actual

    metrics = [
        target_metrics(tokenizer, case, by_index[case["id"]]["geometry"])
        for case in cases
    ]
    metrics_by_id = {row["case_id"]: row for row in metrics}
    total_maximum = argmax_case(
        metrics, "target_prefix_plus_maximum_query_tokens"
    )
    attention_maximum = argmax_case(metrics, "attention_proxy")
    edge_maximum = argmax_case(metrics, "alignment_edges")
    edge_density_maximum = argmax_case(metrics, "alignment_edges_per_target")
    smaller_side_density_maximum = argmax_case(
        metrics, "alignment_edges_per_smaller_side"
    )
    target_expansion_maximum = argmax_case(metrics, "target_minus_source_tokens")
    target_contraction_maximum = argmin_case(metrics, "target_minus_source_tokens")
    long_prefix_ids = {
        row["case_id"]
        for row in metrics
        if row["target_prefix_tokens"] >= LONG_PREFIX_MINIMUM
    }
    old_cases = json.loads((OLD_PROBE / "cases.json").read_text())
    old_ids = [case["id"] for case in old_cases]
    geometry_extrema = {
        edge_maximum["case_id"],
        edge_density_maximum["case_id"],
        smaller_side_density_maximum["case_id"],
        target_expansion_maximum["case_id"],
        target_contraction_maximum["case_id"],
        total_maximum["case_id"],
        attention_maximum["case_id"],
    }
    additions = sorted(
        (
            FAILED_CASE_IDS
            | long_prefix_ids
            | geometry_extrema
        )
        - set(old_ids)
    )
    selected_ids = [*old_ids, *additions]
    if len(selected_ids) != len(set(selected_ids)):
        raise AssertionError("selected case IDs are not unique")
    selected_cases = [by_case[case_id] for case_id in selected_ids]
    selected_id_set = set(selected_ids)
    selected_rows = [row for row in index if row["case_id"] in selected_id_set]
    if len(selected_rows) != len(selected_ids):
        raise AssertionError("selected capture rows are incomplete")

    generator = random.Random(SEED)
    order: list[int] = []
    visits: collections.Counter[str] = collections.Counter()
    expected_steps = []
    steps = VISITS * len(selected_cases)
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(selected_cases)))
            generator.shuffle(order)
        case = selected_cases[order.pop()]
        visits[case["id"]] += 1
        views = training_queries(
            case, visits[case["id"]], QUERIES_PER_PREFIX
        )
        expected_steps.append(
            {
                "step": step,
                "case_id": case["id"],
                "visit": visits[case["id"]],
                "query_count": len(views),
                "query_keys": [view.get("training_query_key") for view in views],
            }
        )
    if visits != collections.Counter({case_id: VISITS for case_id in selected_ids}):
        raise AssertionError("probe schedule does not complete four visits per case")
    query_loss_items = sum(row["query_count"] for row in expected_steps)

    DESTINATION.mkdir(exist_ok=False)
    for row in selected_rows:
        source = PARENT / row["file"]
        target = DESTINATION / row["file"]
        target.parent.mkdir(exist_ok=True, parents=True)
        os.link(source, target)
        if source.stat().st_ino != target.stat().st_ino:
            raise AssertionError(f"capture tensor is not hard-linked: {row['case_id']}")

    config = json.loads((PARENT / "config.json").read_text())
    config["capture_subset"] = {
        "schema_version": "mesh-capture-subset/v1",
        "parent": str(PARENT),
        "parent_metadata_sha256": parent_metadata,
        "previous_probe": str(OLD_PROBE),
        "previous_probe_metadata_sha256": old_probe_metadata,
        "selection": (
            "union of prior memory2 cases, both failed cases, every training case "
            "with Phi prefix >=1200 tokens, and global alignment/attention geometry "
            "extrema; ties by case ID"
        ),
        "selected_ids": selected_ids,
        "purpose": "memory stress diagnostic; not quality qualification",
        "quality_certified": False,
    }
    write_json(DESTINATION / "config.json", config)
    write_json(DESTINATION / "cases.json", selected_cases)
    write_json(DESTINATION / "index.json", selected_rows)
    destination_pre_done_hashes = {
        name: sha256(DESTINATION / name)
        for name in ("config.json", "cases.json", "index.json")
    }
    done = {
        "derived": True,
        "parent": str(PARENT),
        "parent_metadata_sha256": parent_metadata,
        "previous_probe_metadata_sha256": old_probe_metadata,
        "previous_selection_sha256": sha256(OLD_SELECTION_PATH),
        "amendment_sha256": sha256(AMENDMENT_PATH),
        "hypothesis_sha256": hypothesis_sha256,
        "campaign_sha256": campaign_sha256,
        "derived_metadata_sha256": destination_pre_done_hashes,
        "preparation_script_sha256": sha256(Path(__file__)),
        "hardlinked_capture_tensors": len(selected_rows),
        "quality_certified": False,
    }
    write_json(DESTINATION / "DONE.json", done)
    destination_hashes = {
        name: sha256(DESTINATION / name)
        for name in ("config.json", "cases.json", "index.json", "DONE.json")
    }
    selected_metrics = []
    for case_id in selected_ids:
        row = dict(metrics_by_id[case_id])
        row["source_prefix_tokens"] = by_index[case_id]["prefix_tokens"]
        selected_metrics.append(row)
    selection = {
        "schema": "mesh-multiquery-memory3-probe-selection/v1",
        "steps": steps,
        "query_loss_items": query_loss_items,
        "expected_steps": expected_steps,
        "selected_case_ids": selected_ids,
        "selected_case_count": len(selected_ids),
        "complete_visits_per_case": VISITS,
        "seed": SEED,
        "queries_per_prefix": QUERIES_PER_PREFIX,
        "original_metadata_sha256": parent_metadata,
        "previous_probe_metadata_sha256": old_probe_metadata,
        "previous_selection_sha256": sha256(OLD_SELECTION_PATH),
        "derived_capture_metadata_sha256": destination_hashes,
        "manifest_sha256": sha256(MANIFEST_PATH),
        "campaign_sha256": campaign_sha256,
        "amendment_sha256": sha256(AMENDMENT_PATH),
        "hypothesis_sha256": hypothesis_sha256,
        "preparation_script_sha256": sha256(Path(__file__)),
        "target_identity": phi["identity"],
        "target_artifact_manifest_sha256": phi["artifact_manifest"][
            "manifest_sha256"
        ],
        "target_tokenizer_artifact_sha256": tokenizer_hashes,
        "selection": {
            "prior_stress_case_ids": old_ids,
            "added_case_ids": additions,
            "failed_case_ids": sorted(FAILED_CASE_IDS),
            "long_prefix_minimum": LONG_PREFIX_MINIMUM,
            "long_prefix_case_ids": sorted(long_prefix_ids),
            "long_prefix_case_count": len(long_prefix_ids),
            "argmax_target_prefix_plus_maximum_query": total_maximum,
            "argmax_attention_proxy": attention_maximum,
            "argmax_alignment_edges": edge_maximum,
            "argmax_alignment_edges_per_target": edge_density_maximum,
            "argmax_alignment_edges_per_smaller_side": smaller_side_density_maximum,
            "argmax_target_minus_source_tokens": target_expansion_maximum,
            "argmin_target_minus_source_tokens": target_contraction_maximum,
            "geometry_extrema_case_ids": sorted(geometry_extrema),
            "tie_break": "lexicographically smallest case_id",
            "natural_maximum_query_tokens": 64,
            "comparison_queries": "original query only",
            "factual_query_search": "all stored queries across visits 1 through 4",
        },
        "exact_metrics": selected_metrics,
        "hardlinks_verified": True,
        "gpu_used": False,
        "model_weights_loaded": False,
        "quality_certified": False,
    }
    write_json(SELECTION_PATH, selection)
    print(
        json.dumps(
            {
                "selected_case_count": len(selected_ids),
                "steps": steps,
                "query_loss_items": query_loss_items,
                "added_case_ids": additions,
                "selection_sha256": sha256(SELECTION_PATH),
                "derived_capture_metadata_sha256": destination_hashes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
