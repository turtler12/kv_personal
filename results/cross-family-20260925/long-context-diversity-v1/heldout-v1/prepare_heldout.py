#!/usr/bin/env python3
"""Prepare fresh fact-disjoint held-out cases for the diversity checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


HERE = Path(__file__).resolve().parent
DIVERSITY = HERE.parent
CROSS_FAMILY = DIVERSITY.parent
REPO_ROOT = CROSS_FAMILY.parents[1]
CURRICULUM = CROSS_FAMILY / "long-context-curriculum-v1"
FROZEN_PREPARE = CURRICULUM / "prepare.py"
SEED = 20261007
BASE_COUNT = 192
CASE_COUNT = 768
TARGET_LENGTHS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
SELECTED_CHECKPOINT_SHA256 = "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"
SELECTION_SHA256 = "550ce3135e8ba7802c32f1de5a75ba3684d89af81e4144f865bb0e6fcb200158"
COMPLETION_AUDIT_SHA256 = "4f5a29623c0d9351308e33994acae03fa770bc71d8a42a4e22b4e4b411682bdf"
PROCESS_RELEASE_SHA256 = "6b40926f3dbaf6ecb1658eee7a310c5cb8c4b6065ca2acba9b9e5806bfaac726"
TOKEN_HASH_FIELDS = (
    "source_prefix_ids_sha256", "source_wrong_prefix_ids_sha256",
    "target_prefix_ids_sha256", "target_wrong_prefix_ids_sha256",
    "target_suffix_ids_sha256", "target_full_ids_sha256",
    "target_wrong_full_ids_sha256", "target_empty_ids_sha256",
)
TRAINING = DIVERSITY / "training-v1"
RECOVERY = TRAINING / "evaluation-recovery-v1"
DEFAULT_CHECKPOINT = TRAINING / "mps-v1/training/step-00256.pt"
DEFAULT_SELECTION = TRAINING / "mps-v1/training/selection-frozen.json"
DEFAULT_SCORE = RECOVERY / "mps-v1/evaluation/development-score.json"
DEFAULT_COMPLETION_AUDIT = RECOVERY / "independent-completion-review-v1.json"
DEFAULT_CHILD_DONE = RECOVERY / "mps-v1/evaluation/DONE.json"
DEFAULT_CHILD_EXIT = RECOVERY / "mps-v1/evaluation/exit.json"
DEFAULT_PARENT_DONE = RECOVERY / "mps-v1/DONE.json"
DEFAULT_PARENT_EXIT = RECOVERY / "mps-v1/exit.json"
DEFAULT_SUPERVISOR_EXIT = RECOVERY / "mps-v1-supervisor-exit.json"
DEFAULT_PROCESS_RELEASE = RECOVERY / "completed-process-release-v1.json"
DEFAULT_PLAN = HERE / "PLAN.md"


def _load_prepare() -> ModuleType:
    name = "_frozen_long_context_prepare_for_diversity_heldout"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, FROZEN_PREPARE)
    if spec is None or spec.loader is None:
        raise ImportError(FROZEN_PREPARE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_prepare()


def _binding(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    actual = PREPARE.file_sha(resolved)
    if not resolved.is_file() or (expected_sha256 is not None and actual != expected_sha256):
        raise ValueError(f"bound input changed: {path}")
    return {"path": str(resolved), "sha256": actual, "bytes": resolved.stat().st_size}


def _verify_binding(value: Any, label: str) -> Path:
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "bytes"}:
        raise ValueError(f"{label} binding is invalid")
    path = Path(value["path"]).resolve(strict=True)
    if (not path.is_file() or path.stat().st_size != value["bytes"]
            or PREPARE.file_sha(path) != value["sha256"]):
        raise ValueError(f"{label} binding changed")
    return path


def _protocol_bound_case_inputs() -> list[Path]:
    paths: set[Path] = set()
    for protocol in CROSS_FAMILY.rglob("protocol*.json"):
        try:
            value = json.loads(protocol.read_bytes())
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"protocol exclusion input is unreadable: {protocol}") from error

        def visit(item: Any) -> None:
            if isinstance(item, dict):
                candidate = item.get("path")
                if (isinstance(candidate, str) and candidate.endswith(".json")
                        and any(word in Path(candidate).name.lower()
                                for word in ("case", "heldout", "expanded-dev"))):
                    path = Path(candidate)
                    if not path.is_absolute():
                        path = REPO_ROOT / path
                    if not path.is_file():
                        raise ValueError(f"protocol-bound exclusion does not exist: {candidate}")
                    if "sha256" in item and PREPARE.file_sha(path) != item["sha256"]:
                        raise ValueError(f"protocol-bound exclusion SHA mismatch: {candidate}")
                    if "bytes" in item and path.stat().st_size != item["bytes"]:
                        raise ValueError(f"protocol-bound exclusion byte count mismatch: {candidate}")
                    paths.add(path.resolve())
                for nested in item.values():
                    visit(nested)
            elif isinstance(item, list):
                for nested in item:
                    visit(nested)
        visit(value)
    return sorted(paths)


def exclusion_paths(explicit: Iterable[Path] = ()) -> list[Path]:
    paths = set(PREPARE.discover_case_artifacts(root=CROSS_FAMILY, omit=HERE))
    paths.update(_protocol_bound_case_inputs())
    paths.update(Path(path).resolve(strict=True) for path in explicit)
    required = [
        CURRICULUM / f"heldout-v1/data-v{version}/heldout-cases.json" for version in (1, 2)
    ] + [
        DIVERSITY / f"data-v1/{split}-cases.json" for split in ("train", "dev")
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.add(path.resolve())
    return sorted(paths)


def make_base(rng: random.Random, index: int) -> dict[str, Any]:
    query_index = index % 8
    names = rng.sample(PREPARE.NAMES, 8)
    colors = [rng.choice(COLORS) for _ in names]
    colors[query_index] = COLORS[(index // 8) % 8]
    if all(color == colors[query_index] for color in colors):
        colors[(query_index + 1) % 8] = COLORS[(COLORS.index(colors[query_index]) + 1) % 8]
    facts = list(zip(names, colors, strict=True))
    return {"base_id": f"heldout-{SEED}-{index:03d}", "query_index": query_index,
            "facts": facts, "facts_sha256": PREPARE.factual_identity(facts)}


def token_ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def _token_metadata(case: Mapping[str, Any], source_tokenizer: Any,
                    target_tokenizer: Any) -> dict[str, Any]:
    def encode(tokenizer: Any, text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))
    sequences = {
        "source_prefix_ids_sha256": encode(source_tokenizer, case["prefix"]),
        "source_wrong_prefix_ids_sha256": encode(source_tokenizer, case["wrong_prefix"]),
        "target_prefix_ids_sha256": encode(target_tokenizer, case["prefix"]),
        "target_wrong_prefix_ids_sha256": encode(target_tokenizer, case["wrong_prefix"]),
        "target_suffix_ids_sha256": encode(target_tokenizer, case["suffix"]),
        "target_full_ids_sha256": encode(target_tokenizer, case["prefix"] + case["suffix"]),
        "target_wrong_full_ids_sha256": encode(target_tokenizer, case["wrong_prefix"] + case["suffix"]),
        "target_empty_ids_sha256": encode(target_tokenizer, case["empty"]),
    }
    if (sequences["target_full_ids_sha256"] != sequences["target_prefix_ids_sha256"]
            + sequences["target_suffix_ids_sha256"]
            or sequences["target_wrong_full_ids_sha256"]
            != sequences["target_wrong_prefix_ids_sha256"] + sequences["target_suffix_ids_sha256"]):
        raise ValueError("target tokenization crosses prefix/suffix boundary")
    if (len(sequences["source_prefix_ids_sha256"]) != len(sequences["source_wrong_prefix_ids_sha256"])
            or len(sequences["target_prefix_ids_sha256"])
            != len(sequences["target_wrong_prefix_ids_sha256"])):
        raise ValueError("counterfactual changes cache geometry")
    if (len(sequences["source_prefix_ids_sha256"]) > 2048
            or len(sequences["source_wrong_prefix_ids_sha256"]) > 2048):
        raise ValueError("source context exceeds 2048 tokens")
    return {
        "source_prefix_tokens": len(sequences["source_prefix_ids_sha256"]),
        "target_prefix_tokens": len(sequences["target_prefix_ids_sha256"]),
        "target_suffix_tokens": len(sequences["target_suffix_ids_sha256"]),
        "target_empty_tokens": len(sequences["target_empty_ids_sha256"]),
        **{field: token_ids_sha256(ids) for field, ids in sequences.items()},
    }


def generate_cases(source_tokenizer: Any, target_tokenizer: Any, *, helper: ModuleType,
                   excluded: set[str]) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    claimed_by_base: dict[str, str] = {}
    accepted = attempts = 0
    while accepted < BASE_COUNT:
        attempts += 1
        if attempts > BASE_COUNT * 1000:
            raise ValueError("could not generate 192 fact-disjoint held-out bases")
        base = make_base(rng, accepted)
        try:
            rendered = PREPARE.render_base(base, "heldout", helper, source_tokenizer, target_tokenizer)
        except ValueError as error:
            if "counterfactual" in str(error):
                continue
            raise
        for case in rendered:
            case.update(_token_metadata(case, source_tokenizer, target_tokenizer))
            case["wrong_facts_sha256"] = PREPARE.factual_identity(
                [(fact["name"], fact["color"]) for fact in case["wrong_facts"]])
        identities = {base["facts_sha256"]} | {case["wrong_facts_sha256"] for case in rendered}
        if identities & excluded or any(identity in claimed_by_base for identity in identities):
            continue
        for identity in identities:
            claimed_by_base[identity] = base["base_id"]
        cases.extend(rendered)
        accepted += 1
    return cases


def _facts(case: Mapping[str, Any], field: str) -> list[tuple[str, str]]:
    value = case.get(field)
    if not isinstance(value, list) or len(value) != 8:
        raise ValueError(f"case requires exactly eight {field}")
    facts = []
    for fact in value:
        if not isinstance(fact, dict) or set(fact) != {"name", "color"}:
            raise ValueError(f"{field} entries must contain exactly name and color")
        facts.append((fact["name"], fact["color"]))
    return facts


def _reencode(case: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any) -> None:
    if any(case.get(key) != value for key, value in
           _token_metadata(case, source_tokenizer, target_tokenizer).items()):
        raise ValueError("recorded tokenizer length or ID hash differs from actual IDs")


def factual_identity_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_base: dict[str, dict[str, Any]] = {}
    for case in cases:
        entry = by_base.setdefault(case["base_id"],
                                   {"original": case["base_facts_sha256"], "swapped": set()})
        entry["swapped"].add(case["wrong_facts_sha256"])
    serializable = {base: {"original": value["original"], "swapped": sorted(value["swapped"])}
                    for base, value in sorted(by_base.items())}
    originals = sorted({value["original"] for value in serializable.values()})
    swapped = sorted({identity for value in serializable.values() for identity in value["swapped"]})
    combined = sorted(set(originals) | set(swapped))
    return {"original_count": len(originals), "original_sorted_sha256": PREPARE.canonical_sha(originals),
            "swapped_count": len(swapped), "swapped_sorted_sha256": PREPARE.canonical_sha(swapped),
            "original_and_swapped_count": len(combined),
            "original_and_swapped_sorted_sha256": PREPARE.canonical_sha(combined), "by_base": serializable}


def _manifest_exclusions(manifest: Mapping[str, Any]) -> set[str]:
    exclusions = manifest.get("exclusions")
    if not isinstance(exclusions, dict) or not isinstance(exclusions.get("inputs"), list):
        raise ValueError("manifest exclusion inventory is invalid")
    paths = [_verify_binding(binding, f"exclusion input {index}")
             for index, binding in enumerate(exclusions["inputs"])]
    identities, inventory = PREPARE.read_exclusion_inputs(paths)
    if (inventory != exclusions["inputs"] or exclusions.get("factual_identities") != len(identities)
            or exclusions.get("sorted_factual_identities_sha256")
            != PREPARE.canonical_sha(sorted(identities))):
        raise ValueError("manifest exclusion inventory or identities changed")
    return identities


def validate_data(cases: Sequence[dict[str, Any]], manifest: Mapping[str, Any], *,
                  source_tokenizer: Any | None = None, target_tokenizer: Any | None = None,
                  excluded_identities: set[str] | None = None) -> None:
    if len(cases) != CASE_COUNT or len({case.get("id") for case in cases}) != CASE_COUNT:
        raise ValueError("held-out case count or IDs changed")
    excluded = _manifest_exclusions(manifest) if excluded_identities is None else excluded_identities
    identities_by_base: dict[str, set[str]] = {}
    pair_counts: Counter[tuple[int, str, int]] = Counter()
    joint_placement_counts: Counter[tuple[int, int, str, str]] = Counter()
    placement_counts: Counter[tuple[int, str]] = Counter()
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    renders: set[str] = set()
    for case in cases:
        grouped.setdefault(case["base_id"], []).append(case)
        facts, wrong = _facts(case, "facts"), _facts(case, "wrong_facts")
        identity, wrong_identity = PREPARE.factual_identity(facts), PREPARE.factual_identity(wrong)
        if (identity != case.get("base_facts_sha256") or wrong_identity != case.get("wrong_facts_sha256")
                or {identity, wrong_identity} & excluded):
            raise ValueError("case factual identity overlaps exclusions or metadata")
        owner = identities_by_base.setdefault(case["base_id"], set())
        owner.update((identity, wrong_identity))
        query = case["query_record_index"]
        if (len({name for name, _ in facts}) != 8 or case["answer"] != facts[query][1]
                or case["wrong_answer"] != wrong[query][1] or case["wrong_answer"] == case["answer"]
                or sorted(facts) == sorted(wrong)):
            raise ValueError("counterfactual facts or query answer are invalid")
        if (sorted(name for name, _ in facts) != sorted(name for name, _ in wrong)
                or sorted(color for _, color in facts) != sorted(color for _, color in wrong)):
            raise ValueError("counterfactual does not preserve names and existing colors")
        pair_counts[(case["bucket"], case["answer"], query)] += 1
        placement_counts[(case["bucket"], case["placement"])] += 1
        joint_placement_counts[(case["bucket"], query, case["answer"], case["placement"])] += 1
        if (case.get("target_prefix_tokens_requested") != case["bucket"]
                or abs(case.get("target_prefix_tokens", -10000) - case["bucket"]) > 8):
            raise ValueError("target prefix is outside nominal bucket tolerance")
        render = PREPARE.canonical_sha((case.get("prefix"), case.get("suffix"), case.get("answer")))
        if render in renders:
            raise ValueError("held-out rendering is duplicated")
        renders.add(render)
        if source_tokenizer is not None and target_tokenizer is not None:
            _reencode(case, source_tokenizer, target_tokenizer)
    claimed: dict[str, str] = {}
    for base, identities in identities_by_base.items():
        for identity in identities:
            if identity in claimed and claimed[identity] != base:
                raise ValueError("factual identity shared across distinct bases")
            claimed[identity] = base
    if len(grouped) != BASE_COUNT:
        raise ValueError("independent factual base count changed")
    for base, rows in grouped.items():
        if ({row["bucket"] for row in rows} != set(TARGET_LENGTHS) or len(rows) != 4
                or len({row["base_facts_sha256"] for row in rows}) != 1
                or len({row["answer"] for row in rows}) != 1
                or len({row["query_record_index"] for row in rows}) != 1):
            raise ValueError(f"base correlations changed: {base}")
        first = rows[0]
        if any(row["facts"] != first["facts"] or row["wrong_facts"] != first["wrong_facts"]
               or row["suffix"] != first["suffix"] or row["empty"] != first["empty"]
               for row in rows):
            raise ValueError(f"ordered facts, counterfactual, or question changed across lengths: {base}")
    expected_pairs = {(bucket, color, query): 3 for bucket in TARGET_LENGTHS
                      for color in COLORS for query in range(8)}
    if pair_counts != Counter(expected_pairs):
        raise ValueError("query/color assignments are not jointly balanced")
    if placement_counts != Counter({(bucket, placement): 64 for bucket in TARGET_LENGTHS
                                    for placement in PLACEMENTS}):
        raise ValueError("placements are not balanced")
    expected_joint_placement = Counter({
        (bucket, query, color, placement): 1 for bucket in TARGET_LENGTHS
        for query in range(8) for color in COLORS for placement in PLACEMENTS
    })
    if joint_placement_counts != expected_joint_placement:
        raise ValueError("each query/color cell must contain one case per filler placement")
    metadata = {case["id"]: PREPARE.canonical_sha(case) for case in cases}
    if (manifest.get("schema") != "cross-family-long-context-heldout/v1"
            or manifest.get("seed") != SEED
            or manifest.get("all_metadata_hashes")
            != {"cases": metadata, "aggregate": PREPARE.canonical_sha(metadata)}
            or manifest.get("cases") != {"heldout-cases.json": hashlib.sha256(PREPARE.json_bytes(cases)).hexdigest()}
            or manifest.get("factual_identities") != factual_identity_summary(cases)):
        raise ValueError("manifest metadata changed")


def validate_completion_inputs(paths: Mapping[str, Path]) -> None:
    selection = json.loads(paths["selection"].read_text())
    score = json.loads(paths["development_score"].read_text())
    audit = json.loads(paths["completion_audit"].read_text())
    child_done = json.loads(paths["child_done"].read_text())
    parent_done = json.loads(paths["parent_done"].read_text())
    child_exit = json.loads(paths["child_exit"].read_text())
    parent_exit = json.loads(paths["parent_exit"].read_text())
    supervisor = json.loads(paths["supervisor_exit"].read_text())
    process_release = json.loads(paths["process_release"].read_text())
    if (selection.get("step") != 256 or selection.get("sha256") != SELECTED_CHECKPOINT_SHA256
            or selection.get("frozen_before_controls") is not True):
        raise ValueError("selected diversity checkpoint provenance is invalid")
    gates = score.get("gates")
    if (score.get("development_count_gates_passed") is not True or not isinstance(gates, dict)
            or not gates or any(value is not True for value in gates.values())
            or score.get("development_questions") != 1024 or score.get("development_documents") != 128
            or score.get("independent_factual_bases") != 32
            or len(score.get("measurement_groups", [])) != 14):
        raise ValueError("completed diversity development gates are invalid")
    expected_done = {"selected_step": 256, "training_performed": False,
                     "reselection_performed": False, "total_scored_rows": 14336}
    for label, done in (("child", child_done), ("parent", parent_done)):
        if any(done.get(key) != value for key, value in expected_done.items()):
            raise ValueError(f"{label} recovery completion is invalid")
    if child_exit != {"exit_code": 0, "status": "done"} or parent_exit != child_exit:
        raise ValueError("recovery lifecycle exit is invalid")
    release = supervisor.get("process_release")
    if (supervisor.get("exit_code") != 0 or supervisor.get("driver_exit_code") != 0
            or not isinstance(release, dict) or release.get("released") is not True
            or release.get("owned_driver_returned") is not True or release.get("conflicts_after") != []):
        raise ValueError("recovery supervisor release is invalid")
    if (audit.get("verdict") != "PASS_RECOVERY_EXECUTION_AND_DEVELOPMENT_SCORER_REPLAY"
            or audit.get("fresh_heldout_eligible") is not True
            or audit.get("run_complete") is not True
            or audit.get("development_gates_passed") is not True
            or audit.get("combined", {}).get("selected_step") != 256):
        raise ValueError("independent recovery completion audit is invalid")
    owned = process_release.get("owned_pids")
    lifecycle = process_release.get("lifecycle")
    if (process_release.get("schema") != "cross-family-recovery-process-release/v1"
            or process_release.get("exec_exit_code") != 0
            or not isinstance(owned, list) or not owned
            or any(row.get("absent") is not True for row in owned)
            or not isinstance(lifecycle, dict)
            or any(row.get("exit_code") != 0 for row in lifecycle.values())
            or process_release.get("supervisor_process_release") != release
            or process_release.get("canonical_lock", {}).get("acquired_and_released_without_unlink") is not True):
        raise ValueError("completed process release evidence is invalid")


def length_summary(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {str(bucket): {"count": len(rows := [case for case in cases if case["bucket"] == bucket]),
                          "target_prefix_tokens_min": min(row["target_prefix_tokens"] for row in rows),
                          "target_prefix_tokens_max": max(row["target_prefix_tokens"] for row in rows),
                          "source_prefix_tokens_min": min(row["source_prefix_tokens"] for row in rows),
                          "source_prefix_tokens_max": max(row["source_prefix_tokens"] for row in rows)}
            for bucket in TARGET_LENGTHS}


def build_manifest(cases: list[dict[str, Any]], *, source_path: Path, target_path: Path,
                   exclusion_inventory: list[dict[str, Any]], excluded: set[str], helper_path: Path,
                   completion_paths: Mapping[str, Path]) -> dict[str, Any]:
    metadata = {case["id"]: PREPARE.canonical_sha(case) for case in cases}
    return {
        "schema": "cross-family-long-context-heldout/v1", "quality_certified": False,
        "seed": SEED, "generator": _binding(Path(__file__)), "frozen_prepare": _binding(FROZEN_PREPARE),
        "frozen_length_helper": _binding(helper_path),
        "tokenizers": {"source": {"path": str(source_path.resolve()),
                                     "artifacts": PREPARE.tokenizer_artifacts(source_path)},
                       "target": {"path": str(target_path.resolve()),
                                     "artifacts": PREPARE.tokenizer_artifacts(target_path)}},
        "selected_inputs": {name: _binding(path, expected_sha256={
            "checkpoint": SELECTED_CHECKPOINT_SHA256, "selection": SELECTION_SHA256,
            "completion_audit": COMPLETION_AUDIT_SHA256,
            "process_release": PROCESS_RELEASE_SHA256}.get(name))
                            for name, path in completion_paths.items()},
        "requested": {"independent_fact_sets": BASE_COUNT, "target_prefix_tokens": list(TARGET_LENGTHS)},
        "actual": {"independent_fact_sets": len({case["base_id"] for case in cases}),
                   "cases": len(cases), "lengths": length_summary(cases)},
        "correlations_across_lengths": {"variants_per_base": 4, "same_facts": True,
                                         "same_query": True, "buckets": list(TARGET_LENGTHS)},
        "balance": {"query_answer_pairs_per_bucket": 3,
                    "each_query_answer_pair_has_one_per_placement": True,
                    "placements_per_bucket": {placement: 64 for placement in PLACEMENTS}},
        "exclusions": {"inputs": exclusion_inventory, "factual_identities": len(excluded),
                       "sorted_factual_identities_sha256": PREPARE.canonical_sha(sorted(excluded))},
        "all_metadata_hashes": {"cases": metadata, "aggregate": PREPARE.canonical_sha(metadata)},
        "factual_identities": factual_identity_summary(cases),
        "cases": {"heldout-cases.json": hashlib.sha256(PREPARE.json_bytes(cases)).hexdigest()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tokenizer", required=True, type=Path)
    parser.add_argument("--target-tokenizer", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "data-v1")
    parser.add_argument("--helper", type=Path, default=PREPARE.DEFAULT_HELPER)
    parser.add_argument("--exclude-cases", action="append", default=[], type=Path)
    for name, default in (("checkpoint", DEFAULT_CHECKPOINT), ("selection", DEFAULT_SELECTION),
                          ("development_score", DEFAULT_SCORE),
                          ("completion_audit", DEFAULT_COMPLETION_AUDIT),
                          ("child_done", DEFAULT_CHILD_DONE), ("child_exit", DEFAULT_CHILD_EXIT),
                          ("parent_done", DEFAULT_PARENT_DONE), ("parent_exit", DEFAULT_PARENT_EXIT),
                          ("supervisor_exit", DEFAULT_SUPERVISOR_EXIT),
                          ("process_release", DEFAULT_PROCESS_RELEASE), ("plan", DEFAULT_PLAN)):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=default)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    args.output.mkdir(parents=True, exist_ok=True)
    destinations = [args.output / "heldout-cases.json", args.output / "manifest.json"]
    if existing := [path for path in destinations if path.exists()]:
        raise FileExistsError("refusing to overwrite held-out artifacts: "
                              + ", ".join(path.name for path in existing))
    completion_paths = {name: getattr(args, name) for name in (
        "checkpoint", "selection", "development_score", "completion_audit", "child_done",
        "child_exit", "parent_done", "parent_exit", "supervisor_exit", "process_release", "plan")}
    validate_completion_inputs(completion_paths)
    from transformers import AutoTokenizer
    paths = exclusion_paths(args.exclude_cases)
    excluded, inventory = PREPARE.read_exclusion_inputs(paths)
    source = AutoTokenizer.from_pretrained(str(args.source_tokenizer), local_files_only=True,
                                           trust_remote_code=False)
    target = AutoTokenizer.from_pretrained(str(args.target_tokenizer), local_files_only=True,
                                           trust_remote_code=False)
    helper = PREPARE.load_frozen_helper(args.helper)
    cases = generate_cases(source, target, helper=helper, excluded=excluded)
    manifest = build_manifest(cases, source_path=args.source_tokenizer, target_path=args.target_tokenizer,
                              exclusion_inventory=inventory, excluded=excluded,
                              helper_path=args.helper, completion_paths=completion_paths)
    validate_data(cases, manifest, source_tokenizer=source, target_tokenizer=target)
    PREPARE.publish_json(destinations, [cases, manifest])
    print(json.dumps(manifest["actual"], sort_keys=True))


if __name__ == "__main__":
    main()
