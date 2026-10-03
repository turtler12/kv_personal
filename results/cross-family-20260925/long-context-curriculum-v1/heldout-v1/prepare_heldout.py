#!/usr/bin/env python3
"""Prepare the fresh, fact-disjoint long-context held-out set using local tokenizers."""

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
CURRICULUM = HERE.parent
CROSS_FAMILY = CURRICULUM.parent
REPO_ROOT = CROSS_FAMILY.parents[1]
FROZEN_PREPARE = CURRICULUM / "prepare.py"
SEED = 20261004
BASE_COUNT = 192
CASE_COUNT = 768
TARGET_LENGTHS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
SELECTED_CHECKPOINT_SHA256 = "0d5282333850621e12a6d628925738feb6e28dab4d4fb890e7c5b308092b0bf6"
SELECTION_SHA256 = "0871a24504241b30445a5e3ca833680d42fca5d0988944382942f5a93c2d6f7c"
DEV_COMPLETION_AUDIT_SHA256 = "d6dbea4862827c0f8ff13fa0512bf273d2a520aefc61bd31248bc1f6c1b1eef4"
TOKEN_HASH_FIELDS = (
    "source_prefix_ids_sha256",
    "source_wrong_prefix_ids_sha256",
    "target_prefix_ids_sha256",
    "target_wrong_prefix_ids_sha256",
    "target_suffix_ids_sha256",
    "target_full_ids_sha256",
    "target_wrong_full_ids_sha256",
    "target_empty_ids_sha256",
)
DEFAULT_CHECKPOINT = CURRICULUM / "training-v1/mps-v2/training/step-00256.pt"
DEFAULT_SELECTION = CURRICULUM / "training-v1/mps-v2/training/selection-frozen.json"
DEFAULT_DEV_AUDIT = CURRICULUM / "training-v1/independent-completion-review-v2.json"


def _load_prepare() -> ModuleType:
    name = "_frozen_long_context_prepare"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, FROZEN_PREPARE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {FROZEN_PREPARE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_prepare()


def _binding(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"bound input is not a file: {path}")
    actual = PREPARE.file_sha(resolved)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"bound input SHA mismatch for {path}: {actual}")
    return {"path": str(resolved), "sha256": actual, "bytes": resolved.stat().st_size}


def _verify_binding(value: Any, label: str) -> Path:
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "bytes"}:
        raise ValueError(f"{label} binding must contain exactly path, sha256 and bytes")
    path = Path(value["path"]).resolve(strict=True)
    if (
        not path.is_file()
        or isinstance(value["bytes"], bool)
        or not isinstance(value["bytes"], int)
        or value["bytes"] <= 0
        or path.stat().st_size != value["bytes"]
        or PREPARE.file_sha(path) != value["sha256"]
    ):
        raise ValueError(f"{label} bytes or SHA-256 differ from binding")
    return path


def _protocol_bound_case_inputs() -> list[Path]:
    paths: set[Path] = set()
    for protocol in CROSS_FAMILY.rglob("protocol*.json"):
        try:
            value = json.loads(protocol.read_bytes())
        except (OSError, json.JSONDecodeError):
            raise ValueError(f"protocol exclusion input is unreadable: {protocol}")

        def visit(item: Any) -> None:
            if isinstance(item, dict):
                candidate = item.get("path")
                if (
                    isinstance(candidate, str)
                    and candidate.endswith(".json")
                    and any(word in Path(candidate).name.lower() for word in ("case", "heldout", "expanded-dev"))
                ):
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
        CURRICULUM / f"data-v{version}/{split}-cases.json"
        for version in (1, 2) for split in ("train", "dev")
    ] + [
        CURRICULUM / f"training-v1/expanded-dev-v{version}.json"
        for version in (1, 2)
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
    return {
        "base_id": f"heldout-{SEED}-{index:03d}",
        "query_index": query_index,
        "facts": facts,
        "facts_sha256": PREPARE.factual_identity(facts),
    }


def token_ids_sha256(ids: Sequence[int]) -> str:
    payload = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _token_metadata(
    case: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any,
) -> dict[str, Any]:
    def encode(tokenizer: Any, text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    source_prefix = encode(source_tokenizer, case["prefix"])
    source_wrong = encode(source_tokenizer, case["wrong_prefix"])
    target_prefix = encode(target_tokenizer, case["prefix"])
    target_wrong = encode(target_tokenizer, case["wrong_prefix"])
    target_suffix = encode(target_tokenizer, case["suffix"])
    target_full = encode(target_tokenizer, case["prefix"] + case["suffix"])
    target_wrong_full = encode(target_tokenizer, case["wrong_prefix"] + case["suffix"])
    target_empty = encode(target_tokenizer, case["empty"])
    if target_prefix + target_suffix != target_full:
        raise ValueError("target tokenization crosses original prefix/suffix boundary")
    if target_wrong + target_suffix != target_wrong_full:
        raise ValueError("target tokenization crosses counterfactual prefix/suffix boundary")
    if len(source_prefix) != len(source_wrong) or len(target_prefix) != len(target_wrong):
        raise ValueError("counterfactual changes cache geometry")
    if len(source_prefix) > 2048:
        raise ValueError("source prefix exceeds TinyLlama context limit")
    sequences = {
        "source_prefix_ids_sha256": source_prefix,
        "source_wrong_prefix_ids_sha256": source_wrong,
        "target_prefix_ids_sha256": target_prefix,
        "target_wrong_prefix_ids_sha256": target_wrong,
        "target_suffix_ids_sha256": target_suffix,
        "target_full_ids_sha256": target_full,
        "target_wrong_full_ids_sha256": target_wrong_full,
        "target_empty_ids_sha256": target_empty,
    }
    return {
        "source_prefix_tokens": len(source_prefix),
        "target_prefix_tokens": len(target_prefix),
        "target_suffix_tokens": len(target_suffix),
        "target_empty_tokens": len(target_empty),
        **{field: token_ids_sha256(ids) for field, ids in sequences.items()},
    }


def generate_cases(
    source_tokenizer: Any, target_tokenizer: Any, *, helper: ModuleType,
    excluded: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    claimed_by_base: dict[str, str] = {}
    accepted = 0
    attempts = 0
    while accepted < BASE_COUNT:
        attempts += 1
        if attempts > BASE_COUNT * 1000:
            raise ValueError("could not generate 192 fact-disjoint held-out bases")
        base = make_base(rng, accepted)
        try:
            rendered = PREPARE.render_base(
                base, "heldout", helper, source_tokenizer, target_tokenizer,
            )
        except ValueError as error:
            if "counterfactual" in str(error):
                continue
            raise
        for case in rendered:
            case.update(_token_metadata(case, source_tokenizer, target_tokenizer))
            case["wrong_facts_sha256"] = PREPARE.factual_identity(
                [(fact["name"], fact["color"]) for fact in case["wrong_facts"]]
            )
        identities = {base["facts_sha256"]}
        identities.update(
            PREPARE.factual_identity([(fact["name"], fact["color"]) for fact in case["wrong_facts"]])
            for case in rendered
        )
        if identities & excluded:
            continue
        if any(identity in claimed_by_base for identity in identities):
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
    facts: list[tuple[str, str]] = []
    for fact in value:
        if not isinstance(fact, dict) or set(fact) != {"name", "color"}:
            raise ValueError(f"{field} entries must contain exactly name and color")
        name, color = fact["name"], fact["color"]
        if not isinstance(name, str) or not isinstance(color, str):
            raise ValueError(f"{field} names and colors must be strings")
        facts.append((name, color))
    return facts


def _reencode(case: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any) -> None:
    actual = _token_metadata(case, source_tokenizer, target_tokenizer)
    if any(case.get(key) != value for key, value in actual.items()):
        raise ValueError("recorded tokenizer length or ID hash differs from actual IDs")


def factual_identity_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_base: dict[str, dict[str, Any]] = {}
    for case in cases:
        base_id = case["base_id"]
        entry = by_base.setdefault(base_id, {"original": case["base_facts_sha256"], "swapped": set()})
        entry["swapped"].add(case["wrong_facts_sha256"])
    serializable = {
        base_id: {"original": value["original"], "swapped": sorted(value["swapped"])}
        for base_id, value in sorted(by_base.items())
    }
    originals = sorted({value["original"] for value in serializable.values()})
    swapped = sorted({identity for value in serializable.values() for identity in value["swapped"]})
    combined = sorted(set(originals) | set(swapped))
    return {
        "original_count": len(originals),
        "original_sorted_sha256": PREPARE.canonical_sha(originals),
        "swapped_count": len(swapped),
        "swapped_sorted_sha256": PREPARE.canonical_sha(swapped),
        "original_and_swapped_count": len(combined),
        "original_and_swapped_sorted_sha256": PREPARE.canonical_sha(combined),
        "by_base": serializable,
    }


def _manifest_exclusions(manifest: Mapping[str, Any]) -> set[str]:
    exclusions = manifest.get("exclusions")
    if not isinstance(exclusions, dict) or not isinstance(exclusions.get("inputs"), list):
        raise ValueError("manifest exclusion inventory is invalid")
    paths: list[Path] = []
    for index, binding in enumerate(exclusions["inputs"]):
        paths.append(_verify_binding(binding, f"exclusion input {index}"))
    identities, inventory = PREPARE.read_exclusion_inputs(paths)
    if inventory != exclusions["inputs"]:
        raise ValueError("manifest exclusion inventory order or binding changed")
    if (
        exclusions.get("factual_identities") != len(identities)
        or exclusions.get("sorted_factual_identities_sha256") != PREPARE.canonical_sha(sorted(identities))
    ):
        raise ValueError("manifest exclusion identity summary changed")
    return identities


def validate_data(
    cases: Sequence[dict[str, Any]], manifest: Mapping[str, Any], *,
    source_tokenizer: Any | None = None, target_tokenizer: Any | None = None,
    excluded_identities: set[str] | None = None,
) -> None:
    """Validate frozen held-out structure; tokenizers enable full token-ID geometry checks."""
    if len(cases) != CASE_COUNT or manifest.get("schema") != "cross-family-long-context-heldout/v1":
        raise ValueError("held-out schema or case count is invalid")
    if (source_tokenizer is None) != (target_tokenizer is None):
        raise ValueError("source and target tokenizers must be supplied together")
    excluded = _manifest_exclusions(manifest) if excluded_identities is None else excluded_identities
    groups: dict[str, list[dict[str, Any]]] = {}
    renders: set[str] = set()
    claimed: dict[str, str] = {}
    bucket_counts: Counter[int] = Counter()
    placement_counts: dict[int, Counter[str]] = {bucket: Counter() for bucket in TARGET_LENGTHS}
    joint_counts: dict[int, Counter[tuple[int, str]]] = {bucket: Counter() for bucket in TARGET_LENGTHS}
    joint_placement_counts: dict[int, Counter[tuple[int, str, str]]] = {
        bucket: Counter() for bucket in TARGET_LENGTHS
    }
    for case in cases:
        base_id = case.get("base_id")
        if not isinstance(base_id, str):
            raise ValueError("case base_id is invalid")
        groups.setdefault(base_id, []).append(case)
        facts, wrong = _facts(case, "facts"), _facts(case, "wrong_facts")
        if len({name for name, _ in facts}) != 8:
            raise ValueError("original facts must contain eight unique names")
        identity = PREPARE.factual_identity(facts)
        wrong_identity = PREPARE.factual_identity(wrong)
        if (
            identity != case.get("base_facts_sha256")
            or wrong_identity != case.get("wrong_facts_sha256")
            or {identity, wrong_identity} & excluded
        ):
            raise ValueError("held-out factual identity overlaps exclusions or metadata")
        for value in (identity, wrong_identity):
            owner = claimed.setdefault(value, base_id)
            if owner != base_id:
                raise ValueError("factual identity is shared across distinct held-out bases")
        query = case.get("query_record_index")
        if isinstance(query, bool) or not isinstance(query, int) or not 0 <= query < 8:
            raise ValueError("query record index is invalid")
        if (
            case.get("answer") != facts[query][1]
            or case.get("wrong_answer") != wrong[query][1]
            or not isinstance(case.get("wrong_answer"), str)
            or not case["wrong_answer"]
        ):
            raise ValueError("answer does not match queried factual assignment")
        changed = [index for index, pair in enumerate(zip(facts, wrong, strict=True)) if pair[0] != pair[1]]
        if len(changed) != 2 or query not in changed or case["answer"] == case["wrong_answer"]:
            raise ValueError("counterfactual is not a queried two-fact swap")
        if [name for name, _ in facts] != [name for name, _ in wrong] or sorted(color for _, color in facts) != sorted(color for _, color in wrong):
            raise ValueError("counterfactual does not preserve names and existing colors")
        bucket = case.get("bucket")
        if bucket not in TARGET_LENGTHS or case.get("target_prefix_tokens_requested") != bucket:
            raise ValueError("case bucket is invalid")
        if abs(case.get("target_prefix_tokens", -10000) - bucket) > 8:
            raise ValueError("target prefix is outside nominal bucket tolerance")
        placement = case.get("placement")
        if not isinstance(placement, str) or placement not in PLACEMENTS:
            raise ValueError("case placement is invalid")
        bucket_counts[bucket] += 1
        placement_counts[bucket][placement] += 1
        joint_counts[bucket][(query, case["answer"])] += 1
        joint_placement_counts[bucket][(query, case["answer"], placement)] += 1
        render = PREPARE.canonical_sha((case.get("prefix"), case.get("suffix"), case.get("answer")))
        if render in renders:
            raise ValueError("held-out rendering is duplicated")
        renders.add(render)
        if source_tokenizer is not None:
            _reencode(case, source_tokenizer, target_tokenizer)
    if len(groups) != BASE_COUNT:
        raise ValueError("held-out factual independence count is invalid")
    for base_id, variants in groups.items():
        try:
            index = int(base_id.rsplit("-", 1)[1])
        except (ValueError, IndexError) as error:
            raise ValueError("base ID does not end in its deterministic index") from error
        if sorted(case["bucket"] for case in variants) != list(TARGET_LENGTHS):
            raise ValueError("each base must have one rendering per length")
        first = variants[0]
        expected_query = index % 8
        expected_answer = COLORS[(index // 8) % 8]
        if any(
            case["facts"] != first["facts"]
            or case["query_record_index"] != expected_query
            or case["answer"] != expected_answer
            or case["base_document_sha256"] != first["base_document_sha256"]
            or case["placement"] != PLACEMENTS[(index + TARGET_LENGTHS.index(case["bucket"])) % 3]
            for case in variants
        ):
            raise ValueError("base correlation, orthogonal assignment, or placement changed")
    expected_joint = {(query, color): 3 for query in range(8) for color in COLORS}
    if bucket_counts != Counter({bucket: BASE_COUNT for bucket in TARGET_LENGTHS}):
        raise ValueError("per-bucket case counts are invalid")
    if any(counts != Counter({placement: 64 for placement in PLACEMENTS}) for counts in placement_counts.values()):
        raise ValueError("per-bucket placements are not balanced")
    if any(dict(counts) != expected_joint for counts in joint_counts.values()):
        raise ValueError("query position and answer color are not jointly balanced")
    expected_joint_placement = {
        (query, color, placement): 1
        for query in range(8) for color in COLORS for placement in PLACEMENTS
    }
    if any(dict(counts) != expected_joint_placement for counts in joint_placement_counts.values()):
        raise ValueError("each query/color cell must contain one case per filler placement")
    if manifest.get("factual_identities") != factual_identity_summary(cases):
        raise ValueError("held-out factual identity inventory differs from manifest")
    metadata = {case["id"]: PREPARE.canonical_sha(case) for case in cases}
    declared = manifest.get("all_metadata_hashes")
    if not isinstance(declared, dict) or declared.get("cases") != metadata or declared.get("aggregate") != PREPARE.canonical_sha(metadata):
        raise ValueError("case metadata hashes differ from manifest")
    if manifest.get("cases", {}).get("heldout-cases.json") != hashlib.sha256(PREPARE.json_bytes(list(cases))).hexdigest():
        raise ValueError("held-out case bytes differ from manifest")


def length_summary(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        str(bucket): {
            "count": len(rows := [case for case in cases if case["bucket"] == bucket]),
            "target_prefix_tokens_min": min(case["target_prefix_tokens"] for case in rows),
            "target_prefix_tokens_max": max(case["target_prefix_tokens"] for case in rows),
            "target_suffix_tokens_min": min(case["target_suffix_tokens"] for case in rows),
            "target_suffix_tokens_max": max(case["target_suffix_tokens"] for case in rows),
            "target_empty_tokens_min": min(case["target_empty_tokens"] for case in rows),
            "target_empty_tokens_max": max(case["target_empty_tokens"] for case in rows),
            "source_prefix_tokens_min": min(case["source_prefix_tokens"] for case in rows),
            "source_prefix_tokens_max": max(case["source_prefix_tokens"] for case in rows),
        }
        for bucket in TARGET_LENGTHS
    }


def build_manifest(
    cases: list[dict[str, Any]], *, source_path: Path, target_path: Path,
    exclusion_inventory: list[dict[str, Any]], excluded: set[str],
    helper_path: Path, checkpoint: Path, selection: Path, dev_audit: Path,
) -> dict[str, Any]:
    metadata = {case["id"]: PREPARE.canonical_sha(case) for case in cases}
    return {
        "schema": "cross-family-long-context-heldout/v1",
        "quality_certified": False,
        "seed": SEED,
        "generator": _binding(Path(__file__)),
        "frozen_prepare": _binding(FROZEN_PREPARE),
        "frozen_length_helper": _binding(helper_path),
        "tokenizers": {
            "source": {"path": str(source_path.resolve()), "artifacts": PREPARE.tokenizer_artifacts(source_path)},
            "target": {"path": str(target_path.resolve()), "artifacts": PREPARE.tokenizer_artifacts(target_path)},
        },
        "selected_inputs": {
            "checkpoint": _binding(checkpoint, expected_sha256=SELECTED_CHECKPOINT_SHA256),
            "selection": _binding(selection, expected_sha256=SELECTION_SHA256),
            "development_completion_audit": _binding(dev_audit, expected_sha256=DEV_COMPLETION_AUDIT_SHA256),
        },
        "requested": {"independent_fact_sets": BASE_COUNT, "target_prefix_tokens": list(TARGET_LENGTHS)},
        "actual": {
            "independent_fact_sets": len({case["base_id"] for case in cases}),
            "cases": len(cases),
            "lengths": length_summary(cases),
        },
        "correlations_across_lengths": {
            "variants_per_base": 4,
            "same_facts": True,
            "same_query": True,
            "buckets": list(TARGET_LENGTHS),
        },
        "balance": {
            "query_answer_pairs_per_bucket": 3,
            "each_query_answer_pair_has_one_per_placement": True,
            "placements_per_bucket": {placement: 64 for placement in PLACEMENTS},
        },
        "exclusions": {
            "inputs": exclusion_inventory,
            "factual_identities": len(excluded),
            "sorted_factual_identities_sha256": PREPARE.canonical_sha(sorted(excluded)),
        },
        "all_metadata_hashes": {"cases": metadata, "aggregate": PREPARE.canonical_sha(metadata)},
        "factual_identities": factual_identity_summary(cases),
        "cases": {"heldout-cases.json": hashlib.sha256(PREPARE.json_bytes(cases)).hexdigest()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tokenizer", required=True, type=Path)
    parser.add_argument("--target-tokenizer", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "data-v2")
    parser.add_argument("--helper", type=Path, default=PREPARE.DEFAULT_HELPER)
    parser.add_argument("--exclude-cases", action="append", default=[], type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--dev-completion-audit", type=Path, default=DEFAULT_DEV_AUDIT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    destinations = [args.output / "heldout-cases.json", args.output / "manifest.json"]
    if existing := [path for path in destinations if path.exists()]:
        raise FileExistsError(f"refusing to overwrite held-out artifacts: {', '.join(path.name for path in existing)}")
    from transformers import AutoTokenizer

    paths = exclusion_paths(args.exclude_cases)
    excluded, inventory = PREPARE.read_exclusion_inputs(paths)
    source = AutoTokenizer.from_pretrained(str(args.source_tokenizer), local_files_only=True, trust_remote_code=False)
    target = AutoTokenizer.from_pretrained(str(args.target_tokenizer), local_files_only=True, trust_remote_code=False)
    helper = PREPARE.load_frozen_helper(args.helper)
    cases = generate_cases(source, target, helper=helper, excluded=excluded)
    manifest = build_manifest(
        cases, source_path=args.source_tokenizer, target_path=args.target_tokenizer,
        exclusion_inventory=inventory, excluded=excluded, helper_path=args.helper,
        checkpoint=args.checkpoint, selection=args.selection, dev_audit=args.dev_completion_audit,
    )
    validate_data(cases, manifest, source_tokenizer=source, target_tokenizer=target)
    PREPARE.publish_json(destinations, [cases, manifest])
    print(json.dumps(manifest["actual"], sort_keys=True))


if __name__ == "__main__":
    main()
