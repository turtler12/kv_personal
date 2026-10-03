#!/usr/bin/env python3
"""Prepare a deterministic, CPU-only long-context curriculum."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence


HERE = Path(__file__).resolve().parent
CROSS_FAMILY = HERE.parent
DEFAULT_HELPER = CROSS_FAMILY / "length-sweep-v1" / "run.py"
FROZEN_HELPER_SHA256 = "21bc76dd7299fb21d759c3f902c0adeb9459ff192bc971adf5b1b261d7c5a89b"
TARGET_LENGTHS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
NAMES = (
    "cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow",
    "rose", "lily", "daisy", "iris", "tulip", "poppy", "violet", "fern",
    "eagle", "robin", "swan", "raven", "hawk", "dove", "owl", "finch",
)
TOKENIZER_ARTIFACT_NAMES = {
    "added_tokens.json", "chat_template.jinja", "merges.txt", "sentencepiece.bpe.model",
    "special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "vocab.json", "vocab.txt",
}
FACT_RE = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION_RE = re.compile(r"What color is the (\w+) box\?")


def canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_helper(path: Path = DEFAULT_HELPER) -> ModuleType:
    actual = file_sha(path)
    if actual != FROZEN_HELPER_SHA256:
        raise ValueError(f"frozen helper SHA mismatch: {actual}")
    spec = importlib.util.spec_from_file_location("frozen_length_sweep_helper", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import frozen helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("chat_parts", "document_with_filler", "calibrated_filler_count"):
        if not callable(getattr(module, name, None)):
            raise ValueError(f"frozen helper lacks {name}")
    return module


def facts_from_case(case: dict[str, Any], field: str = "prefix") -> list[tuple[str, str]]:
    raw = case.get("facts")
    if field == "prefix" and isinstance(raw, list) and raw and all(isinstance(item, dict) for item in raw):
        facts = [(item.get("name"), item.get("color")) for item in raw]
        if all(isinstance(name, str) and isinstance(color, str) for name, color in facts):
            return facts  # type: ignore[return-value]
    prefix = case.get(field)
    return FACT_RE.findall(prefix) if isinstance(prefix, str) else []


def factual_identity(facts: Sequence[tuple[str, str]]) -> str:
    """Identify the underlying assignments independently of padding and record order."""
    return canonical_sha(sorted(facts))


def _case_dicts(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        if any(isinstance(value.get(field), str) for field in ("prefix", "wrong_prefix", "target_prefix")):
            yield value
        for nested in value.values():
            yield from _case_dicts(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _case_dicts(nested)


def read_exclusion_inputs(paths: Iterable[Path]) -> tuple[set[str], list[dict[str, Any]]]:
    identities: set[str] = set()
    inventory: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        payload = path.read_bytes()
        value = json.loads(payload)
        inventory.append({
            "path": str(path),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        })
        for case in _case_dicts(value):
            for field in ("prefix", "wrong_prefix", "target_prefix"):
                facts = facts_from_case(case, field)
                if facts:
                    identities.add(factual_identity(facts))
    return identities, inventory


def exclusion_identities(paths: Iterable[Path]) -> set[str]:
    return read_exclusion_inputs(paths)[0]


def discover_case_artifacts(root: Path = CROSS_FAMILY, *, omit: Path = HERE) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*.json"):
        if omit in path.parents:
            continue
        lowered = path.name.lower()
        if any(word in lowered for word in ("case", "heldout", "protocol", "token-audit")):
            paths.append(path)
    return sorted(paths)


def make_base(rng: random.Random, index: int, split: str, seed: int) -> dict[str, Any]:
    query_index = index % 8
    names = rng.sample(NAMES, 8)
    colors = [rng.choice(COLORS) for _ in names]
    colors[query_index] = COLORS[index % len(COLORS)]
    if all(color == colors[query_index] for color in colors):
        colors[(query_index + 1) % 8] = COLORS[(index + 1) % len(COLORS)]
    facts = list(zip(names, colors, strict=True))
    base_id = f"{split}-{seed}-{index:03d}"
    return {
        "base_id": base_id,
        "query_index": query_index,
        "facts": facts,
        "facts_sha256": factual_identity(facts),
    }


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _counterfactual(
    facts: list[tuple[str, str]], query_index: int, filler_count: int, placement: str,
    question: str, prefix: str, helper: ModuleType, source_tokenizer: Any,
    target_tokenizer: Any,
) -> tuple[list[tuple[str, str]], str, str]:
    for other in range(len(facts)):
        if other == query_index or facts[other][1] == facts[query_index][1]:
            continue
        wrong = facts.copy()
        wrong[query_index], wrong[other] = (
            (wrong[query_index][0], wrong[other][1]),
            (wrong[other][0], wrong[query_index][1]),
        )
        document = helper.document_with_filler(wrong, filler_count, placement)
        wrong_prefix, wrong_suffix, _ = helper.chat_parts(target_tokenizer, document, question)
        if wrong_suffix != helper.chat_parts(
            target_tokenizer,
            helper.document_with_filler(facts, filler_count, placement),
            question,
        )[1]:
            continue
        if all(
            len(_encode(tokenizer, wrong_prefix)) == len(_encode(tokenizer, prefix))
            for tokenizer in (source_tokenizer, target_tokenizer)
        ):
            return wrong, wrong_prefix, wrong[query_index][1]
    raise ValueError("no length-preserving counterfactual swap")


def render_base(
    base: dict[str, Any], split: str, helper: ModuleType, source_tokenizer: Any,
    target_tokenizer: Any,
) -> list[dict[str, Any]]:
    facts = list(base["facts"])
    query_index = int(base["query_index"])
    question = f"What color is the {facts[query_index][0]} box?"
    base_document = helper.document_with_filler(facts, 0, "after")
    document_sha = hashlib.sha256(base_document.encode()).hexdigest()
    cases: list[dict[str, Any]] = []
    for bucket_index, target_length in enumerate(TARGET_LENGTHS):
        placement = PLACEMENTS[(int(base["base_id"].rsplit("-", 1)[1]) + bucket_index) % 3]
        filler_count = helper.calibrated_filler_count(
            target_tokenizer, facts, placement, question, target_length
        )
        document = helper.document_with_filler(facts, filler_count, placement)
        prefix, suffix, empty = helper.chat_parts(target_tokenizer, document, question)
        wrong_facts, wrong_prefix, wrong_answer = _counterfactual(
            facts, query_index, filler_count, placement, question, prefix, helper,
            source_tokenizer, target_tokenizer,
        )
        source_prefix = _encode(source_tokenizer, prefix)
        source_wrong = _encode(source_tokenizer, wrong_prefix)
        target_prefix = _encode(target_tokenizer, prefix)
        target_suffix = _encode(target_tokenizer, suffix)
        target_whole = _encode(target_tokenizer, prefix + suffix)
        target_wrong = _encode(target_tokenizer, wrong_prefix)
        if abs(len(target_prefix) - target_length) > 8:
            raise ValueError("calibrated target prefix is outside the nominal bucket tolerance")
        if target_prefix + target_suffix != target_whole:
            raise ValueError("target tokenization crosses prefix/suffix boundary")
        if len(source_prefix) != len(source_wrong) or len(target_prefix) != len(target_wrong):
            raise ValueError("counterfactual changes cache geometry")
        if len(source_prefix) > 2048:
            raise ValueError("source prefix exceeds TinyLlama context limit")
        case = {
            "id": f"{base['base_id']}-t{target_length:04d}",
            "base_id": base["base_id"],
            "base_facts_sha256": base["facts_sha256"],
            "base_document_sha256": document_sha,
            "prefix": prefix,
            "suffix": suffix,
            "empty": empty,
            "answer": facts[query_index][1],
            "records": 8,
            "wrong_prefix": wrong_prefix,
            "wrong_answer": wrong_answer,
            "target_prefix_tokens_requested": target_length,
            "target_prefix_tokens": len(target_prefix),
            "target_suffix_tokens": len(target_suffix),
            "source_prefix_tokens": len(source_prefix),
            "bucket": target_length,
            "placement": placement,
            "filler_count": filler_count,
            "query_record_index": query_index,
            "facts": [{"name": name, "color": color} for name, color in facts],
            "wrong_facts": [{"name": name, "color": color} for name, color in wrong_facts],
        }
        cases.append(case)
    return cases


def build_split(
    *, split: str, seed: int, base_count: int, excluded: set[str], helper: ModuleType,
    source_tokenizer: Any, target_tokenizer: Any,
) -> tuple[list[dict[str, Any]], set[str]]:
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    identities: set[str] = set()
    accepted = 0
    attempts = 0
    while accepted < base_count:
        attempts += 1
        if attempts > base_count * 1000:
            raise ValueError(f"could not generate {base_count} independent {split} bases")
        index = accepted
        base = make_base(rng, index, split, seed)
        identity = base["facts_sha256"]
        if identity in excluded or identity in identities:
            continue
        try:
            rendered = render_base(base, split, helper, source_tokenizer, target_tokenizer)
        except ValueError as error:
            if "counterfactual" in str(error):
                continue
            raise
        rendered_identities = {identity}
        rendered_identities.update(
            factual_identity([(item["name"], item["color"]) for item in case["wrong_facts"]])
            for case in rendered
        )
        if rendered_identities & (excluded | identities):
            continue
        identities.update(rendered_identities)
        cases.extend(rendered)
        accepted += 1
    render_hashes = [canonical_sha((case["prefix"], case["suffix"], case["answer"])) for case in cases]
    if len(render_hashes) != len(set(render_hashes)):
        raise ValueError(f"duplicate rendered {split} cases")
    return cases, identities


def prepare_cases(
    source_tokenizer: Any, target_tokenizer: Any, *, helper: ModuleType,
    excluded: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blocked = set(excluded or ())
    train, train_ids = build_split(
        split="train", seed=20261001, base_count=32, excluded=blocked, helper=helper,
        source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer,
    )
    dev, dev_ids = build_split(
        split="dev", seed=20261002, base_count=8, excluded=blocked | train_ids,
        helper=helper, source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer,
    )
    if train_ids & dev_ids:
        raise AssertionError("train/dev factual identities overlap")
    return train, dev


def tokenizer_artifacts(path: Path) -> dict[str, str]:
    if path.is_file():
        candidates = [path]
        root = path.parent
    else:
        root = path
        candidates = [item for item in path.rglob("*") if item.is_file() and item.name in TOKENIZER_ARTIFACT_NAMES]
    if not candidates:
        raise ValueError(f"no tokenizer artifacts found under {path}")
    return {str(item.relative_to(root)): file_sha(item) for item in sorted(candidates)}


def length_summary(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        str(target): {
            "count": len(bucket := [case for case in cases if case["bucket"] == target]),
            "target_prefix_tokens_min": min(case["target_prefix_tokens"] for case in bucket),
            "target_prefix_tokens_max": max(case["target_prefix_tokens"] for case in bucket),
            "source_prefix_tokens_min": min(case["source_prefix_tokens"] for case in bucket),
            "source_prefix_tokens_max": max(case["source_prefix_tokens"] for case in bucket),
        }
        for target in TARGET_LENGTHS
    }


def manifest(
    train: list[dict[str, Any]], dev: list[dict[str, Any]], *, helper_path: Path,
    source_path: Path, target_path: Path, exclusion_inventory: Sequence[dict[str, Any]],
    excluded: set[str],
) -> dict[str, Any]:
    return {
        "schema": "cross-family-long-context-curriculum/v1",
        "quality_certified": False,
        "generator": {"path": "prepare.py", "sha256": file_sha(Path(__file__))},
        "frozen_helper": {"path": str(helper_path), "sha256": file_sha(helper_path)},
        "tokenizers": {
            "source": {"path": str(source_path), "artifacts": tokenizer_artifacts(source_path)},
            "target": {"path": str(target_path), "artifacts": tokenizer_artifacts(target_path)},
        },
        "seeds": {"train": 20261001, "dev": 20261002},
        "requested": {"train_bases": 32, "dev_bases": 8, "target_prefix_tokens": list(TARGET_LENGTHS)},
        "actual": {
            "train_bases": len({case["base_id"] for case in train}),
            "dev_bases": len({case["base_id"] for case in dev}),
            "train_cases": len(train), "dev_cases": len(dev),
            "train_lengths": length_summary(train), "dev_lengths": length_summary(dev),
        },
        "exclusions": {
            "inputs": list(exclusion_inventory),
            "factual_identities": len(excluded),
            "sorted_factual_identities_sha256": canonical_sha(sorted(excluded)),
        },
        "cases": {
            "train-cases.json": hashlib.sha256(json_bytes(train)).hexdigest(),
            "dev-cases.json": hashlib.sha256(json_bytes(dev)).hexdigest(),
        },
        "balance": {
            "train_query_indices": dict(sorted(Counter(case["query_record_index"] for case in train if case["bucket"] == 90).items())),
            "dev_query_indices": dict(sorted(Counter(case["query_record_index"] for case in dev if case["bucket"] == 90).items())),
            "train_answers": dict(sorted(Counter(case["answer"] for case in train if case["bucket"] == 90).items())),
            "dev_answers": dict(sorted(Counter(case["answer"] for case in dev if case["bucket"] == 90).items())),
        },
    }


def write_json(path: Path, value: Any) -> None:
    write_bytes_exclusive(path, json_bytes(value))


def write_bytes_exclusive(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)


def publish_json(destinations: Sequence[Path], values: Sequence[Any]) -> None:
    """Serialize every artifact successfully before publishing the first one."""
    payloads = [json_bytes(value) for value in values]
    for destination, payload in zip(destinations, payloads, strict=True):
        write_bytes_exclusive(destination, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tokenizer", required=True, type=Path)
    parser.add_argument("--target-tokenizer", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--helper", type=Path, default=DEFAULT_HELPER)
    parser.add_argument("--exclude-cases", action="append", default=[], type=Path)
    parser.add_argument("--no-discover-exclusions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    destinations = [
        args.output / "train-cases.json",
        args.output / "dev-cases.json",
        args.output / "manifest.json",
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"refusing to overwrite existing curriculum artifacts: {names}")
    from transformers import AutoTokenizer

    helper = load_frozen_helper(args.helper)
    exclusion_paths = list(args.exclude_cases)
    if not args.no_discover_exclusions:
        exclusion_paths.extend(discover_case_artifacts())
    excluded, exclusion_inventory = read_exclusion_inputs(exclusion_paths)
    source = AutoTokenizer.from_pretrained(
        str(args.source_tokenizer), local_files_only=True, trust_remote_code=False
    )
    target = AutoTokenizer.from_pretrained(
        str(args.target_tokenizer), local_files_only=True, trust_remote_code=False
    )
    train, dev = prepare_cases(source, target, helper=helper, excluded=excluded)
    result = manifest(
        train, dev, helper_path=args.helper, source_path=args.source_tokenizer,
        target_path=args.target_tokenizer, exclusion_inventory=exclusion_inventory,
        excluded=excluded,
    )
    publish_json(destinations, [train, dev, result])
    print(json.dumps(result["actual"], sort_keys=True))


if __name__ == "__main__":
    main()
