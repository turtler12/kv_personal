"""CPU-only verification for an already frozen natural-document bundle.

The verifier never loads model weights and never modifies the bundle.  It
replays the exact src-v004 chat framing with explicitly supplied tokenizer
snapshots, checks every deterministic wrong-source donor, and emits a separate
provenance receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback
from typing import Any, Mapping

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from chat_protocol import ChatProtocol
from natural_data import (
    UPSTREAM_DATASET,
    UPSTREAM_REVISION,
    select_natural_wrong_source_case,
)


SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_REVISION = "62fe147ff09274aafff903249ac86f3e6c827a85"
EXPECTED_COUNTS = {"train": 64, "dev": 24, "final": 64}
BUDGETS = (16_384, 32_768)
GENERATED_RESERVE = 64


class BundleVerificationError(ValueError):
    """A frozen input or tokenizer contract did not verify."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        values = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        values = tokenizer.encode(text)
    return [int(value) for value in values]


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _identity_files(snapshot: Path) -> dict[str, str]:
    """Hash tokenizer/config assets without reading model weight shards."""

    suffixes = {".json", ".model", ".tiktoken", ".jinja"}
    result: dict[str, str] = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            result[str(path.relative_to(snapshot))] = _sha256_file(path)
    if "config.json" not in result:
        raise BundleVerificationError(f"snapshot lacks config.json: {snapshot}")
    return result


def _revision_path(path: Path, expected: str, label: str) -> None:
    if path.name != expected:
        raise BundleVerificationError(
            f"{label} snapshot basename {path.name!r} does not match expected revision {expected}"
        )


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _distribution(values: list[int]) -> dict[str, int | float]:
    if not values:
        raise BundleVerificationError("cannot summarize an empty length set")
    return {
        "count": len(values),
        "min": min(values),
        "p25": _percentile(values, 0.25),
        "median": statistics.median(values),
        "p75": _percentile(values, 0.75),
        "max": max(values),
        "range": max(values) - min(values),
    }


def _config_dict(config: Any) -> Mapping[str, Any]:
    if hasattr(config, "to_dict"):
        value = config.to_dict()
        if isinstance(value, Mapping):
            return value
    if isinstance(config, Mapping):
        return config
    return vars(config)


def _validate_manifest_file(
    bundle: Path, manifest: Mapping[str, Any], split: str
) -> tuple[list[dict[str, Any]], bytes]:
    filename = f"{split}.json"
    entry = manifest.get("files", {}).get(filename)
    if not isinstance(entry, Mapping):
        raise BundleVerificationError(f"manifest lacks {filename}")
    raw = (bundle / filename).read_bytes()
    if _sha256_bytes(raw) != entry.get("sha256"):
        raise BundleVerificationError(f"frozen hash mismatch for {filename}")
    try:
        cases = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BundleVerificationError(f"invalid JSON in {filename}") from exc
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise BundleVerificationError(f"{filename} must contain a list of objects")
    if entry.get("cases") != len(cases):
        raise BundleVerificationError(f"manifest case count mismatch for {filename}")
    documents = {case.get("document_sha256") for case in cases}
    if None in documents or entry.get("distinct_documents") != len(documents):
        raise BundleVerificationError(f"manifest document count mismatch for {filename}")
    return cases, raw


def verify_bundle(
    *,
    bundle: Path,
    source_path: Path,
    target_path: Path,
    source_tokenizer: Any,
    target_tokenizer: Any,
    source_config: Any,
    target_config: Any,
    source_protocol: Any | None = None,
    target_protocol: Any | None = None,
    source_revision: str = SOURCE_REVISION,
    target_revision: str = TARGET_REVISION,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> dict[str, Any]:
    """Verify frozen bytes and replay every tokenizer-only serving contract."""

    bundle = bundle.resolve()
    source_path = source_path.resolve()
    target_path = target_path.resolve()
    _revision_path(source_path, source_revision, "source")
    _revision_path(target_path, target_revision, "target")
    manifest_path = bundle / "manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get("dataset") != UPSTREAM_DATASET or manifest.get("revision") != UPSTREAM_REVISION:
        raise BundleVerificationError("upstream dataset identity mismatch")
    if manifest.get("final_outcomes_seen") is not False:
        raise BundleVerificationError("bundle does not attest pre-outcome freezing")
    if manifest.get("document_splits_disjoint") is not True:
        raise BundleVerificationError("manifest does not attest document-disjoint splits")

    source_protocol = source_protocol or ChatProtocol.build(source_tokenizer)
    target_protocol = target_protocol or ChatProtocol.build(target_tokenizer)
    source_limit = int(_config_dict(source_config)["max_position_embeddings"])
    if manifest.get("source_position_limit") != source_limit:
        raise BundleVerificationError("source position limit differs from frozen manifest")

    split_cases: dict[str, list[dict[str, Any]]] = {}
    frozen_file_hashes = {"manifest.json": _sha256_bytes(manifest_raw)}
    document_sets: dict[str, set[str]] = {}
    all_ids: set[str] = set()
    for split in ("train", "dev", "final"):
        cases, raw = _validate_manifest_file(bundle, manifest, split)
        split_cases[split] = cases
        frozen_file_hashes[f"{split}.json"] = _sha256_bytes(raw)
        document_sets[split] = {str(case["document_sha256"]) for case in cases}
        expected_total = expected_counts[split] * len(BUDGETS)
        if len(cases) != expected_total:
            raise BundleVerificationError(
                f"{split} has {len(cases)} cases; expected {expected_total}"
            )
        for budget in BUDGETS:
            selected = [case for case in cases if case.get("budget") == budget]
            if len(selected) != expected_counts[split]:
                raise BundleVerificationError(
                    f"{split}/{budget} has {len(selected)} cases; expected {expected_counts[split]}"
                )
            documents = {case.get("document_sha256") for case in selected}
            if len(documents) != len(selected):
                raise BundleVerificationError(f"{split}/{budget} repeats a document")
        for case in cases:
            if case.get("split") != split or case.get("budget") not in BUDGETS:
                raise BundleVerificationError(f"case split/budget mismatch: {case.get('id')}")
            case_id = case.get("id")
            if not isinstance(case_id, str) or not case_id or case_id in all_ids:
                raise BundleVerificationError(f"missing or duplicate case id: {case_id}")
            all_ids.add(case_id)
    if (
        document_sets["train"] & document_sets["dev"]
        or document_sets["train"] & document_sets["final"]
        or document_sets["dev"] & document_sets["final"]
    ):
        raise BundleVerificationError("documents cross frozen train/dev/final splits")

    per_case: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for split, cases in split_cases.items():
        summaries[split] = {}
        for budget in BUDGETS:
            pool = [case for case in cases if case["budget"] == budget]
            rows: list[dict[str, Any]] = []
            for index, case in enumerate(pool):
                prefix = case.get("prefix")
                suffix_text = case.get("suffix")
                if not isinstance(prefix, str) or not prefix or not isinstance(suffix_text, str):
                    raise BundleVerificationError(f"invalid prefix/suffix for {case.get('id')}")
                question = "\n\n" + suffix_text
                target_plain = _encode(target_tokenizer, prefix)
                target_suffix = target_protocol.suffix(_encode(target_tokenizer, question))
                target_prefix = target_protocol.prefix(target_plain)
                target_total = len(target_prefix) + len(target_suffix) + GENERATED_RESERVE
                if target_total > budget:
                    raise BundleVerificationError(f"target budget exceeded for {case['id']}")
                if case.get("target_prefix_tokens") != len(target_plain):
                    raise BundleVerificationError(f"frozen target prefix count drift for {case['id']}")
                if case.get("target_suffix_tokens") != len(_encode(target_tokenizer, suffix_text)):
                    raise BundleVerificationError(f"frozen target suffix count drift for {case['id']}")

                source_plain = _encode(source_tokenizer, prefix)
                source_prefix = source_protocol.prefix(source_plain)
                source_suffix = source_protocol.suffix(_encode(source_tokenizer, question))
                source_prefill = len(source_prefix)
                source_total = source_prefill + len(source_suffix) + GENERATED_RESERVE
                if source_prefill > source_limit or source_total > source_limit:
                    raise BundleVerificationError(f"source position limit exceeded for {case['id']}")
                if case.get("source_plain_tokens") != len(source_plain):
                    raise BundleVerificationError(f"frozen source prefix count drift for {case['id']}")

                donor_limit = budget - len(target_protocol.front) - len(target_suffix) - GENERATED_RESERVE
                paired = select_natural_wrong_source_case(
                    case,
                    pool[index + 1 :] + pool[: index + 1],
                    max_target_prefix_tokens=donor_limit,
                )
                donor_prefix = paired["wrong_prefix"]
                donor_target_plain = _encode(target_tokenizer, donor_prefix)
                donor_target_total = (
                    len(target_protocol.prefix(donor_target_plain))
                    + len(target_suffix)
                    + GENERATED_RESERVE
                )
                if donor_target_total > budget:
                    raise BundleVerificationError(f"wrong-source target budget exceeded for {case['id']}")
                donor_source_plain = _encode(source_tokenizer, donor_prefix)
                donor_source_prefill = len(source_protocol.prefix(donor_source_plain))
                donor_source_total = donor_source_prefill + len(source_suffix) + GENERATED_RESERVE
                if donor_source_prefill > source_limit or donor_source_total > source_limit:
                    raise BundleVerificationError(f"wrong-source source limit exceeded for {case['id']}")

                metadata = case.get("metadata")
                support_risk = bool(
                    isinstance(metadata, Mapping) and metadata.get("support_risk")
                )
                row = {
                    "id": case["id"],
                    "split": split,
                    "budget": budget,
                    "document_sha256": case["document_sha256"],
                    "target_plain_prefix_tokens": len(target_plain),
                    "target_prefix_positions": len(target_prefix),
                    "target_suffix_positions": len(target_suffix),
                    "target_total_reserved_positions": target_total,
                    "source_plain_prefix_tokens": len(source_plain),
                    "source_prefix_positions": source_prefill,
                    "source_suffix_positions": len(source_suffix),
                    "source_total_reserved_positions": source_total,
                    "wrong_source_id": paired["wrong_source"]["id"],
                    "wrong_source_document_sha256": paired["wrong_source"]["document_sha256"],
                    "wrong_target_total_reserved_positions": donor_target_total,
                    "wrong_source_total_reserved_positions": donor_source_total,
                    "support_risk": support_risk,
                }
                rows.append(row)
                per_case.append(row)
            target_lengths = [row["target_prefix_positions"] for row in rows]
            source_lengths = [row["source_prefix_positions"] for row in rows]
            summaries[split][str(budget)] = {
                "target_prefix_positions": _distribution(target_lengths),
                "source_prefix_positions": _distribution(source_lengths),
                "source_prefix_cases_above_32768": sum(
                    length > 32_768 for length in source_lengths
                ),
                "source_total_cases_above_32768": sum(
                    row["source_total_reserved_positions"] > 32_768 for row in rows
                ),
                "support_risk_cases": sum(row["support_risk"] for row in rows),
                "contains_target_prefix_below_16k": (
                    any(length < 16_384 for length in target_lengths)
                    if budget == 32_768
                    else None
                ),
            }

    source_files = _identity_files(source_path)
    target_files = _identity_files(target_path)
    return {
        "passed": True,
        "verified_at": time.time(),
        "outcomes_loaded_or_seen": False,
        "bundle": str(bundle),
        "bundle_manifest_sha256": frozen_file_hashes["manifest.json"],
        "frozen_manifest": manifest,
        "frozen_file_sha256": frozen_file_hashes,
        "dataset": {"name": UPSTREAM_DATASET, "revision": UPSTREAM_REVISION},
        "source": {
            "path": str(source_path),
            "revision": source_revision,
            "position_limit": source_limit,
            "config": dict(_config_dict(source_config)),
            "identity_file_sha256": source_files,
            "tokenizer_class": type(source_tokenizer).__name__,
            "protocol_front": list(source_protocol.front),
            "protocol_back": list(source_protocol.back),
        },
        "target": {
            "path": str(target_path),
            "revision": target_revision,
            "config": dict(_config_dict(target_config)),
            "identity_file_sha256": target_files,
            "tokenizer_class": type(target_tokenizer).__name__,
            "protocol_front": list(target_protocol.front),
            "protocol_back": list(target_protocol.back),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "transformers": _package_version("transformers"),
            "mistral_common": _package_version("mistral-common"),
            "tokenizers": _package_version("tokenizers"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "expected_counts_per_budget": dict(expected_counts),
        "document_splits_disjoint": True,
        "summaries": summaries,
        "cases": per_case,
        "verifier_source_sha256": {
            name: _sha256_file(Path(__file__).with_name(name))
            for name in ("verify_natural_bundle.py", "chat_protocol.py", "natural_data.py")
        },
    }


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=TARGET_REVISION)
    args = parser.parse_args(argv)
    bundle = args.bundle.resolve()
    output = args.output.resolve()
    if bundle == output or bundle in output.parents:
        parser.error("--output must be outside the frozen bundle")
    try:
        from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend

        source_tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
        target_tokenizer = MistralCommonBackend.from_pretrained(args.target, local_files_only=True)
        receipt = verify_bundle(
            bundle=bundle,
            source_path=args.source,
            target_path=args.target,
            source_tokenizer=source_tokenizer,
            target_tokenizer=target_tokenizer,
            source_config=AutoConfig.from_pretrained(args.source, local_files_only=True),
            target_config=AutoConfig.from_pretrained(args.target, local_files_only=True),
            source_revision=args.source_revision,
            target_revision=args.target_revision,
        )
    except BaseException as exc:
        _atomic_json(
            output,
            {
                "passed": False,
                "verified_at": time.time(),
                "outcomes_loaded_or_seen": False,
                "bundle": str(bundle),
                "source": str(args.source.resolve()),
                "target": str(args.target.resolve()),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    _atomic_json(output, receipt)
    print(json.dumps({"passed": True, "cases": len(receipt["cases"]), "output": str(output)}))


if __name__ == "__main__":
    main()
