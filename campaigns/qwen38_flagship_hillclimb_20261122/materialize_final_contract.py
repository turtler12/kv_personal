#!/usr/bin/env python3
"""Derive the exact 13-evaluation flagship contract from the original freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import ALL_EVALS

FORMAT = "qwen38-flagship-derived-contract-v1"
EXCLUDED_EVAL = "parity_math200@off"
SUPERSET_EVAL = "parity_math500@off"
EXPECTED_SOURCE_EVALS = (*ALL_EVALS[:4], EXCLUDED_EVAL, *ALL_EVALS[4:])


class ContractError(ValueError):
    """Raised when the original freeze cannot safely produce the final contract."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_regular_json(path: Path, *, kind: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise ContractError(f"{kind} must be a regular non-symlink file: {path}")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid {kind}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{kind} must be a JSON object: {path}")
    return value, raw


def _validate_items(eval_id: str, entry: Any, *, executable: bool) -> list[dict[str, Any]]:
    expected = {"items", "items_sha256", "n", "requested_n", "skipped"} if executable \
        else {"items", "items_sha256", "n"}
    if not isinstance(entry, Mapping) or set(entry) != expected:
        raise ContractError(f"{eval_id}: malformed item-lock entry")
    items = entry["items"]
    if not isinstance(items, list) or entry["n"] != len(items):
        raise ContractError(f"{eval_id}: item count mismatch")
    if executable and (not isinstance(entry["requested_n"], int) or not isinstance(entry["skipped"], int)
                       or entry["requested_n"] < entry["n"] or entry["skipped"] < 0
                       or isinstance(entry["requested_n"], bool) or isinstance(entry["skipped"], bool)):
        raise ContractError(f"{eval_id}: invalid executable selection counts")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"doc", "id", "prompt_sha256"}:
            raise ContractError(f"{eval_id}: malformed item {index}")
        if not all(isinstance(item[field], str) and item[field] for field in item):
            raise ContractError(f"{eval_id}: invalid item fields at index {index}")
        digest = item["prompt_sha256"]
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ContractError(f"{eval_id}: invalid prompt digest at index {index}")
    actual = _sha256_bytes(json.dumps(items, sort_keys=True, separators=(",", ":")).encode())
    if entry["items_sha256"] != actual:
        raise ContractError(f"{eval_id}: items_sha256 mismatch")
    return items


def _ordered_object(source: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: source[key] for key in keys}


def derive_contract(manifest_path: Path, item_lock_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the original freeze and return the canonical 13-eval contract."""
    manifest, manifest_raw = _load_regular_json(manifest_path, kind="manifest")
    item_lock, item_lock_raw = _load_regular_json(item_lock_path, kind="item lock")
    datasets = manifest.get("datasets")
    evals = item_lock.get("evals")
    if not isinstance(datasets, Mapping) or set(datasets) != {item.removesuffix("@off") for item in EXPECTED_SOURCE_EVALS}:
        raise ContractError("manifest datasets are not exactly the expected 14-eval original freeze")
    if not isinstance(evals, Mapping) or set(evals) != set(EXPECTED_SOURCE_EVALS):
        raise ContractError("item lock evals are not exactly the expected 14-eval original freeze")
    if item_lock.get("schema_version") != 2:
        raise ContractError("item lock schema_version must be 2 (executable lock)")
    selection = item_lock.get("selection")
    expected_selection = {"kind", "pipeline", "pair"}
    if not isinstance(selection, Mapping) or set(selection) != expected_selection \
            or selection.get("kind") != "pair_items_of" \
            or not isinstance(selection.get("pipeline"), str) or not selection["pipeline"] \
            or not isinstance(selection.get("pair"), str) or not selection["pair"]:
        raise ContractError("schema-v2 item lock lacks deterministic pair_items_of selection provenance")
    if item_lock.get("manifest_sha256") != _sha256_bytes(manifest_raw):
        raise ContractError("item lock does not bind the supplied original manifest")

    validated = {eval_id: _validate_items(eval_id, evals[eval_id], executable=True)
                 for eval_id in EXPECTED_SOURCE_EVALS}
    prefix = validated[EXCLUDED_EVAL]
    superset = validated[SUPERSET_EVAL]
    if len(prefix) >= len(superset):
        raise ContractError(f"{EXCLUDED_EVAL} must be a strict prefix of {SUPERSET_EVAL}")
    for index, (left, right) in enumerate(zip(prefix, superset, strict=False)):
        if (left["id"], left["prompt_sha256"]) != (right["id"], right["prompt_sha256"]):
            raise ContractError(
                f"{EXCLUDED_EVAL} is not an exact id/prompt-digest prefix of {SUPERSET_EVAL} at index {index}"
            )

    source = {
        "manifest_sha256": _sha256_bytes(manifest_raw),
        "item_lock_sha256": _sha256_bytes(item_lock_raw),
    }
    exclusion = {
        "eval_id": EXCLUDED_EVAL,
        "reason": "redundant exact prefix subset of retained parity_math500@off",
        "retained_eval_id": SUPERSET_EVAL,
        "verified_prefix_items": len(prefix),
        "comparison": "ordered item id and prompt_sha256",
    }
    derived_manifest = dict(manifest)
    derived_manifest["datasets"] = _ordered_object(datasets, [item.removesuffix("@off") for item in ALL_EVALS])
    derived_manifest["derivation"] = {
        "format": FORMAT,
        "source": source,
        "canonical_evals": list(ALL_EVALS),
        "exclusions": [exclusion],
    }
    manifest_bytes = (json.dumps(derived_manifest, indent=2, ensure_ascii=False) + "\n").encode()
    derived_lock = {
        "schema_version": 2,
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "evals": _ordered_object(evals, ALL_EVALS),
        "derivation": {
            "format": FORMAT,
            "source": source,
            "canonical_evals": list(ALL_EVALS),
            "exclusions": [exclusion],
        },
    }
    derived_lock["selection"] = item_lock["selection"]
    return derived_manifest, derived_lock


def _write_new(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise ContractError(f"refusing to replace output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def materialize(manifest_path: Path, item_lock_path: Path, output_manifest: Path, output_item_lock: Path) -> None:
    if output_manifest == output_item_lock:
        raise ContractError("manifest and item-lock outputs must differ")
    manifest, item_lock = derive_contract(manifest_path, item_lock_path)
    if output_manifest.exists() or output_manifest.is_symlink() or output_item_lock.exists() or output_item_lock.is_symlink():
        raise ContractError("both output paths must be new")
    _write_new(output_manifest, manifest)
    try:
        _write_new(output_item_lock, item_lock)
    except BaseException:
        output_manifest.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-item-lock", type=Path, required=True)
    args = parser.parse_args()
    try:
        materialize(args.manifest, args.item_lock, args.output_manifest, args.output_item_lock)
    except ContractError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
