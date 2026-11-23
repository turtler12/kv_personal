#!/usr/bin/env python3
"""Build the exact 12-cell retry manifest from a preserved KVT result root.

This tool is read-only except for its optional manifest output. It never plans or
executes pipeline work. The schema-v2 item lock defines both cell and retry-ID
ordering. A retry is eligible when the current canonical row is non-looped and
ended at the length budget, including a prior retry that also exhausted its budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

FORMAT = "qwen38-exact-retry-manifest-v1"
EXPECTED_CELLS = 12
RETRY_MAX_NEW = 8192
PAIR = "qwen3.5-4b__qwen3.8-27b"
PIPELINE = "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml"


class ManifestError(ValueError):
    pass


def _load_json(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ManifestError(f"{path}: expected a JSON object")
    return value


def load_lock(path: Path) -> tuple[Mapping[str, object], dict[str, tuple[str, ...]]]:
    lock = _load_json(path)
    if lock.get("schema_version") != 2:
        raise ManifestError("retry manifest requires a schema-v2 item lock")
    selection = lock.get("selection")
    if not isinstance(selection, Mapping) or selection.get("kind") != "pair_items_of":
        raise ManifestError("schema-v2 lock lacks pair_items_of provenance")
    evals = lock.get("evals")
    if not isinstance(evals, Mapping):
        raise ManifestError("schema-v2 lock has no evals")
    ordered: dict[str, tuple[str, ...]] = {}
    for eval_id, entry in evals.items():
        rows = entry.get("items") if isinstance(entry, Mapping) else None
        if not isinstance(eval_id, str) or not isinstance(rows, list) or not rows:
            raise ManifestError(f"malformed lock entry {eval_id!r}")
        ids = tuple(row.get("id") for row in rows if isinstance(row, Mapping))
        if len(ids) != len(rows) or any(not isinstance(item_id, str) or not item_id for item_id in ids):
            raise ManifestError(f"malformed item rows for {eval_id}")
        if len(set(ids)) != len(ids) or entry.get("n") != len(ids):
            raise ManifestError(f"invalid item count/order for {eval_id}")
        ordered[eval_id] = ids  # type: ignore[assignment]
    return lock, ordered


def _read_rowlog(path: Path) -> tuple[Mapping[str, object], dict[str, Mapping[str, object]]]:
    lines = path.read_text().splitlines()
    if not lines:
        raise ManifestError(f"empty RowLog: {path}")
    first = json.loads(lines[0])
    header = first.get("header") if isinstance(first, Mapping) else None
    if not isinstance(header, Mapping):
        raise ManifestError(f"missing RowLog header: {path}")
    rows: dict[str, Mapping[str, object]] = {}
    for line in lines[1:]:
        wrapped = json.loads(line)
        row = wrapped.get("row", wrapped) if isinstance(wrapped, Mapping) else None
        if not isinstance(row, Mapping):
            continue
        item_id = row.get("id")
        if isinstance(item_id, str):
            rows[item_id] = row
    return header, rows


def _step_key(eval_id: str, arm_label: str, arm: Mapping[str, object]) -> str:
    kind = arm.get("kind")
    if kind == "mapped":
        return f"eval-{PAIR}/{arm_label}/{eval_id}/full"
    if kind == "native":
        return f"native-qwen3.8-27b/hf/native/{eval_id}/eval/full"
    raise ManifestError(f"unsupported retry arm kind {kind!r} for {eval_id} {arm_label}")


def build_manifest(lock_path: Path, root: Path) -> dict[str, object]:
    lock, ordered_ids = load_lock(lock_path)
    eval_rank = {eval_id: i for i, eval_id in enumerate(ordered_ids)}
    cells: list[dict[str, object]] = []
    results = root / "results"
    if not results.is_dir():
        raise ManifestError(f"preserved root has no results directory: {root}")
    for path in sorted(results.rglob("*.jsonl")):
        if ".scores" in path.parts or ".shard" in path.name:
            continue
        header, rows = _read_rowlog(path)
        eval_id = header.get("eval_id")
        arm_label = header.get("arm_label")
        arm = header.get("arm")
        result_key = header.get("result_key")
        if eval_id not in ordered_ids or not isinstance(arm_label, str) or not isinstance(arm, Mapping):
            continue
        if not isinstance(result_key, str) or result_key != path.stem:
            raise ManifestError(f"result key/path mismatch: {path}")
        retry_ids = [
            item_id for item_id in ordered_ids[eval_id]
            if item_id in rows
            and rows[item_id].get("finish") == "length"
            and not bool(rows[item_id].get("looped"))
        ]
        if not retry_ids:
            continue
        cells.append({
            "eval_id": eval_id,
            "arm": arm_label,
            "step_key": _step_key(eval_id, arm_label, arm),
            "root": str(root.resolve()),
            "result": str(path.resolve()),
            "result_key": result_key,
            "retry_max_new": RETRY_MAX_NEW,
            "retry_ids": retry_ids,
            "retry_count": len(retry_ids),
        })
    cells.sort(key=lambda cell: (eval_rank[cell["eval_id"]], cell["arm"], cell["result_key"]))
    payload: dict[str, object] = {
        "format": FORMAT,
        "schema_version": 1,
        "item_lock": str(lock_path.resolve()),
        "item_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "item_lock_manifest_sha256": lock.get("manifest_sha256"),
        "source_root": str(root.resolve()),
        "pipeline": PIPELINE,
        "retry_max_new": RETRY_MAX_NEW,
        "cell_count": len(cells),
        "retry_id_count": sum(int(cell["retry_count"]) for cell in cells),
        "cells": cells,
    }
    validate_manifest(payload, lock_path)
    return payload


def validate_manifest(manifest: Mapping[str, object], lock_path: Path) -> None:
    _, ordered_ids = load_lock(lock_path)
    if manifest.get("format") != FORMAT or manifest.get("retry_max_new") != RETRY_MAX_NEW:
        raise ManifestError("wrong manifest format or retry_max_new")
    cells = manifest.get("cells")
    if not isinstance(cells, list) or len(cells) != EXPECTED_CELLS or manifest.get("cell_count") != EXPECTED_CELLS:
        raise ManifestError(f"expected exactly {EXPECTED_CELLS} retry cells, got {len(cells) if isinstance(cells, list) else 'invalid'}")
    seen: set[tuple[str, str]] = set()
    total = 0
    for index, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            raise ManifestError(f"cell {index} is malformed")
        eval_id, arm = cell.get("eval_id"), cell.get("arm")
        retry_ids = cell.get("retry_ids")
        if not isinstance(eval_id, str) or eval_id not in ordered_ids or not isinstance(arm, str):
            raise ManifestError(f"cell {index} has invalid identity")
        if (eval_id, arm) in seen:
            raise ManifestError(f"duplicate retry cell {eval_id} {arm}")
        seen.add((eval_id, arm))
        if cell.get("retry_max_new") != RETRY_MAX_NEW or not isinstance(retry_ids, list) or not retry_ids:
            raise ManifestError(f"cell {index} has invalid retry settings")
        wanted = set(retry_ids)
        canonical = [item_id for item_id in ordered_ids[eval_id] if item_id in wanted]
        if retry_ids != canonical or len(wanted) != len(retry_ids):
            raise ManifestError(f"cell {index} retry IDs are not unique schema-v2 lock order")
        if cell.get("retry_count") != len(retry_ids):
            raise ManifestError(f"cell {index} retry count mismatch")
        if not isinstance(cell.get("step_key"), str) or not str(cell["step_key"]).endswith(f"/{eval_id}/full") and f"/{eval_id}/eval/full" not in str(cell["step_key"]):
            raise ManifestError(f"cell {index} has invalid step key")
        total += len(retry_ids)
    if manifest.get("retry_id_count") != total:
        raise ManifestError("manifest retry ID count mismatch")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.validate:
            validate_manifest(_load_json(args.validate), args.item_lock)
            print(f"validated {args.validate}: {EXPECTED_CELLS} retry cells")
            return 0
        payload = build_manifest(args.item_lock, args.root)
        rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.output:
            if args.output.exists() or args.output.is_symlink():
                raise ManifestError(f"refusing to replace {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
    except (ManifestError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
