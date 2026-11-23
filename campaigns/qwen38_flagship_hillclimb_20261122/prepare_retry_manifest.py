#!/usr/bin/env python3
"""Build the exact provider-owned retry manifest from a score-aware gap audit.

The gap audit selects the authoritative provider result for every campaign cell.
This tool never rediscovers results from overlapping provider caches. The schema-v2
item lock defines evaluation and retry-ID order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from campaigns.frozen_scoring_parity_20261122.extract_evidence import canonical_arm
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import requested_cells
from kvt.store.rowlog import read_rowlog

FORMAT = "qwen38-exact-retry-manifest-v1"
GAP_FORMAT = "qwen38-score-aware-gap-audit-v1"
EXPECTED_CELLS = 12
EXPECTED_RETRY_IDS = 224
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


def _step_key(eval_id: str, arm: str) -> str:
    if arm.startswith("map:"):
        return f"eval-{PAIR}/{arm}/{eval_id}/full"
    if arm == "native:receiver":
        return f"native-qwen3.8-27b/hf/native/{eval_id}/eval/full"
    raise ManifestError(f"unsupported retry arm {arm!r} for {eval_id}")


def _source_cells(gaps: Mapping[str, object]) -> list[Mapping[str, object]]:
    cells = gaps.get("cells")
    if not isinstance(cells, list) or any(not isinstance(cell, Mapping) for cell in cells):
        raise ManifestError("gap audit has malformed cells")
    return [cell for cell in cells if isinstance(cell, Mapping)]


def build_manifest(gaps_path: Path, lock_path: Path) -> dict[str, object]:
    gaps = _load_json(gaps_path)
    lock, ordered_ids = load_lock(lock_path)
    if gaps.get("format") != GAP_FORMAT:
        raise ManifestError("wrong score-aware gap audit format")
    if Path(str(gaps.get("lock"))).resolve() != lock_path.resolve():
        raise ManifestError("gap audit does not reference the requested schema-v2 lock")

    ownership = {(cell.eval_id, cell.arm): cell.provider for cell in requested_cells()}
    eval_rank = {eval_id: index for index, eval_id in enumerate(ordered_ids)}
    selected: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for source in _source_cells(gaps):
        retry_pending = source.get("retry_pending")
        if not isinstance(retry_pending, int) or isinstance(retry_pending, bool) or retry_pending < 0:
            raise ManifestError("gap audit has invalid retry_pending count")
        if retry_pending == 0:
            continue
        provider, eval_id, arm = source.get("provider"), source.get("eval_id"), source.get("arm")
        if not all(isinstance(value, str) for value in (provider, eval_id, arm)):
            raise ManifestError("retry-pending cell has invalid identity")
        identity = (eval_id, arm)
        expected_provider = ownership.get(identity)
        if expected_provider != provider:
            raise ManifestError(
                f"retry candidate is not provider-owned: {provider}:{eval_id} {arm}; expected {expected_provider}"
            )
        if identity in seen:
            raise ManifestError(f"overlapping retry candidates for {eval_id} {arm}")
        seen.add(identity)

        root = Path(str(source.get("root"))).resolve()
        base = Path(str(source.get("base"))).resolve()
        try:
            base.relative_to(root)
        except ValueError as exc:
            raise ManifestError(f"result is outside authoritative root: {base}") from exc
        header, _ = read_rowlog(base)
        result_key = header.get("result_key")
        if (
            header.get("eval_id") != eval_id
            or canonical_arm(header) != arm
            or not isinstance(result_key, str)
            or result_key != base.stem
        ):
            raise ManifestError(f"authoritative result header mismatch: {base}")

        retry_ids = source.get("retry_pending_ids")
        if not isinstance(retry_ids, list) or any(not isinstance(item_id, str) for item_id in retry_ids):
            raise ManifestError(f"invalid retry IDs for {eval_id} {arm}")
        wanted = set(retry_ids)
        canonical = [item_id for item_id in ordered_ids.get(eval_id, ()) if item_id in wanted]
        if retry_ids != canonical or len(wanted) != len(retry_ids) or retry_pending != len(retry_ids):
            raise ManifestError(f"retry IDs are not unique schema-v2 lock order for {eval_id} {arm}")

        selected.append({
            "provider": provider,
            "eval_id": eval_id,
            "arm": arm,
            "pipeline": PIPELINE,
            "step_key": _step_key(eval_id, arm),
            "root": str(root),
            "base": str(base),
            "result_key": result_key,
            "retry_max_new": RETRY_MAX_NEW,
            "retry_pending_ids": retry_ids,
            "retry_count": len(retry_ids),
        })

    selected.sort(key=lambda cell: (eval_rank[str(cell["eval_id"])], str(cell["arm"]), str(cell["provider"])))
    payload: dict[str, object] = {
        "format": FORMAT,
        "schema_version": 1,
        "source_gap_audit": str(gaps_path.resolve()),
        "source_gap_audit_sha256": hashlib.sha256(gaps_path.read_bytes()).hexdigest(),
        "item_lock": str(lock_path.resolve()),
        "item_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "item_lock_manifest_sha256": lock.get("manifest_sha256"),
        "pipeline": PIPELINE,
        "retry_max_new": RETRY_MAX_NEW,
        "cell_count": len(selected),
        "retry_id_count": sum(int(cell["retry_count"]) for cell in selected),
        "cells": selected,
    }
    validate_manifest(payload, lock_path)
    return payload


def validate_manifest(manifest: Mapping[str, object], lock_path: Path) -> None:
    _, ordered_ids = load_lock(lock_path)
    if manifest.get("format") != FORMAT or manifest.get("retry_max_new") != RETRY_MAX_NEW:
        raise ManifestError("wrong manifest format or retry_max_new")
    if manifest.get("pipeline") != PIPELINE:
        raise ManifestError("wrong manifest pipeline")
    cells = manifest.get("cells")
    if not isinstance(cells, list) or len(cells) != EXPECTED_CELLS or manifest.get("cell_count") != EXPECTED_CELLS:
        raise ManifestError(f"expected exactly {EXPECTED_CELLS} retry cells")
    ownership = {(cell.eval_id, cell.arm): cell.provider for cell in requested_cells()}
    seen: set[tuple[str, str]] = set()
    total = 0
    for index, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            raise ManifestError(f"cell {index} is malformed")
        provider, eval_id, arm = cell.get("provider"), cell.get("eval_id"), cell.get("arm")
        if not all(isinstance(value, str) for value in (provider, eval_id, arm)):
            raise ManifestError(f"cell {index} has invalid identity")
        identity = (eval_id, arm)
        if ownership.get(identity) != provider:
            raise ManifestError(f"cell {index} is not provider-owned")
        if identity in seen:
            raise ManifestError(f"overlapping retry candidates for {eval_id} {arm}")
        seen.add(identity)
        retry_ids = cell.get("retry_pending_ids")
        if cell.get("retry_max_new") != RETRY_MAX_NEW or not isinstance(retry_ids, list) or not retry_ids:
            raise ManifestError(f"cell {index} has invalid retry settings")
        wanted = set(retry_ids)
        canonical = [item_id for item_id in ordered_ids.get(eval_id, ()) if item_id in wanted]
        if retry_ids != canonical or len(wanted) != len(retry_ids):
            raise ManifestError(f"cell {index} retry IDs are not unique schema-v2 lock order")
        if cell.get("retry_count") != len(retry_ids):
            raise ManifestError(f"cell {index} retry count mismatch")
        if cell.get("pipeline") != PIPELINE or cell.get("step_key") != _step_key(eval_id, arm):
            raise ManifestError(f"cell {index} has invalid pipeline or step key")
        root, base, result_key = cell.get("root"), cell.get("base"), cell.get("result_key")
        if not all(isinstance(value, str) and value for value in (root, base, result_key)):
            raise ManifestError(f"cell {index} lacks authoritative result metadata")
        total += len(retry_ids)
    if total != EXPECTED_RETRY_IDS or manifest.get("retry_id_count") != EXPECTED_RETRY_IDS:
        raise ManifestError(f"expected exactly {EXPECTED_RETRY_IDS} retry IDs, got {total}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.validate:
            validate_manifest(_load_json(args.validate), args.item_lock)
            print(f"validated {args.validate}: {EXPECTED_CELLS} cells, {EXPECTED_RETRY_IDS} retry IDs")
            return 0
        payload = build_manifest(args.gaps, args.item_lock)
        rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
    except (ManifestError, OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
