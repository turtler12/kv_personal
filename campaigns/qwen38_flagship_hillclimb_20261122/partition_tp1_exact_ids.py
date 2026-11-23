#!/usr/bin/env python3
"""Partition singleton exact-ID plans at a proven token ceiling."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class PartitionError(ValueError):
    pass


def _load(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise PartitionError(f"{path}: expected object")
    return value


def _locked_orders(lock: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    if lock.get("schema_version") != 2 or lock.get("selection", {}).get("kind") != "pair_items_of":
        raise PartitionError("requires executable schema-v2 pair_items_of lock")
    return {
        str(eval_id): tuple(str(row["id"]) for row in entry["items"])
        for eval_id, entry in lock.get("evals", {}).items()
    }


def _plan_tokens(plan: Mapping[str, Any]) -> dict[str, int]:
    chunks = plan.get("chunks")
    if not isinstance(chunks, list):
        raise PartitionError("exact-ID plan lacks chunks")
    out: dict[str, int] = {}
    for chunk in chunks:
        ids = chunk.get("ids") if isinstance(chunk, Mapping) else None
        tokens = chunk.get("max_tokens") if isinstance(chunk, Mapping) else None
        if not isinstance(ids, list) or len(ids) != 1 or not isinstance(tokens, int):
            raise PartitionError("authoritative plans must use singleton chunks")
        item_id = str(ids[0])
        if item_id in out:
            raise PartitionError(f"exact-ID plan repeats {item_id}")
        out[item_id] = tokens
    return out


def partition(
    high: Mapping[str, Any], retry: Mapping[str, Any], lock: Mapping[str, Any],
    plans: Sequence[Mapping[str, Any]], ceiling: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    orders = _locked_orders(lock)
    indexed: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for plan in plans:
        indexed.setdefault((str(plan.get("eval_id")), str(plan.get("result_key"))), []).append(plan)
    sources: list[tuple[str, Mapping[str, Any], list[str]]] = []
    for cell in high.get("cells", []):
        sources.append(("missing", cell, list(cell["missing_ids"])))
    for cell in retry.get("cells", []):
        if cell.get("eval_id") == "parity_mrcr200@off" and str(cell.get("arm", "")).startswith("map:"):
            sources.append(("retry", cell, list(cell["retry_pending_ids"])))

    good_cells: list[dict[str, Any]] = []
    bad_cells: list[dict[str, Any]] = []
    for kind, cell, requested in sources:
        eval_id, arm = str(cell["eval_id"]), str(cell["arm"])
        candidates = indexed.get((eval_id, str(cell["result_key"])), [])
        if kind == "missing":
            matches = [plan for plan in candidates if set(_plan_tokens(plan)) == set(requested)]
        else:
            matches = [plan for plan in candidates if set(plan.get("retry_ids", [])) == set(requested)]
        if len(matches) != 1:
            raise PartitionError(f"expected one exact-ID plan for {eval_id} {arm}, found {len(matches)}")
        plan = matches[0]
        expected_key = str(cell["result_key"])
        if plan.get("result_key") != expected_key:
            raise PartitionError(f"{eval_id} {arm}: result key changed")
        if kind == "retry" and plan.get("step") != cell.get("step_key"):
            raise PartitionError(f"{eval_id} {arm}: step identity changed")
        tokens = _plan_tokens(plan)
        if not set(requested).issubset(tokens):
            raise PartitionError(f"{eval_id} {arm}: plan lacks manifest IDs")
        tokens = {item_id: tokens[item_id] for item_id in requested}
        wanted = set(requested)
        ordered = [item_id for item_id in orders[eval_id] if item_id in wanted]
        if len(ordered) != len(wanted):
            raise PartitionError(f"{eval_id} {arm}: IDs are not all canonical")
        feasible = [item_id for item_id in ordered if tokens[item_id] <= ceiling]
        blocked = [item_id for item_id in ordered if tokens[item_id] > ceiling]
        common = {
            "source_kind": kind,
            "eval_id": eval_id,
            "arm": arm,
            "provider": cell.get("provider"),
            "result": cell.get("result", cell.get("base")),
            "result_key": expected_key,
            "pipeline": cell.get("pipeline", plan.get("pipeline")),
            "step_key": cell.get("step_key", plan.get("step")),
            "token_ceiling": ceiling,
        }
        for target, ids, fits in ((good_cells, feasible, True), (bad_cells, blocked, False)):
            target.append({
                **common,
                "fits_proven_1x80_ceiling": fits,
                "id_count": len(ids),
                "max_tokens": max((tokens[item_id] for item_id in ids), default=None),
                "items": [{"id": item_id, "tokens": tokens[item_id]} for item_id in ids],
            })

    def payload(kind: str, cells: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "format": "qwen38-exact-id-tp1-partition-v1",
            "schema_version": 1,
            "partition": kind,
            "placement": {"gpus": 1, "gpu_memory_gib": 80, "tensor_parallel": 1,
                          "mapped_source_devices": ["cpu"], "mapped_receiver_devices": ["cuda:0"]},
            "proven_token_ceiling": ceiling,
            "token_basis": "singleton exact_id_recovery EvalBody.needs, including retry budget adjustment",
            "cell_count": len(cells),
            "id_count": sum(cell["id_count"] for cell in cells),
            "cells": cells,
        }
    return payload("feasible", good_cells), payload("blocked", bad_cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--high-context", type=Path, required=True)
    ap.add_argument("--retry", type=Path, required=True)
    ap.add_argument("--item-lock", type=Path, required=True)
    ap.add_argument("--plan", type=Path, action="append", required=True)
    ap.add_argument("--ceiling", type=int, required=True)
    ap.add_argument("--feasible-output", type=Path, required=True)
    ap.add_argument("--blocked-output", type=Path, required=True)
    args = ap.parse_args()
    feasible, blocked = partition(_load(args.high_context), _load(args.retry), _load(args.item_lock),
                                  [_load(path) for path in args.plan], args.ceiling)
    for output, payload in ((args.feasible_output, feasible), (args.blocked_output, blocked)):
        payload["item_lock"] = str(args.item_lock)
        payload["item_lock_sha256"] = hashlib.sha256(args.item_lock.read_bytes()).hexdigest()
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
