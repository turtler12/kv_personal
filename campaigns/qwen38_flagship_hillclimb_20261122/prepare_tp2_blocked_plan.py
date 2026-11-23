#!/usr/bin/env python3
"""Build the deterministic TP2 continuation plan for the shipped TP1-blocked IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class Tp2PlanError(ValueError):
    pass


def _load(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise Tp2PlanError(f"{path}: expected a JSON object")
    return value


def _relative_result(value: str) -> str:
    marker = "/results/"
    if marker not in value or not value.endswith(".jsonl"):
        raise Tp2PlanError(f"not a canonical result path: {value}")
    return "results/" + value.split(marker, 1)[1]


def _retry_budgets(retry: Mapping[str, Any]) -> dict[tuple[str, str, str], int]:
    budgets: dict[tuple[str, str, str], int] = {}
    for cell in retry.get("cells", []):
        key = (str(cell["eval_id"]), str(cell["arm"]), str(cell["result_key"]))
        budget = cell.get("retry_max_new")
        if not isinstance(budget, int) or budget < 1:
            raise Tp2PlanError(f"invalid retry budget for {key}")
        budgets[key] = budget
    return budgets


def build_plan(blocked: Mapping[str, Any], retry: Mapping[str, Any], *, source_commit: str) -> dict[str, Any]:
    if blocked.get("format") != "qwen38-exact-id-tp1-partition-v1" or blocked.get("partition") != "blocked":
        raise Tp2PlanError("requires the shipped TP1 blocked manifest")
    if blocked.get("id_count") != 391:
        raise Tp2PlanError(f"expected 391 blocked IDs, got {blocked.get('id_count')}")
    budgets = _retry_budgets(retry)
    seen: set[tuple[str, str, str, str]] = set()
    cells: list[dict[str, Any]] = []
    total = 0
    for cell_index, cell in enumerate(blocked.get("cells", [])):
        items = cell.get("items")
        if not isinstance(items, list):
            raise Tp2PlanError(f"cell {cell_index}: items must be a list")
        if cell.get("id_count") != len(items):
            raise Tp2PlanError(f"cell {cell_index}: id_count mismatch")
        source_kind = str(cell["source_kind"])
        if source_kind not in {"missing", "retry"}:
            raise Tp2PlanError(f"cell {cell_index}: unsupported source_kind {source_kind}")
        result_key = str(cell["result_key"])
        result_relative = _relative_result(str(cell["result"]))
        if Path(result_relative).stem != result_key:
            raise Tp2PlanError(f"cell {cell_index}: canonical result key mismatch")
        arm = str(cell["arm"])
        mapped = arm.startswith("map:")
        placement = ({"source_devices": ["cpu"], "receiver_devices": ["cuda:0", "cuda:1"]}
                     if mapped else {"pipeline": "normal", "tensor_parallel": 2})
        retry_max_new = None
        if source_kind == "retry":
            key = (str(cell["eval_id"]), arm, result_key)
            retry_max_new = budgets.get(key)
            if retry_max_new is None:
                raise Tp2PlanError(f"cell {cell_index}: no retry budget for {key}")

        ordered = sorted(enumerate(items), key=lambda pair: (int(pair[1]["tokens"]), pair[0]))
        units = []
        selector_args: list[str] = []
        for chunk, (_, item) in enumerate(ordered):
            item_id, tokens = str(item["id"]), int(item["tokens"])
            identity = (source_kind, str(cell["eval_id"]), arm, item_id)
            if identity in seen:
                raise Tp2PlanError(f"duplicate blocked identity: {identity}")
            seen.add(identity)
            selector_args.extend(["--missing-id" if source_kind == "missing" else "--retry-id", item_id])
            units.append({"chunk": chunk, "id": item_id, "tokens": tokens, "shard": 0, "n_shards": 1})
        common_argv: list[str] | None = None
        execute_suffix: list[str] | None = None
        if items:
            common_argv = [
                "python", "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery",
                "--pipeline", str(cell["pipeline"]), "--step-key", str(cell["step_key"]),
                "--item-lock", "${ITEM_LOCK}", "--gpus", "2x80", "--chunk-max-items", "1",
                "--result", "${KVT_ROOT}/" + result_relative, "--explicit-missing-only",
            ]
            if mapped:
                common_argv.extend(["--receiver-devices", "cuda:0,cuda:1"])
            if retry_max_new is not None:
                common_argv.extend(["--retry-max-new", str(retry_max_new)])
            common_argv.extend(selector_args)
            execute_suffix = ["--execute", "--chunk", "${CHUNK}", "--shard", "0", "--n-shards", "1"]
        cells.append({
            "index": cell_index, "source_kind": source_kind, "eval_id": str(cell["eval_id"]),
            "arm": arm, "pipeline": str(cell["pipeline"]), "step_key": str(cell["step_key"]),
            "result_key": result_key, "canonical_result_relative": result_relative,
            "id_count": len(items), "max_tokens": cell.get("max_tokens"), "retry_max_new": retry_max_new,
            "placement": placement, "plan_argv": common_argv,
            "execute_suffix": execute_suffix, "status": "ready" if items else "no-op-empty-manifest-cell",
            "units": units,
        })
        total += len(items)
    if total != 391 or len(seen) != 391:
        raise Tp2PlanError(f"plan coverage mismatch: total={total}, unique={len(seen)}")
    return {
        "format": "qwen38-tp2-blocked-plan-v1", "schema_version": 1,
        "source_commit": source_commit, "blocked_manifest_sha256": hashlib.sha256(
            json.dumps(blocked, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "item_lock_sha256": blocked.get("item_lock_sha256"),
        "host": {"gpus": 2, "gpu_memory_gib_each": 80, "tensor_parallel": 2,
                 "concurrent_execution_units": 1},
        "sharding": {"rowlog_shard": 0, "rowlog_n_shards": 1,
                     "reason": "TP2 consumes both GPUs; execute singleton chunks serially into one canonical shard"},
        "cell_count": len(cells), "id_count": total, "cells": cells,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocked", type=Path, required=True)
    parser.add_argument("--retry-manifest", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = build_plan(_load(args.blocked), _load(args.retry_manifest), source_commit=args.source_commit)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text() != rendered:
        raise Tp2PlanError(f"refusing to replace differing plan: {args.output}")
    args.output.write_text(rendered)
    print(json.dumps({"cells": payload["cell_count"], "ids": payload["id_count"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
