#!/usr/bin/env python3
"""Build the fixed four-cell high-context recovery manifest.

This command is planning-only. Canonical result identities and per-item token needs
come from campaign pipeline DAG ``EvalBody`` objects. It never opens a model or
executes pipeline work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT = "qwen38-high-context-missing-recovery-v1"
TARGETS = (
    ("parity_mrcr200@off", "map:task_deveval_qwen38_frozen", 32),
    ("parity_longbench2_200@off", "map:sup1k_s2_tok", 96),
    ("parity_longbench2_200@off", "map:task_deveval_qwen38_frozen", 200),
    ("parity_mrcr200@off", "native:receiver", 103),
)


class ManifestError(ValueError):
    """The recovery inputs cannot produce a safe, authoritative manifest."""


@dataclass(frozen=True)
class PipelineSource:
    pipeline: Path
    plan: Path
    hot: Path
    durable: Path


@dataclass(frozen=True)
class PipelineCell:
    root: str
    base: str
    result_key: str
    planned_tokens: int
    item_tokens: Mapping[str, int]
    placement: Mapping[str, Any]


def load(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise ManifestError(f"{path}: expected object")
    return value


def locked(lock: Mapping[str, Any], eval_id: str) -> list[str]:
    if lock.get("schema_version") != 2 or lock.get("selection", {}).get("kind") != "pair_items_of":
        raise ManifestError("requires executable schema-v2 pair_items_of lock")
    rows = lock.get("evals", {}).get(eval_id, {}).get("items")
    if not isinstance(rows, list):
        raise ManifestError(f"lock lacks {eval_id}")
    return [str(row["id"]) for row in rows]


@contextmanager
def _pipeline_roots(source: PipelineSource):
    old = {name: os.environ.get(name) for name in ("KVT_HOT", "KVT_DURABLE")}
    os.environ["KVT_HOT"] = str(source.hot.resolve())
    os.environ["KVT_DURABLE"] = str(source.durable.resolve())
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _target_arm(node: Any) -> str | None:
    args = node.spec.args
    if node.key.kind == "native":
        pair = node.ctx.pairs[str(args["pair"])]
        if str(args.get("model")) == pair.receiver:
            return "native:receiver"
        if str(args.get("model")) == pair.source:
            return "native:source"
        return None
    arm = args.get("arm")
    return str(arm) if arm is not None else None


def pipeline_cells(sources: Sequence[PipelineSource]) -> dict[tuple[str, str], PipelineCell]:
    """Resolve target cells from frozen campaign plans and their live DAG bodies."""
    from kvt.pipeline.dag import load_context, nodes

    out: dict[tuple[str, str], PipelineCell] = {}
    wanted_targets = {(eval_id, arm) for eval_id, arm, _ in TARGETS}
    for source in sources:
        frozen = load(source.plan)
        with _pipeline_roots(source):
            dag = nodes(load_context(source.pipeline), frozen)
            for node in dag.steps.values():
                args = node.spec.args
                key = (str(args.get("eval")), _target_arm(node))
                if node.phase != "full" or key not in wanted_targets:
                    continue
                body = node.body()
                base = body.base()
                result_key = body.result_key()
                planned_tokens = body.tokens
                if base is None or result_key is None:
                    raise ManifestError(f"{key[0]} {key[1]}: pipeline body has no canonical result base")
                if not isinstance(planned_tokens, int) or planned_tokens < 1:
                    raise ManifestError(f"{key[0]} {key[1]}: pipeline body has no real token ceiling")
                items = body.wanted()
                needs = body.needs(items)
                placement = {
                    "gpus": node.res.gpus,
                    "tensor_parallel": node.res.tp,
                    "source_tensor_parallel": node.res.source_tp,
                }
                cell = PipelineCell(
                    root=str(source.hot.resolve()),
                    base=str(base),
                    result_key=str(result_key),
                    planned_tokens=planned_tokens,
                    item_tokens=needs,
                    placement=placement,
                )
                previous = out.get(key)
                if previous is not None and previous != cell:
                    raise ManifestError(f"{key[0]} {key[1]}: conflicting pipeline identities")
                out[key] = cell
    return out


def _identity(
    cell: Mapping[str, Any],
    pipeline: PipelineCell | None,
    eval_id: str,
    arm: str,
) -> tuple[str, str, str]:
    base = cell.get("base")
    root = cell.get("root")
    result_key = cell.get("result_key")
    if isinstance(base, str) and base and not result_key:
        result_key = Path(base).stem
    if not all(isinstance(value, str) and value for value in (root, base, result_key)):
        if pipeline is None:
            raise ManifestError(
                f"{eval_id} {arm}: absent cell requires pipeline-derived root/base/result_key"
            )
        root, base, result_key = pipeline.root, pipeline.base, pipeline.result_key
    if pipeline is not None and (base != pipeline.base or result_key != pipeline.result_key):
        raise ManifestError(f"{eval_id} {arm}: audited identity disagrees with pipeline body.base")
    return str(root), str(base), str(result_key)


def build(
    gaps_path: Path,
    lock_path: Path,
    pipeline: Mapping[tuple[str, str], PipelineCell],
) -> Mapping[str, Any]:
    gaps, lock = load(gaps_path), load(lock_path)
    indexed = {
        (cell.get("eval_id"), cell.get("arm")): cell
        for cell in gaps.get("cells", [])
        if isinstance(cell, Mapping)
    }
    cells = []
    for eval_id, arm, count in TARGETS:
        cell = indexed.get((eval_id, arm))
        if cell is None:
            raise ManifestError(f"missing audited cell {eval_id} {arm}")
        wanted = set(cell.get("missing_ids", []))
        ids = [item_id for item_id in locked(lock, eval_id) if item_id in wanted]
        if len(ids) != count or len(wanted) != count:
            raise ManifestError(f"{eval_id} {arm}: expected {count} missing IDs")
        planned = pipeline.get((eval_id, arm))
        root, base, result_key = _identity(cell, planned, eval_id, arm)
        if planned is None:
            raise ManifestError(f"{eval_id} {arm}: pipeline-derived token needs are required")
        missing_needs = {item_id: planned.item_tokens.get(item_id) for item_id in ids}
        unknown = [item_id for item_id, tokens in missing_needs.items() if not isinstance(tokens, int)]
        if unknown:
            raise ManifestError(f"{eval_id} {arm}: pipeline lacks token needs for {len(unknown)} missing IDs")
        max_tokens = max(int(tokens) for tokens in missing_needs.values())
        fits = max_tokens <= planned.planned_tokens and int(planned.placement.get("gpus", 0)) > 0
        cells.append(
            {
                "eval_id": eval_id,
                "arm": arm,
                "provider": cell.get("provider"),
                "root": root,
                "result": base,
                "result_key": result_key,
                "missing_count": count,
                "missing_ids": ids,
                "chunks": [{"index": 0, "count": count, "max_tokens": max_tokens, "ids": ids}],
                "token_basis": "maximum pipeline EvalBody.needs value over missing IDs",
                "planned_token_ceiling": planned.planned_tokens,
                "split_placement": dict(planned.placement),
                "split_placement_feasible": fits,
            }
        )
    return {
        "format": FORMAT,
        "schema_version": 1,
        "gap_report": str(gaps_path.resolve()),
        "gap_report_sha256": hashlib.sha256(gaps_path.read_bytes()).hexdigest(),
        "item_lock": str(lock_path.resolve()),
        "item_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "cell_count": 4,
        "missing_id_count": sum(target[2] for target in TARGETS),
        "cells": cells,
    }


def _source(value: str) -> PipelineSource:
    parts = value.split("::")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected PIPELINE::PLAN::HOT::DURABLE")
    return PipelineSource(*(Path(part) for part in parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--pipeline-source", type=_source, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = build(args.gaps, args.item_lock, pipeline_cells(args.pipeline_source))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
