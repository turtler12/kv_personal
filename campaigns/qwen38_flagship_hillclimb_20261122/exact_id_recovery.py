#!/usr/bin/env python3
"""Plan, probe, or execute exact canonical EvalBody continuation shards.

The schema-v2 item lock is authoritative. By default this command is read-only and
prints a deterministic plan. ``--probe-load`` loads and immediately releases one
arm at the selected chunk's actual maximum token need. ``--execute`` is the only
mode that generates rows, and it requires an explicit chunk and shard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvt.evals.run import EvalWork, run_works
from kvt.models.placement import Gpus
from kvt.pipeline.base import StepKey
from kvt.pipeline.runner import node_speed, planned
from kvt.pipeline.steps import EvalBody, eval_items_of, release_arm
from kvt.store.rowlog import read_with_shards


class RecoveryError(ValueError):
    """A continuation input is unsafe, inconsistent, or ambiguous."""


@dataclass(frozen=True)
class Chunk:
    index: int
    ids: tuple[str, ...]
    max_tokens: int


def prompt_digest(item: Any) -> str:
    history = [{"role": message.role, "content": message.content} for message in item.history]
    value = {
        "context": item.context,
        "question": item.question,
        "options": list(item.options),
        "history": history,
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def load_locked_ids(path: Path, eval_id: str) -> tuple[tuple[str, ...], dict[str, str]]:
    try:
        lock = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RecoveryError(f"cannot read item lock {path}: {exc}") from exc
    if lock.get("schema_version") != 2:
        raise RecoveryError("continuation requires a canonical schema-v2 item lock")
    selection = lock.get("selection")
    if not isinstance(selection, Mapping) or selection.get("kind") != "pair_items_of":
        raise RecoveryError("schema-v2 lock lacks executable pair_items_of selection provenance")
    entry = lock.get("evals", {}).get(eval_id) if isinstance(lock.get("evals"), Mapping) else None
    rows = entry.get("items") if isinstance(entry, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise RecoveryError(f"item lock has no canonical rows for {eval_id}")
    ids: list[str] = []
    digests: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("id"), str) or not row["id"]:
            raise RecoveryError(f"item lock has a malformed row for {eval_id}")
        item_id = row["id"]
        digest = row.get("prompt_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RecoveryError(f"item lock has no prompt digest for {item_id}")
        if item_id in digests:
            raise RecoveryError(f"item lock repeats canonical ID {item_id}")
        ids.append(item_id)
        digests[item_id] = digest
    if entry.get("n") != len(ids):
        raise RecoveryError(f"item lock count mismatch for {eval_id}")
    return tuple(ids), digests


def partition_needs(ids: Sequence[str], needs: Mapping[str, int], max_items: int | None) -> tuple[Chunk, ...]:
    """Partition by increasing ``(need, canonical order)`` with actual maxima."""
    if max_items is not None and max_items < 1:
        raise RecoveryError("--chunk-max-items must be positive")
    order = {item_id: index for index, item_id in enumerate(ids)}
    ranked = sorted(ids, key=lambda item_id: (needs[item_id], order[item_id]))
    width = len(ranked) if max_items is None else max_items
    return tuple(
        Chunk(index // width, tuple(ranked[index:index + width]), max(needs[x] for x in ranked[index:index + width]))
        for index in range(0, len(ranked), width)
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--step-key", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="planner GPU shape, for example 1x80")
    parser.add_argument("--chunk-max-items", type=int)
    parser.add_argument("--max-tokens", type=int, help="hard per-item feasibility ceiling")
    parser.add_argument("--all-locked", action="store_true",
                        help="plan/probe every canonical ID, including completed IDs; forbidden with --execute")
    parser.add_argument("--plan-output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe-load", action="store_true", help="load then release, without opening a RowLog")
    mode.add_argument("--execute", action="store_true", help="generate exactly one selected chunk")
    parser.add_argument("--chunk", type=int, help="chunk index for --probe-load or --execute")
    parser.add_argument("--shard", type=int, help="RowLog shard index, required by --execute")
    parser.add_argument("--n-shards", type=int, help="RowLog shard count, required by --execute")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if (args.probe_load or args.execute) and args.chunk is None:
        raise RecoveryError("--probe-load and --execute require --chunk")
    if args.execute and (args.shard is None or args.n_shards is None):
        raise RecoveryError("--execute requires --shard and --n-shards")
    if not args.execute and (args.shard is not None or args.n_shards is not None):
        raise RecoveryError("shard arguments are accepted only with --execute")
    if args.execute and args.all_locked:
        raise RecoveryError("--all-locked is measurement-only and cannot be combined with --execute")
    if args.execute and not (0 <= args.shard < args.n_shards):
        raise RecoveryError("invalid shard index")

    planned_step = planned(args.pipeline, gpus=Gpus.parse(args.gpus))
    ctx, dag = planned_step.ctx, planned_step.dag
    key = StepKey.parse(args.step_key)
    node = dag.steps.get(key)
    if node is None:
        raise RecoveryError(f"step not found: {key}")
    body = node.body()
    if not isinstance(body, EvalBody):
        raise RecoveryError(f"step is not an EvalBody: {key}")
    arm = body.arm()
    if arm is None:
        raise RecoveryError(f"arm did not resolve: {key}")

    locked_ids, locked_digests = load_locked_ids(args.item_lock, body.spec.id)
    every = eval_items_of(body.ctx, body.spec, body.items)
    by_id = {item.id: item for item in every}
    missing_from_eval = [item_id for item_id in locked_ids if item_id not in by_id]
    if missing_from_eval:
        raise RecoveryError(f"canonical IDs absent from current eval: {missing_from_eval[:3]}")
    digest_mismatch = [item_id for item_id in locked_ids if prompt_digest(by_id[item_id]) != locked_digests[item_id]]
    if digest_mismatch:
        raise RecoveryError(f"canonical prompt digests changed: {digest_mismatch[:3]}")

    base = body.base()
    if base is None:
        raise RecoveryError(f"result base did not resolve: {key}")
    old_header, old_rows = read_with_shards(base)
    if old_header and old_header.get("result_key") != base.stem:
        raise RecoveryError(f"existing RowLog result_key does not match canonical base: {base}")
    present = {str(row.get("id")) for row in old_rows.values()}
    incomplete_ids = tuple(item_id for item_id in locked_ids if item_id not in present)
    pending_ids = locked_ids if args.all_locked else incomplete_ids
    needs = body.needs([by_id[item_id] for item_id in pending_ids]) if pending_ids else {}
    if args.max_tokens is not None:
        over = [(item_id, needs[item_id]) for item_id in pending_ids if needs[item_id] > args.max_tokens]
        if over:
            over.sort(key=lambda pair: (-pair[1], pair[0]))
            raise RecoveryError(f"{len(over)} canonical IDs exceed --max-tokens {args.max_tokens}: {over[:3]}")
    chunks = partition_needs(pending_ids, needs, args.chunk_max_items) if pending_ids else ()
    payload = {
        "format": "kvt-exact-id-continuation-plan-v1",
        "mode": "execute" if args.execute else "probe-load" if args.probe_load else "dry-run",
        "pipeline": str(args.pipeline),
        "step": str(key),
        "step_kind": node.key.kind,
        "eval_id": body.spec.id,
        "arm_label": arm.label,
        "arm_kind": arm.kind,
        "result": str(base),
        "result_key": base.stem,
        "lock": str(args.item_lock),
        "locked": len(locked_ids),
        "already_present": len(locked_ids) - len(incomplete_ids),
        "incomplete": len(incomplete_ids),
        "planned": len(pending_ids),
        "chunks": [{"index": c.index, "count": len(c.ids), "max_tokens": c.max_tokens, "ids": list(c.ids)} for c in chunks],
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.plan_output:
        if args.plan_output.exists() or args.plan_output.is_symlink():
            raise RecoveryError(f"refusing to replace plan output: {args.plan_output}")
        args.plan_output.parent.mkdir(parents=True, exist_ok=True)
        args.plan_output.write_text(rendered)
    print(rendered, end="", flush=True)
    if not (args.probe_load or args.execute):
        return 0
    if args.chunk < 0 or args.chunk >= len(chunks):
        raise RecoveryError(f"chunk index {args.chunk} is out of range 0..{len(chunks) - 1}")
    chunk = chunks[args.chunk]
    speed = node_speed(ctx, node, ctx.pipeline)
    loaded = body.loaded(arm, speed, chunk.max_tokens)
    if args.probe_load:
        release_arm()
        print(json.dumps({"loaded": True, "chunk": chunk.index, "max_tokens": chunk.max_tokens}, sort_keys=True))
        return 0
    try:
        run_works(
            [EvalWork(body.spec, body.items, body.n, shard=args.shard, n_shards=args.n_shards,
                      tokens=chunk.max_tokens, ids=chunk.ids)],
            arm,
            loaded,
            models=body.models(),
            speed=speed,
            rules=body.ctx.rules,
            code_commit=str(old_header.get("code_commit") or "exact-id-continuation"),
        )
    finally:
        release_arm()
    _, rows_after = read_with_shards(base)
    have_after = {str(row.get("id")) for row in rows_after.values()}
    missing_after = [item_id for item_id in chunk.ids if item_id not in have_after]
    print(json.dumps({"chunk": chunk.index, "completed": len(chunk.ids) - len(missing_after),
                      "missing": missing_after}, sort_keys=True))
    return 0 if not missing_after else 3


if __name__ == "__main__":
    raise SystemExit(main())
