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
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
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


def select_pending_ids(
    locked_ids: Sequence[str],
    rows: Mapping[str, Mapping[str, object]],
    retry_ids: Sequence[str],
    *,
    budget_first: int,
    budget_retry: int | None,
    retry_max_new: int | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return ``(pending, missing_first, retry_pending)`` in canonical order.

    Retry continuation is deliberately opt-in. Every requested retry ID must be
    canonical and must already have exactly the state that ``run_works`` turns
    into a retry-only request: an out-of-budget first pass and no retry row.
    """
    locked = set(locked_ids)
    requested = set(retry_ids)
    if len(requested) != len(retry_ids):
        raise RecoveryError("--retry-id repeats an ID")
    unknown = sorted(requested - locked)
    if unknown:
        raise RecoveryError(f"retry IDs are not canonical: {unknown[:3]}")
    if retry_max_new is not None and not requested:
        raise RecoveryError("--retry-max-new requires at least one --retry-id")
    if retry_max_new is not None and retry_max_new < 1:
        raise RecoveryError("--retry-max-new must be positive")
    if retry_max_new is not None and retry_max_new < budget_first:
        raise RecoveryError("--retry-max-new must be at least the first-pass budget")
    if requested and budget_retry is None and retry_max_new is None:
        raise RecoveryError("--retry-max-new is required because the eval has no retry budget")

    invalid: list[str] = []
    for item_id in requested:
        first = rows.get(f"{item_id}|first")
        retry = rows.get(f"{item_id}|retry")
        if first is None or first.get("finish") != "length" or bool(first.get("looped")) or retry is not None:
            invalid.append(item_id)
    if invalid:
        invalid.sort()
        raise RecoveryError(f"retry IDs are not out-of-budget first-pass rows awaiting retry: {invalid[:3]}")

    missing_first = tuple(item_id for item_id in locked_ids if f"{item_id}|first" not in rows)
    missing = set(missing_first)
    retry_pending = tuple(item_id for item_id in locked_ids if item_id in requested)
    pending = tuple(item_id for item_id in locked_ids if item_id in requested or item_id in missing)
    return pending, missing_first, retry_pending


def select_explicit_missing_ids(
    locked_ids: Sequence[str], rows: Mapping[str, Mapping[str, object]], requested_ids: Sequence[str],
    retry_pending_ids: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(pending, missing)`` in lock order for an explicit absent-first-pass subset."""
    requested = set(requested_ids)
    if len(requested) != len(requested_ids):
        raise RecoveryError("--missing-id repeats an ID")
    unknown = sorted(requested - set(locked_ids))
    if unknown:
        raise RecoveryError(f"missing IDs are not canonical: {unknown[:3]}")
    not_missing = sorted(item_id for item_id in requested if f"{item_id}|first" in rows)
    if not_missing:
        raise RecoveryError(f"requested missing IDs already have first-pass rows: {not_missing[:3]}")
    missing = tuple(item_id for item_id in locked_ids if item_id in requested)
    retry = set(retry_pending_ids)
    pending = tuple(item_id for item_id in locked_ids if item_id in requested or item_id in retry)
    return pending, missing


def _split_placement(
    arm_kind: str,
    gpus: Gpus,
    *,
    receiver_device_count: int | None = None,
    receiver_devices: str | None = None,
    receiver_cpu_offload: bool = False,
    mapped_source_device: str | None = None,
    native_cpu_offload: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Resolve opt-in exact-recovery placement without changing normal pipeline placement."""
    explicit = (
        receiver_device_count is not None
        or receiver_devices is not None
        or receiver_cpu_offload
        or mapped_source_device is not None
        or native_cpu_offload
    )
    selected = (
        sum(value is not None for value in (receiver_device_count, receiver_devices))
        + int(receiver_cpu_offload)
        + int(native_cpu_offload)
    )
    if selected > 1:
        raise RecoveryError(
            "choose only one receiver placement override or --native-cpu-offload"
        )
    if arm_kind != "mapped":
        if mapped_source_device is not None:
            raise RecoveryError("--mapped-source-device is supported only for mapped arms")
        if native_cpu_offload:
            if arm_kind != "native":
                raise RecoveryError("--native-cpu-offload is supported only for native arms")
            if gpus.count != 1:
                raise RecoveryError("--native-cpu-offload requires --gpus 1x<capacity>")
            return {"devices": ("cuda:0", "cpu")}
        if explicit:
            raise RecoveryError("receiver device overrides are supported only for mapped arms")
        return {}

    if mapped_source_device is not None and not receiver_cpu_offload:
        raise RecoveryError(
            "--mapped-source-device requires mapped --receiver-cpu-offload mode"
        )
    if mapped_source_device is not None and mapped_source_device != "cuda:0":
        raise RecoveryError("--mapped-source-device must be exactly cuda:0")

    if receiver_cpu_offload:
        devices = ("cuda:0", "cpu")
    elif receiver_device_count is not None:
        if receiver_device_count < 1:
            raise RecoveryError("--receiver-device-count must be positive")
        devices = tuple(f"cuda:{index}" for index in range(receiver_device_count))
    elif receiver_devices is not None:
        devices = tuple(device.strip() for device in receiver_devices.split(","))
        if not devices or any(not device for device in devices):
            raise RecoveryError("--receiver-devices must be a comma-separated CUDA device list")
    else:
        devices = ("cuda:0",)

    cuda_devices = tuple(device for device in devices if device != "cpu")
    if len(set(devices)) != len(devices):
        raise RecoveryError("receiver devices must be unique")
    invalid = [
        device for device in devices
        if device != "cpu" and re.fullmatch(r"cuda:(0|[1-9]\d*)", device) is None
    ]
    if invalid:
        raise RecoveryError(f"receiver devices must use cuda:<index>: {invalid}")
    if "cpu" in devices and not receiver_cpu_offload:
        raise RecoveryError("CPU placement requires the explicit --receiver-cpu-offload mode")
    outside = [device for device in cuda_devices if int(device.removeprefix("cuda:")) >= gpus.count]
    if outside:
        raise RecoveryError(f"receiver devices exceed --gpus count {gpus.count}: {outside}")
    source_devices = (mapped_source_device,) if mapped_source_device is not None else ("cpu",)
    return {"source_devices": source_devices, "receiver_devices": devices}


def _validate_execution_base(selected: Path, canonical: Path | None) -> None:
    """Fail before loading models if execution would write anywhere except the selected canonical RowLog."""
    if canonical is None:
        raise RecoveryError("execution result base did not resolve")
    if selected != canonical:
        raise RecoveryError(f"selected result path {selected} != execution result path {canonical}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--step-key", required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="planner GPU shape, for example 1x80")
    receiver = parser.add_mutually_exclusive_group()
    receiver.add_argument("--receiver-device-count", type=int,
                          help="mapped recovery receiver CUDA devices, starting at cuda:0")
    receiver.add_argument("--receiver-devices",
                          help="mapped recovery receiver CUDA devices, for example cuda:0,cuda:1")
    receiver.add_argument(
        "--receiver-cpu-offload", action="store_true",
        help="exact mapped recovery on cuda:0 with byte-balanced whole-layer CPU offload",
    )
    receiver.add_argument(
        "--native-cpu-offload", action="store_true",
        help="exact native recovery on cuda:0 with byte-balanced whole-layer CPU offload",
    )
    parser.add_argument(
        "--mapped-source-device",
        help="explicit mapped source device; only cuda:0 with --receiver-cpu-offload is supported",
    )
    parser.add_argument(
        "--cpu-offload-gpu-weight", type=float, default=1.0,
        help="opt-in relative cuda:0 layer-placement weight for CPU offload (default: 1, equal byte budgets)",
    )
    parser.add_argument("--chunk-max-items", type=int)
    parser.add_argument("--max-tokens", type=int, help="hard per-item feasibility ceiling")
    parser.add_argument("--tokenizer-cache", type=Path,
                        help="optional writable HF cache for planning-only tokenizer resolution")
    parser.add_argument("--result", type=Path,
                        help="canonical existing result path; permits dry-run token planning without local map artifacts")
    parser.add_argument("--all-locked", action="store_true",
                        help="plan/probe every canonical ID, including completed IDs; forbidden with --execute")
    parser.add_argument("--missing-id", action="append", default=[],
                        help="explicit canonical ID whose first-pass row is absent (repeatable)")
    parser.add_argument("--explicit-missing-only", action="store_true",
                        help="select no implicit missing rows; use only --missing-id values plus explicit retries")
    parser.add_argument("--retry-id", action="append", default=[],
                        help="canonical ID with an out-of-budget first pass to continue (repeatable)")
    parser.add_argument("--retry-max-new", type=int,
                        help="explicit retry max_new; required when the frozen eval has no retry budget")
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
    if args.explicit_missing_only and not (args.missing_id or args.retry_id):
        raise RecoveryError("--explicit-missing-only requires --missing-id or --retry-id")
    if args.execute and not (0 <= args.shard < args.n_shards):
        raise RecoveryError("invalid shard index")
    cpu_offload = args.receiver_cpu_offload or args.native_cpu_offload
    if args.cpu_offload_gpu_weight <= 0:
        raise RecoveryError("--cpu-offload-gpu-weight must be positive")
    if args.cpu_offload_gpu_weight != 1.0 and not cpu_offload:
        raise RecoveryError("--cpu-offload-gpu-weight requires a CPU-offload mode")

    gpus = Gpus.parse(args.gpus)
    planned_step = planned(args.pipeline, gpus=gpus)
    ctx, dag = planned_step.ctx, planned_step.dag
    if args.tokenizer_cache is not None:
        from kvt.maps.tokfeat import hidden_size
        from kvt.models.registry import cache_spec, hf_config, load_tokenizer
        for model_name, spec in ctx.models.items():
            try:
                ctx.memo[("tokenizer", model_name)] = load_tokenizer(spec, cache_dir=args.tokenizer_cache)
                cfg = hf_config(spec, cache_dir=args.tokenizer_cache)
                ctx.memo[("cache_spec", model_name)] = cache_spec(spec, cache_dir=args.tokenizer_cache)
                ctx.memo[("hidden_size", model_name)] = hidden_size(cfg)
            except (OSError, ValueError):
                # Planning may include unrelated model families whose optional local adapters are unavailable.
                continue
    key = StepKey.parse(args.step_key)
    node = dag.steps.get(key)
    if node is None:
        raise RecoveryError(f"step not found: {key}")
    body = node.body()
    if not isinstance(body, EvalBody):
        raise RecoveryError(f"step is not an EvalBody: {key}")
    label = str(node.spec.args.get("arm", ""))
    if args.result is not None and not (args.probe_load or args.execute) and label.startswith("map:"):
        if body.pair is None:
            raise RecoveryError("mapped --result fallback requires a pipeline pair")
        arm = SimpleNamespace(kind="mapped", label=label, model=body.pair.receiver, source=body.pair.source)
        body._arm = arm
    else:
        arm = body.arm()
    if arm is None:
        raise RecoveryError(f"arm did not resolve: {key}")
    placement = _split_placement(
        arm.kind,
        gpus,
        receiver_device_count=args.receiver_device_count,
        receiver_devices=args.receiver_devices,
        receiver_cpu_offload=args.receiver_cpu_offload,
        mapped_source_device=args.mapped_source_device,
        native_cpu_offload=args.native_cpu_offload,
    )
    placement_weight = args.cpu_offload_gpu_weight

    locked_ids, locked_digests = load_locked_ids(args.item_lock, body.spec.id)
    every = eval_items_of(body.ctx, body.spec, body.items)
    by_id = {item.id: item for item in every}
    missing_from_eval = [item_id for item_id in locked_ids if item_id not in by_id]
    if missing_from_eval:
        raise RecoveryError(f"canonical IDs absent from current eval: {missing_from_eval[:3]}")
    digest_mismatch = [item_id for item_id in locked_ids if prompt_digest(by_id[item_id]) != locked_digests[item_id]]
    if digest_mismatch:
        raise RecoveryError(f"canonical prompt digests changed: {digest_mismatch[:3]}")

    base = args.result if args.result is not None else body.base()
    if base is None:
        raise RecoveryError(f"result base did not resolve: {key}")
    if args.probe_load or args.execute:
        _validate_execution_base(base, body.base())
    old_header, old_rows = read_with_shards(base)
    if old_header and old_header.get("result_key") != base.stem:
        raise RecoveryError(f"existing RowLog result_key does not match canonical base: {base}")
    pending_ids, incomplete_ids, retry_pending_ids = select_pending_ids(
        locked_ids, old_rows, args.retry_id, budget_first=body.spec.budget_first,
        budget_retry=body.spec.budget_retry, retry_max_new=args.retry_max_new,
    )
    if args.missing_id or args.explicit_missing_only:
        pending_ids, incomplete_ids = select_explicit_missing_ids(
            locked_ids, old_rows, args.missing_id, retry_pending_ids,
        )
    if args.all_locked:
        pending_ids = locked_ids
    needs = body.needs([by_id[item_id] for item_id in pending_ids]) if pending_ids else {}
    effective_retry = args.retry_max_new if args.retry_max_new is not None else body.spec.budget_retry
    canonical_decode = body.spec.budget_retry or body.spec.budget_first
    if effective_retry is not None and effective_retry > canonical_decode:
        for item_id in retry_pending_ids:
            needs[item_id] += effective_retry - canonical_decode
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
        "placement": {name: list(devices) for name, devices in placement.items()} or {"pipeline": "normal"},
        "cpu_offload_gpu_weight": placement_weight if cpu_offload else None,
        "result": str(base),
        "result_key": base.stem,
        "lock": str(args.item_lock),
        "locked": len(locked_ids),
        "already_present": len(locked_ids) - len(incomplete_ids),
        "incomplete": len(incomplete_ids),
        "retry_pending": len(retry_pending_ids),
        "retry_ids": list(retry_pending_ids),
        "retry_max_new": effective_retry if retry_pending_ids else None,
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
    weight_arg = (
        {"receiver_first_share": placement_weight} if args.receiver_cpu_offload
        else {"device_first_share": placement_weight} if args.native_cpu_offload
        else {}
    )
    loaded = body.loaded(arm, speed, chunk.max_tokens, **placement, **weight_arg)
    if args.probe_load:
        release_arm()
        print(json.dumps({"loaded": True, "chunk": chunk.index, "max_tokens": chunk.max_tokens}, sort_keys=True))
        return 0
    try:
        chunk_retry_ids = tuple(item_id for item_id in chunk.ids if item_id in set(retry_pending_ids))
        run_works(
            [EvalWork(body.spec, body.items, body.n, shard=args.shard, n_shards=args.n_shards,
                      tokens=chunk.max_tokens, ids=chunk.ids, retry_max_new=args.retry_max_new,
                      retry_ids=chunk_retry_ids or None)],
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
    retry_pending = set(retry_pending_ids)
    missing_after = [
        item_id for item_id in chunk.ids
        if f"{item_id}|{'retry' if item_id in retry_pending else 'first'}" not in rows_after
    ]
    print(json.dumps({"chunk": chunk.index, "completed": len(chunk.ids) - len(missing_after),
                      "missing": missing_after}, sort_keys=True))
    return 0 if not missing_after else 3


if __name__ == "__main__":
    raise SystemExit(main())
