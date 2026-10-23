#!/usr/bin/env python3
"""Matched serial-vs-overlapped context scaling for Qwen2.5 3B -> 72B adapters.

The source model prefills a StaticCache in bounded chunks.  Each completed chunk is
mapped either immediately (serial control) or on the target GPUs while the source
prefills the next chunk (overlap).  Both schedules use the same prompts, chunk size,
mapper, absolute positions, target boundary token, and public ARM/decode interfaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "overlap-scaling/v1"
SOURCE = "q25-3B"
TARGET = "q25-72B"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, destination)


def sync_all(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


def reset_peaks(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)


def peaks(torch: Any) -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    return [
        {
            "index": index,
            "allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        }
        for index in range(torch.cuda.device_count())
    ]


def error(exc: BaseException) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(limit=12),
        "at": utc_now(),
    }


def git_record() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    good = [float(row["total_ms"]) for row in rows if row.get("ok")]
    if not good:
        return {"count": 0, "p50_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None}
    return {
        "count": len(good),
        "p50_ms": statistics.median(good),
        "mean_ms": statistics.mean(good),
        "min_ms": min(good),
        "max_ms": max(good),
    }


def cache_probe(cache: tuple, torch: Any) -> list[dict[str, Any]]:
    """Small deterministic cache sample for serial/overlap equivalence checks."""
    result: list[dict[str, Any]] = []
    length = int(cache[0][0].shape[2])
    positions = sorted({0, length // 2, length - 1})
    for layer, (keys, values) in enumerate(cache):
        for kind, tensor in (("key", keys), ("value", values)):
            sample = tensor[:, :, positions, :].float()
            result.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "positions": positions,
                    "values": sample.cpu().reshape(-1).tolist(),
                }
            )
    return result


def compare_probe(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    if len(left) != len(right):
        return {"ok": False, "reason": "probe lengths differ"}
    maximum = 0.0
    exact = True
    for a, b in zip(left, right):
        if (a["layer"], a["kind"], a["positions"]) != (b["layer"], b["kind"], b["positions"]):
            return {"ok": False, "reason": "probe identities differ"}
        for x, y in zip(a["values"], b["values"]):
            delta = abs(float(x) - float(y))
            maximum = max(maximum, delta)
            exact = exact and delta == 0.0
    return {"ok": maximum <= 1e-3, "exact": exact, "max_abs": maximum}


def build_prompt_pool(tokenizer: Any, maximum: int, pool_docs: int = 32) -> Any:
    import torch
    from kvt.calibration import CalibrationSpec, disjoint_docs
    from kvt.registry import FINEWEB

    spec = CalibrationSpec(
        dataset=FINEWEB,
        sequence_length=maximum,
        train_sequences=0,
        selection_prompts=0,
        capture_stride=1,
        scan_limit=160_000,
    )
    per_doc = (maximum + pool_docs - 1) // pool_docs
    documents = disjoint_docs(
        spec,
        tokenizer,
        n_train=0,
        n_heldout=pool_docs,
        length=per_doc,
        draw_length=per_doc,
        overlap="allow",
        heldout_first=True,
    )[1]
    pool = [int(token) for document in documents for token in document]
    if len(pool) < maximum:
        raise ValueError(f"held-out prompt pool has {len(pool)} tokens; need {maximum}")
    return torch.tensor([pool[:maximum]])


def run_schedule(
    *,
    torch: Any,
    source: Any,
    target: Any,
    artifact: Any,
    source_rope: Any,
    target_rope: Any,
    prompt: Any,
    chunk_size: int,
    overlap: bool,
    capture: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    from kvt.arm import pipelined_bridged_prefix_cache
    from kvt.decode import decode_boundary

    target_device = next(target.model.parameters()).device
    prefix = prompt[:, :-1]
    boundary = prompt[:, -1:].to(target_device)
    reset_peaks(torch)
    sync_all(torch)
    started = time.perf_counter()
    result = pipelined_bridged_prefix_cache(
        source.model,
        target.model,
        artifact,
        prefix,
        source_rope=source_rope,
        target_rope=target_rope,
        chunk_size=chunk_size,
        enabled=True,
        overlap=overlap,
        fallback=False,
    )
    sync_all(torch)
    cache_ready = time.perf_counter()
    output = decode_boundary(target.model, boundary, result.cache)
    sync_all(torch)
    finished = time.perf_counter()
    observation = None
    if capture:
        observation = {
            "cache_probe": cache_probe(result.cache, torch),
            "logits": output.logits[:, -1].float().cpu().reshape(-1).tolist(),
            "argmax": int(output.logits[:, -1].argmax()),
        }
    row = {
        "ok": True,
        "total_ms": (finished - started) * 1000,
        "cache_ready_ms": (cache_ready - started) * 1000,
        "boundary_ms": (finished - cache_ready) * 1000,
        "pipeline_timings_ms": result.timings_ms,
        "used_pipeline": result.used_pipeline,
        "gpu_peaks": peaks(torch),
        "recorded_at": utc_now(),
    }
    del output, result
    return row, observation


def compare_observations(serial: dict[str, Any], overlap: dict[str, Any]) -> dict[str, Any]:
    cache = compare_probe(serial["cache_probe"], overlap["cache_probe"])
    maximum = max(abs(float(a) - float(b)) for a, b in zip(serial["logits"], overlap["logits"]))
    return {
        "cache": cache,
        "logits_max_abs": maximum,
        "argmax_equal": serial["argmax"] == overlap["argmax"],
        "serial_argmax": serial["argmax"],
        "overlap_argmax": overlap["argmax"],
        "ok": bool(cache.get("ok")) and maximum <= 1e-3 and serial["argmax"] == overlap["argmax"],
    }


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-mapper", required=True)
    ap.add_argument("--embedding-mapper", required=True)
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=("cache_only", "token_embeddings"),
        default=("cache_only", "token_embeddings"),
    )
    ap.add_argument("--lengths", nargs="+", type=int, required=True)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmups", type=int, default=0)
    ap.add_argument("--source-device", default="cuda:7")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    lengths = sorted(set(args.lengths))
    if not lengths or any(length < 2 for length in lengths):
        raise SystemExit("all lengths must be at least 2")
    if args.chunk_size < 1 or args.reps < 1 or args.warmups < 0:
        raise SystemExit("chunk-size/reps must be positive and warmups nonnegative")

    import torch
    from kvt import arm as arm_module
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model, load_tokenizer

    os.environ["KVT_MAP_ON_SOURCE"] = "0"
    output = Path(args.out).expanduser().resolve()
    all_mapper_paths = {
        "cache_only": Path(args.baseline_mapper).expanduser().resolve(),
        "token_embeddings": Path(args.embedding_mapper).expanduser().resolve(),
    }
    mapper_paths = {name: all_mapper_paths[name] for name in dict.fromkeys(args.variants)}
    identity = {
        "source": SOURCE,
        "target": TARGET,
        "lengths": lengths,
        "chunk_size": args.chunk_size,
        "reps": args.reps,
        "warmups": args.warmups,
        "source_device": args.source_device,
        "mappers": {name: {"path": str(path), "sha256": sha256(path)} for name, path in mapper_paths.items()},
    }
    if output.exists():
        payload = json.loads(output.read_text())
        if payload.get("schema") != SCHEMA or payload.get("identity") != identity:
            raise ValueError("existing output identity does not match this campaign")
    else:
        payload = {
            "schema": SCHEMA,
            "identity": identity,
            "metadata": {
                "git": git_record(),
                "environment": {key: value for key, value in os.environ.items() if key.startswith(("KVT_", "CUDA_", "HF_", "PYTORCH_"))},
                "created_at": utc_now(),
            },
            "variants": {},
            "status": "running",
        }
        atomic_json(output, payload)

    tokenizer = load_tokenizer(SOURCE)
    maximum = args.max_length or max(lengths)
    prompt_pool = build_prompt_pool(tokenizer, maximum)
    prompts = {length: prompt_pool[:, :length] for length in lengths}
    source = load_model(SOURCE, device=args.source_device, dtype="bfloat16", local_files_only=args.local_files_only)
    target = load_model(TARGET, device=args.source_device, dtype="bfloat16", local_files_only=args.local_files_only)
    source_rope, target_rope = QwenRotaryAdapter(source.model), QwenRotaryAdapter(target.model)
    target_device = str(next(target.model.parameters()).device)
    payload["metadata"]["target_mapping_device"] = target_device
    payload["metadata"]["gpus"] = [
        {"index": index, "name": torch.cuda.get_device_name(index), "total_bytes": int(torch.cuda.get_device_properties(index).total_memory)}
        for index in range(torch.cuda.device_count())
    ]
    atomic_json(output, payload)

    for variant, path in mapper_paths.items():
        variant_entry = payload["variants"].setdefault(variant, {"lengths": {}})
        load_device = target_device if variant == "token_embeddings" else "cpu"
        artifact = load_mapper_artifact(path, device=load_device)
        variant_entry["has_embedding_residual"] = bool(artifact.has_embedding_residual)
        if not artifact.has_embedding_residual:
            # Resident mapper packing is process setup, not per-request TTFT.  Build it
            # once before the measured schedule so the first serial point is not a cold
            # 1.3 GB weight-pack outlier.
            arm_module._packed_runtime(artifact, torch.device(target_device), torch.bfloat16)
        atomic_json(output, payload)
        for length in lengths:
            length_entry = variant_entry["lengths"].setdefault(str(length), {})
            observations: dict[str, dict[str, Any]] = {}
            for schedule, overlap in (("serial_chunked", False), ("overlap", True)):
                rows = length_entry.setdefault(schedule, [])
                completed = len([row for row in rows if row.get("ok")])
                if completed >= args.reps:
                    continue
                # Warm each schedule only at the smallest context.  Repeating warmups
                # at 262K-1M would double campaign cost without warming new kernels.
                for warmup in range(args.warmups if length == lengths[0] else 0):
                    try:
                        row, _ = run_schedule(
                            torch=torch,
                            source=source,
                            target=target,
                            artifact=artifact,
                            source_rope=source_rope,
                            target_rope=target_rope,
                            prompt=prompts[length],
                            chunk_size=args.chunk_size,
                            overlap=overlap,
                            capture=False,
                        )
                        print(f"[warmup] {variant} {schedule} L={length}: {row['total_ms'] / 1000:.3f}s", flush=True)
                    finally:
                        torch.cuda.empty_cache()
                for repetition in range(completed, args.reps):
                    try:
                        row, observation = run_schedule(
                            torch=torch,
                            source=source,
                            target=target,
                            artifact=artifact,
                            source_rope=source_rope,
                            target_rope=target_rope,
                            prompt=prompts[length],
                            chunk_size=args.chunk_size,
                            overlap=overlap,
                            capture=repetition == 0,
                        )
                        row["repetition"] = repetition
                        rows.append(row)
                        if observation is not None:
                            observations[schedule] = observation
                        print(f"[result] {variant} {schedule} L={length}: {row['total_ms'] / 1000:.3f}s", flush=True)
                    except BaseException as exc:
                        rows.append({"ok": False, "repetition": repetition, "error": error(exc), "gpu_peaks": peaks(torch)})
                        print(f"[error] {variant} {schedule} L={length}: {type(exc).__name__}: {exc}", flush=True)
                    finally:
                        sync_all(torch)
                        torch.cuda.empty_cache()
                    atomic_json(output, payload)
            length_entry["serial_summary"] = summarize(length_entry.get("serial_chunked", []))
            length_entry["overlap_summary"] = summarize(length_entry.get("overlap", []))
            serial_ms = length_entry["serial_summary"]["p50_ms"]
            overlap_ms = length_entry["overlap_summary"]["p50_ms"]
            length_entry["overlap_speedup"] = serial_ms / overlap_ms if serial_ms is not None and overlap_ms else None
            if set(observations) == {"serial_chunked", "overlap"}:
                length_entry["equivalence"] = compare_observations(
                    observations["serial_chunked"], observations["overlap"]
                )
            atomic_json(output, payload)
        del artifact
        arm_module._PACKED_RUNTIMES.clear()
        sync_all(torch)
        torch.cuda.empty_cache()

    payload["status"] = "complete"
    payload["completed_at"] = utc_now()
    atomic_json(output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
