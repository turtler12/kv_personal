#!/usr/bin/env python3
"""Resumable Qwen2.5 3B -> 72B long-context evaluation campaign.

The runtime-heavy imports are deliberately lazy so schema, resume, atomic-write, and
pool-sizing helpers remain CPU-testable.  This tool does not modify the historical
``tools/long_ladder.py`` result format.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "long-context-campaign/v1"
SOURCE_NAME = "q25-3B"
TARGET_NAME = "q25-72B"
NEEDLE_FACT = "The access code for the vault in Zurich is {}."
NEEDLE_QUESTION = "\n\nQuestion: What is the access code for the vault in Zurich? Answer: The access code for the vault in Zurich is"
ENV_PREFIXES = ("KVT_", "CUDA_", "NCCL_", "PYTORCH_", "HF_", "TRANSFORMERS_")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Durably replace *path* with JSON in the same directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def required_pool_tokens(max_length: int, continuation: int, quality_docs: int, *, guard_tokens: int = 1) -> int:
    """Minimum flattened held-out pool for disjoint slices for all quality documents."""
    if max_length < 1 or continuation < 1 or quality_docs < 1 or guard_tokens < 0:
        raise ValueError("length, continuation, and quality_docs must be positive; guard_tokens nonnegative")
    return quality_docs * (max_length + continuation + guard_tokens)


def flatten_pool(documents: Iterable[Sequence[int]], minimum_tokens: int) -> list[int]:
    """Flatten documents, rejecting a pool that cannot cover the campaign."""
    if minimum_tokens < 1:
        raise ValueError("minimum_tokens must be positive")
    pool = [int(token) for document in documents for token in document]
    if len(pool) < minimum_tokens:
        raise ValueError(f"held-out token pool has {len(pool)} tokens; need at least {minimum_tokens}")
    return pool


def pool_slice(pool: Sequence[int], *, length: int, continuation: int, document_index: int) -> list[int]:
    stride = length + continuation + 1
    start = document_index * stride
    stop = start + length + continuation
    if start < 0 or stop > len(pool):
        raise ValueError(f"pool cannot provide document {document_index} at length {length} + {continuation}")
    return list(pool[start:stop])


def campaign_identity(args: argparse.Namespace, mapper_digest: str) -> dict[str, Any]:
    return {
        "source": SOURCE_NAME,
        "target": TARGET_NAME,
        "mapper_path": str(Path(args.mapper_path).expanduser().resolve()),
        "mapper_sha256": mapper_digest,
        "lengths": sorted(set(args.lengths)),
        "pool_docs": args.pool_docs,
        "cont": args.cont,
        "quality_docs": args.quality_docs,
        "ttft_reps": args.ttft_reps,
        "warmups": args.warmups,
        "device": args.device,
        "needle_depths": args.needle_depths,
    }


def new_campaign(identity: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "identity": dict(identity),
        "metadata": dict(metadata),
        "status": "running",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "lengths": {},
        "errors": [],
    }


def load_or_initialize(path: str | Path, identity: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    output = Path(path)
    if not output.exists():
        return new_campaign(identity, metadata)
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot resume invalid output {output}: {exc}") from exc
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"cannot resume schema {payload.get('schema')!r}; expected {SCHEMA!r}")
    if payload.get("identity") != dict(identity):
        raise ValueError("cannot resume: campaign identity differs from existing output")
    if not isinstance(payload.get("lengths"), dict) or not isinstance(payload.get("errors"), list):
        raise ValueError("cannot resume: malformed lengths/errors containers")
    payload["status"] = "running"
    payload["resumed_at"] = utc_now()
    payload["updated_at"] = utc_now()
    return payload


def git_revision() -> dict[str, Any]:
    def run(*command: str) -> str | None:
        try:
            return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def environment_record() -> dict[str, Any]:
    selected = {key: value for key, value in sorted(os.environ.items()) if key.startswith(ENV_PREFIXES)}
    return {
        "captured": selected,
        "python": sys.version,
        "platform": platform.platform(),
        "argv": sys.argv,
        "yarn": os.environ.get("KVT_YARN", ""),
        "shard": os.environ.get("KVT_SHARD", ""),
        "shard_fraction": os.environ.get("KVT_SHARD_FRAC", ""),
    }


def parse_metrics(values: Sequence[str]) -> list[str]:
    allowed = {"ttft", "quality"}
    parsed: list[str] = []
    for value in values:
        parsed.extend(part.strip() for part in value.split(",") if part.strip())
    unknown = sorted(set(parsed) - allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown metrics: {', '.join(unknown)}")
    if not parsed:
        raise argparse.ArgumentTypeError("select at least one metric")
    return sorted(set(parsed))


class Timeout(RuntimeError):
    pass


@contextlib.contextmanager
def deadline(seconds: float | None):
    if not seconds or seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return
    previous = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, lambda _signum, _frame: (_ for _ in ()).throw(Timeout(f"timed out after {seconds}s")))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous)


def error_record(stage: str, length: int | None, exc: BaseException, **context: Any) -> dict[str, Any]:
    return {
        "at": utc_now(), "stage": stage, "length": length, "type": type(exc).__name__,
        "message": str(exc), "context": context, "traceback": traceback.format_exc(limit=12),
    }


def ensure_length(payload: dict[str, Any], length: int) -> dict[str, Any]:
    return payload["lengths"].setdefault(str(length), {"length": length, "ttft": {}, "quality": {}})


def persist(path: str | Path, payload: dict[str, Any]) -> None:
    payload["updated_at"] = utc_now()
    atomic_write_json(path, payload)


def cuda_sync(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


def reset_cuda_peaks(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)


def cuda_peaks(torch: Any) -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    return [{
        "index": index,
        "name": torch.cuda.get_device_name(index),
        "allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
        "reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
    } for index in range(torch.cuda.device_count())]


def summarize_ms(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(sample["total_ms"]) for sample in samples if sample.get("ok") and "total_ms" in sample]
    if not values:
        return {"count": 0, "p50_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None}
    return {"count": len(values), "p50_ms": statistics.median(values), "mean_ms": statistics.mean(values),
            "min_ms": min(values), "max_ms": max(values)}


def build_pool(spec: Any, tokenizer: Any, *, pool_docs: int, needed: int) -> tuple[list[int], dict[str, Any]]:
    """Request sufficiently long held-out docs, increasing draw length until enough tokens exist."""
    from kvt.calibration import disjoint_docs
    per_doc = (needed + pool_docs - 1) // pool_docs
    _train, documents = disjoint_docs(spec, tokenizer, n_train=0, n_heldout=pool_docs,
                                      length=per_doc, draw_length=per_doc, overlap="allow", heldout_first=True)
    return flatten_pool(documents, needed), {"documents": len(documents), "tokens": sum(map(len, documents)),
                                             "requested_tokens_per_document": per_doc, "needed_tokens": needed}


def record_subresult(out: Path, payload: dict[str, Any], target: list[dict[str, Any]], row: dict[str, Any]) -> None:
    target.append(row)
    persist(out, payload)


def run_ttft(*, torch: Any, length: int, prefix: Any, source: Any, target: Any, mapper: Any,
             source_rope: Any, target_rope: Any, warmups: int, reps: int, timeout_seconds: float,
             payload: dict[str, Any], out: Path) -> None:
    from kvt.arm import bridge_cache, native_prefix_cache, run_native
    from kvt.decode import decode_boundary
    entry = ensure_length(payload, length)["ttft"]
    native = entry.setdefault("native", [])
    transfer = entry.setdefault("transfer", [])
    target_device = next(target.model.parameters()).device
    # Both arms consume exactly the same prompt. The transfer arm prefills all but
    # the final prompt token on A and lets B process that final token at the boundary.
    transfer_prefix = prefix[:, :-1]
    boundary = prefix[:, -1:].to(target_device)

    def measure(arm: str, recorded: bool, repetition: int) -> None:
        reset_cuda_peaks(torch)
        cuda_sync(torch)
        start = time.perf_counter()
        phases: dict[str, float | None] = {"prefill_ms": None, "map_ms": None, "target_decode_ms": None}
        if arm == "native":
            result = run_native(target.model, prefix)
            cuda_sync(torch)
            phases["prefill_ms"] = (time.perf_counter() - start) * 1000
            del result
        else:
            source_cache = native_prefix_cache(source.model, transfer_prefix)
            cuda_sync(torch)
            after_prefill = time.perf_counter()
            phases["prefill_ms"] = (after_prefill - start) * 1000
            cache = bridge_cache(source.model, target.model, mapper, source_cache, bridge="mapped",
                                 source_rope=source_rope, target_rope=target_rope)
            cuda_sync(torch)
            after_map = time.perf_counter()
            phases["map_ms"] = (after_map - after_prefill) * 1000
            decode_boundary(target.model, boundary, cache)
            cuda_sync(torch)
            phases["target_decode_ms"] = (time.perf_counter() - after_map) * 1000
            del source_cache, cache
        cuda_sync(torch)
        row = {"ok": True, "repetition": repetition, "total_ms": (time.perf_counter() - start) * 1000,
               "phases": phases, "gpu_peaks": cuda_peaks(torch), "recorded_at": utc_now()}
        if recorded:
            record_subresult(out, payload, native if arm == "native" else transfer, row)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    requested_arms = {
        item.strip() for item in os.environ.get("KVT_TTFT_ARMS", "native,transfer").split(",") if item.strip()
    }
    unknown_arms = requested_arms - {"native", "transfer"}
    if unknown_arms:
        raise ValueError(f"unsupported KVT_TTFT_ARMS values: {sorted(unknown_arms)}")
    for arm, rows in (("native", native), ("transfer", transfer)):
        if arm not in requested_arms:
            continue
        if len([row for row in rows if row.get("ok")]) >= reps:
            continue
        for warmup in range(warmups):
            with deadline(timeout_seconds):
                measure(arm, False, warmup)
        start_rep = len(rows)
        for repetition in range(start_rep, reps):
            try:
                with deadline(timeout_seconds):
                    measure(arm, True, repetition)
            except BaseException as exc:
                row = {"ok": False, "repetition": repetition, "error": error_record(f"ttft.{arm}", length, exc),
                       "recorded_at": utc_now(), "gpu_peaks": cuda_peaks(torch)}
                record_subresult(out, payload, rows, row)
    entry["native_summary"] = summarize_ms(native)
    entry["transfer_summary"] = summarize_ms(transfer)
    n = entry["native_summary"]["p50_ms"]
    t = entry["transfer_summary"]["p50_ms"]
    entry["speedup"] = n / t if n is not None and t else None
    persist(out, payload)


def continuation_quality(*, torch: Any, functional: Any, length: int, tokens: Sequence[int], source: Any,
                         target: Any, mapper: Any, source_rope: Any, target_rope: Any, cont: int) -> dict[str, Any]:
    from kvt.arm import bridged_prefix_cache
    from kvt.decode import decode_boundary
    ids = torch.tensor([tokens])
    prefix, tail = ids[:, :length], ids[:, length:length + cont]
    target_device = next(target.model.parameters()).device
    reset_cuda_peaks(torch)
    cache = bridged_prefix_cache(source.model, target.model, mapper, prefix, bridge="mapped",
                                 source_rope=source_rope, target_rope=target_rope)
    with torch.inference_mode():
        transferred = decode_boundary(target.model, tail.to(target_device), cache)
        native = target.model(input_ids=ids.to(target_device), logits_to_keep=cont)
    student = functional.log_softmax(transferred.logits.float(), -1)
    teacher = functional.log_softmax(native.logits.float(), -1)
    count = min(student.shape[1], teacher.shape[1], cont)
    value = functional.kl_div(student[:, -count:], teacher[:, -count:], log_target=True,
                              reduction="none").sum(-1).mean()
    row = {"ok": True, "kl": float(value), "tokens": count, "gpu_peaks": cuda_peaks(torch), "recorded_at": utc_now()}
    del cache, transferred, native
    return row


def needle_quality(*, torch: Any, length: int, pool_tokens: Sequence[int], doc_index: int, depth: float,
                   tokenizer: Any, source: Any, target: Any, mapper: Any, source_rope: Any, target_rope: Any) -> dict[str, Any]:
    from kvt.arm import bridged_prefix_cache
    from kvt.decode import decode_boundary
    code = f"{7000 + doc_index * 13}-{doc_index + 3}"
    fact = tokenizer.encode(" " + NEEDLE_FACT.format(code), add_special_tokens=False)
    question = tokenizer.encode(NEEDLE_QUESTION, add_special_tokens=False)
    wanted = tokenizer.encode(" " + code, add_special_tokens=False)
    if len(fact) >= length:
        raise ValueError("needle fact is longer than requested prefix")
    body = list(pool_tokens[:length - len(fact)])
    cut = int(len(body) * depth)
    prefix = torch.tensor([body[:cut] + fact + body[cut:]])
    target_device = next(target.model.parameters()).device
    reset_cuda_peaks(torch)
    cache = bridged_prefix_cache(source.model, target.model, mapper, prefix, bridge="mapped",
                                 source_rope=source_rope, target_rope=target_rope)
    current = torch.tensor([question], device=target_device)
    generated: list[int] = []
    with torch.inference_mode():
        output = decode_boundary(target.model, current, cache)
        for _ in wanted:
            token = int(output.logits[0, -1].argmax())
            generated.append(token)
            output = decode_boundary(target.model, torch.tensor([[token]], device=target_device), output.past_key_values)
    return {"ok": True, "depth": depth, "expected_token_ids": wanted, "generated_token_ids": generated,
            "exact": generated == wanted, "expected_text": tokenizer.decode(wanted),
            "generated_text": tokenizer.decode(generated), "gpu_peaks": cuda_peaks(torch), "recorded_at": utc_now()}


def run_quality(*, torch: Any, functional: Any, length: int, pool: Sequence[int], args: argparse.Namespace,
                tokenizer: Any, source: Any, target: Any, mapper: Any, source_rope: Any, target_rope: Any,
                payload: dict[str, Any], out: Path) -> None:
    quality = ensure_length(payload, length)["quality"]
    documents = quality.setdefault("documents", [])
    by_index = {row.get("document_index"): row for row in documents}
    for document_index in range(args.quality_docs):
        row = by_index.setdefault(document_index, {"document_index": document_index, "continuation": None, "needles": []})
        if row not in documents:
            documents.append(row)
        tokens = pool_slice(pool, length=length, continuation=args.cont, document_index=document_index)
        if not row.get("continuation"):
            try:
                with deadline(args.timeout_seconds):
                    row["continuation"] = continuation_quality(torch=torch, functional=functional, length=length,
                        tokens=tokens, source=source, target=target, mapper=mapper, source_rope=source_rope,
                        target_rope=target_rope, cont=args.cont)
            except BaseException as exc:
                row["continuation"] = {"ok": False, "error": error_record("quality.continuation", length, exc,
                                                                             document_index=document_index)}
            persist(out, payload)
        completed_depths = {item.get("depth") for item in row["needles"]}
        for depth in args.needle_depths:
            if depth in completed_depths:
                continue
            try:
                with deadline(args.timeout_seconds):
                    needle = needle_quality(torch=torch, length=length, pool_tokens=tokens, doc_index=document_index,
                        depth=depth, tokenizer=tokenizer, source=source, target=target, mapper=mapper,
                        source_rope=source_rope, target_rope=target_rope)
            except BaseException as exc:
                needle = {"ok": False, "depth": depth,
                          "error": error_record("quality.needle", length, exc, document_index=document_index, depth=depth)}
            row["needles"].append(needle)
            persist(out, payload)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    kls = [row["continuation"]["kl"] for row in documents if row.get("continuation", {}).get("ok")]
    needles = [needle["exact"] for row in documents for needle in row.get("needles", []) if needle.get("ok")]
    quality["summary"] = {"kl_count": len(kls), "kl_mean": statistics.mean(kls) if kls else None,
                          "kl_median": statistics.median(kls) if kls else None,
                          "needle_count": len(needles), "needle_accuracy": statistics.mean(needles) if needles else None}
    persist(out, payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapper-path", required=True)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--pool-docs", type=int, required=True)
    parser.add_argument("--cont", type=int, required=True)
    parser.add_argument("--quality-docs", type=int, required=True)
    parser.add_argument("--ttft-reps", type=int, required=True)
    parser.add_argument("--warmups", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--metrics", nargs="+", default=["ttft", "quality"], help="ttft, quality, or both")
    parser.add_argument("--needle-depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--timeout-seconds", type=float, default=0.0, help="per sub-result; 0 disables")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        args.metrics = parse_metrics(args.metrics)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if any(length < 2 for length in args.lengths):
        parser.error("all lengths must be at least 2")
    for name in ("pool_docs", "cont", "quality_docs", "ttft_reps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if any(not 0.0 <= depth <= 1.0 for depth in args.needle_depths):
        parser.error("needle depths must be in [0, 1]")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    mapper_path = Path(args.mapper_path).expanduser().resolve()
    mapper_digest = sha256_file(mapper_path)
    identity = campaign_identity(args, mapper_digest)
    metadata = {"environment": environment_record(), "git": git_revision(), "started_at": utc_now()}
    out = Path(args.out).expanduser().resolve()
    payload = load_or_initialize(out, identity, metadata)
    payload.setdefault("invocations", []).append({"at": utc_now(), "metrics": args.metrics})
    persist(out, payload)

    try:
        import torch
        import torch.nn.functional as functional
        from kvt.calibration import CalibrationSpec
        from kvt.mapper import load_mapper_artifact
        from kvt.modeling import QwenRotaryAdapter
        from kvt.registry import FINEWEB, load_model, load_tokenizer

        tokenizer = load_tokenizer(SOURCE_NAME)
        # The held-out corpus is independent of mapper training. The registry pin and env-controlled
        # YaRN/sharding behavior are the same path used by the historical ladder.
        spec = CalibrationSpec(dataset=FINEWEB, sequence_length=max(args.lengths), train_sequences=0,
                               selection_prompts=0, capture_stride=1, scan_limit=160_000)
        needed = required_pool_tokens(max(args.lengths), args.cont, args.quality_docs)
        pool, pool_meta = build_pool(spec, tokenizer, pool_docs=args.pool_docs, needed=needed)
        payload["metadata"]["pool"] = pool_meta
        persist(out, payload)

        mapper = load_mapper_artifact(mapper_path, device=args.device)
        source = load_model(SOURCE_NAME, device=args.device, dtype="bfloat16", local_files_only=args.local_files_only)
        target = load_model(TARGET_NAME, device=args.device, dtype="bfloat16", local_files_only=args.local_files_only)
        source_rope, target_rope = QwenRotaryAdapter(source.model), QwenRotaryAdapter(target.model)
        payload["metadata"]["visible_gpus"] = [{"index": i, "name": torch.cuda.get_device_name(i),
            "total_memory_bytes": int(torch.cuda.get_device_properties(i).total_memory)} for i in range(torch.cuda.device_count())]
        persist(out, payload)

        for length in sorted(set(args.lengths)):
            ensure_length(payload, length)
            persist(out, payload)
            prefix = torch.tensor([pool_slice(pool, length=length, continuation=args.cont, document_index=0)[:length]])
            if "ttft" in args.metrics:
                try:
                    run_ttft(torch=torch, length=length, prefix=prefix, source=source, target=target, mapper=mapper,
                             source_rope=source_rope, target_rope=target_rope, warmups=args.warmups,
                             reps=args.ttft_reps, timeout_seconds=args.timeout_seconds, payload=payload, out=out)
                except BaseException as exc:
                    payload["errors"].append(error_record("ttft", length, exc))
                    persist(out, payload)
            if "quality" in args.metrics:
                try:
                    run_quality(torch=torch, functional=functional, length=length, pool=pool, args=args,
                                tokenizer=tokenizer, source=source, target=target, mapper=mapper,
                                source_rope=source_rope, target_rope=target_rope, payload=payload, out=out)
                except BaseException as exc:
                    payload["errors"].append(error_record("quality", length, exc))
                    persist(out, payload)
    except BaseException as exc:
        payload["errors"].append(error_record("campaign", None, exc))
        payload["status"] = "failed"
        persist(out, payload)
        raise
    payload["status"] = "complete"
    payload["completed_at"] = utc_now()
    persist(out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
