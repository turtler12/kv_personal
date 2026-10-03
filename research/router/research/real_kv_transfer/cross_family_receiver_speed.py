"""Receiver-only Qwen suffix latency experiments.

This executable intentionally has no source-model or translator dependency.  Run
``--mode eager`` and ``--mode compile`` as separate processes so compilation
state and memory cannot contaminate the eager measurements.
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import statistics
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache  # type: ignore


SCHEMA_VERSION = "cross-family-receiver-speed/v2"
QWEN14_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
CACHE_METHODS = ("dynamic", "static", "static_reuse")


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        stream.flush()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _ids(tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if not encoded:
        raise ValueError("receiver benchmark text tokenized to an empty sequence")
    return torch.tensor([encoded], dtype=torch.long, device=device)


def _forward(
    callable_model: Callable[..., Any],
    ids: torch.Tensor,
    *,
    cache: Any | None = None,
    cache_position: torch.Tensor | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "input_ids": ids,
        "past_key_values": cache,
        "use_cache": True,
        "logits_to_keep": 1,
    }
    if cache_position is not None:
        kwargs["cache_position"] = cache_position
    return callable_model(**kwargs)


def dynamic_to_static(
    cache: Any,
    model: Any,
    *,
    max_cache_len: int,
) -> StaticCache:
    """Copy a populated dynamic cache into a fresh preallocated StaticCache."""

    static = StaticCache(config=model.config, max_cache_len=max_cache_len)
    entries = list(cache)
    if not entries:
        raise ValueError("cannot convert an empty dynamic cache")
    sequence_length = int(entries[0][0].shape[-2])
    positions = torch.arange(sequence_length, device=entries[0][0].device)
    for layer_index, (keys, values) in enumerate(entries):
        if int(keys.shape[-2]) != sequence_length:
            raise ValueError("dynamic cache layers have inconsistent lengths")
        static.update(
            keys,
            values,
            layer_index,
            {"cache_position": positions},
        )
    return static


def refill_static(cache: StaticCache, dynamic_cache: Any) -> StaticCache:
    """Reset and refill an existing StaticCache without replacing its storage."""

    entries = list(dynamic_cache)
    if not entries:
        raise ValueError("cannot refill from an empty dynamic cache")
    sequence_length = int(entries[0][0].shape[-2])
    positions = torch.arange(sequence_length, device=entries[0][0].device)
    cache.reset()
    for layer_index, (keys, values) in enumerate(entries):
        if int(keys.shape[-2]) != sequence_length:
            raise ValueError("dynamic cache layers have inconsistent lengths")
        cache.update(
            keys,
            values,
            layer_index,
            {"cache_position": positions},
        )
    return cache


def _static_storage_ptrs(cache: StaticCache) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(layer.keys.data_ptr()), int(layer.values.data_ptr()))
        for layer in cache.layers
        if layer.is_initialized
    )


def _compile_counters() -> dict[str, Any]:
    """Snapshot Dynamo counters without requiring compilation to be enabled."""

    try:
        from torch._dynamo.utils import counters  # type: ignore
    except (ImportError, AttributeError):
        return {"available": False, "unique_graphs": 0}
    stats = {str(key): int(value) for key, value in counters["stats"].items()}
    graph_breaks = int(sum(counters["graph_break"].values()))
    return {
        "available": True,
        "unique_graphs": int(stats.get("unique_graphs", 0)),
        "stats": stats,
        "graph_breaks": graph_breaks,
    }


def _counter_delta(before: dict[str, Any], after: dict[str, Any]) -> int:
    return int(after.get("unique_graphs", 0)) - int(before.get("unique_graphs", 0))


def _prepare_cache(
    model: Any,
    callable_model: Callable[..., Any],
    prefix_ids: torch.Tensor,
    suffix_tokens: int,
    method: str,
    reusable_static: StaticCache | None = None,
) -> tuple[Any, torch.Tensor | None]:
    prefix = _forward(callable_model, prefix_ids)
    cache = prefix.past_key_values
    if method == "dynamic":
        return cache, None
    if method == "static_reuse":
        if reusable_static is None:
            raise ValueError("static_reuse requires a preallocated cache")
        static = refill_static(reusable_static, cache)
    elif method == "static":
        static = dynamic_to_static(
            cache,
            model,
            max_cache_len=int(prefix_ids.shape[-1]) + suffix_tokens + 8,
        )
    else:
        raise ValueError(f"unknown cache method {method!r}")
    positions = torch.arange(
        int(prefix_ids.shape[-1]),
        int(prefix_ids.shape[-1]) + suffix_tokens,
        device=prefix_ids.device,
    )
    return static, positions


def _result_signature(output: Any) -> tuple[torch.Tensor, list[int]]:
    logits = output.logits[:, -1].detach().float().cpu()
    tokens = output.logits.detach().float().argmax(-1).cpu().reshape(-1).tolist()
    return logits, [int(token) for token in tokens]


def receiver_microbenchmark(
    model: Any,
    tokenizer: Any,
    cases: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    mode: str = "eager",
    repeats: int = 3,
    warmups: int = 1,
    methods: Sequence[str] = CACHE_METHODS,
    profile_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure DynamicCache, StaticCache, and full-native receiver forwards.

    Cache creation or copying is excluded from ``suffix_only`` rows and included
    in independent ``end_to_end`` rows.  Every timed request receives a fresh
    cache because suffix forwards mutate both dynamic and static caches.
    """

    if mode not in {"eager", "compile"}:
        raise ValueError("mode must be eager or compile")
    if repeats <= 0 or warmups < 0 or not cases:
        raise ValueError("benchmark requires cases, repeats > 0, and warmups >= 0")
    selected_methods = tuple(dict.fromkeys(methods))
    if not selected_methods or any(
        method not in CACHE_METHODS for method in selected_methods
    ):
        raise ValueError(f"methods must be selected from {CACHE_METHODS}")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    device = next(model.parameters()).device
    model.eval()
    callable_model: Callable[..., Any] = model
    if mode == "compile":
        callable_model = torch.compile(model, dynamic=False, fullgraph=False)

    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    warmup_compile_observations: list[dict[str, Any]] = []
    with path.open("x") as stream, torch.inference_mode():
        for case in cases:
            prefix_ids = _ids(tokenizer, case["prefix"], device)
            suffix_ids = _ids(tokenizer, case["suffix"], device)
            full_ids = _ids(tokenizer, case["prefix"] + case["suffix"], device)
            concatenated = torch.cat((prefix_ids, suffix_ids), dim=-1)
            if not torch.equal(concatenated, full_ids):
                raise ValueError(
                    f"case {case['id']!r} is not stable at the prefix/suffix token boundary"
                )

            eager_cache, eager_positions = _prepare_cache(
                model, model, prefix_ids, int(suffix_ids.shape[-1]), "dynamic"
            )
            eager_reference = _forward(
                model,
                suffix_ids,
                cache=eager_cache,
                cache_position=eager_positions,
            )
            reference_logits, reference_tokens = _result_signature(eager_reference)

            reusable_static: StaticCache | None = None
            reusable_ptrs: tuple[tuple[int, int], ...] | None = None
            if "static_reuse" in selected_methods:
                reusable_prefix = _forward(model, prefix_ids)
                reusable_static = dynamic_to_static(
                    reusable_prefix.past_key_values,
                    model,
                    max_cache_len=int(prefix_ids.shape[-1])
                    + int(suffix_ids.shape[-1])
                    + 8,
                )
                reusable_ptrs = _static_storage_ptrs(reusable_static)

            for method in selected_methods:
                key = f"{method}_{mode}"
                warmup_before = _compile_counters()
                try:
                    for _ in range(warmups):
                        cache, positions = _prepare_cache(
                            model,
                            callable_model,
                            prefix_ids,
                            int(suffix_ids.shape[-1]),
                            method,
                            reusable_static,
                        )
                        _forward(
                            callable_model,
                            suffix_ids,
                            cache=cache,
                            cache_position=positions,
                        )
                    warmup_after = _compile_counters()
                    warmup_compile_observations.append(
                        {
                            "case": case["id"],
                            "method": method,
                            "before": warmup_before,
                            "after": warmup_after,
                            "new_compilations": _counter_delta(
                                warmup_before, warmup_after
                            ),
                            "included_in_benchmark": False,
                        }
                    )
                    for measurement in ("suffix_only", "end_to_end"):
                        for repeat in range(repeats):
                            setup_before = _compile_counters()
                            if measurement == "suffix_only":
                                cache, positions = _prepare_cache(
                                    model,
                                    callable_model,
                                    prefix_ids,
                                    int(suffix_ids.shape[-1]),
                                    method,
                                    reusable_static,
                                )
                                setup_after = _compile_counters()
                                _sync(device)
                                compile_before = _compile_counters()
                                started = time.perf_counter()
                                output = _forward(
                                    callable_model,
                                    suffix_ids,
                                    cache=cache,
                                    cache_position=positions,
                                )
                                _sync(device)
                                finished = time.perf_counter()
                            else:
                                setup_after = setup_before
                                _sync(device)
                                compile_before = _compile_counters()
                                started = time.perf_counter()
                                cache, positions = _prepare_cache(
                                    model,
                                    callable_model,
                                    prefix_ids,
                                    int(suffix_ids.shape[-1]),
                                    method,
                                    reusable_static,
                                )
                                output = _forward(
                                    callable_model,
                                    suffix_ids,
                                    cache=cache,
                                    cache_position=positions,
                                )
                                _sync(device)
                                finished = time.perf_counter()
                            compile_after = _compile_counters()
                            elapsed = (finished - started) * 1000.0
                            logits, tokens = _result_signature(output)
                            row = {
                                "schema_version": SCHEMA_VERSION,
                                "case": case["id"],
                                "mode": mode,
                                "method": method,
                                "measurement": measurement,
                                "repeat": repeat,
                                "prefix_tokens": int(prefix_ids.shape[-1]),
                                "suffix_tokens": int(suffix_ids.shape[-1]),
                                "elapsed_ms": elapsed,
                                "compile_counters_before": compile_before,
                                "compile_counters_after": compile_after,
                                "new_compilations": _counter_delta(
                                    compile_before, compile_after
                                ),
                                "timed_row_triggered_compilation": _counter_delta(
                                    compile_before, compile_after
                                )
                                > 0,
                                "untimed_setup_new_compilations": _counter_delta(
                                    setup_before, setup_after
                                ),
                                "finite_logits": bool(torch.isfinite(logits).all()),
                                "top1_tokens": tokens,
                                "reference_top1_tokens": reference_tokens,
                                "token_exact": tokens == reference_tokens,
                                "max_abs_logit_diff": float(
                                    (logits - reference_logits).abs().max().item()
                                ),
                                "logits_close": bool(
                                    torch.allclose(
                                        logits,
                                        reference_logits,
                                        atol=2e-2,
                                        rtol=2e-2,
                                    )
                                ),
                                "cache_object_id": id(cache)
                                if method == "static_reuse"
                                else None,
                                "static_object_stable": (
                                    cache is reusable_static
                                    if method == "static_reuse"
                                    else None
                                ),
                                "cache_storage_ptrs": _static_storage_ptrs(cache)
                                if method == "static_reuse"
                                else None,
                                "static_storage_stable": (
                                    _static_storage_ptrs(cache) == reusable_ptrs
                                    if method == "static_reuse"
                                    else None
                                ),
                            }
                            rows.append(row)
                            stream.write(json.dumps(row, sort_keys=True) + "\n")
                            stream.flush()

                except Exception as exc:  # A compile/cache method may be unsupported.
                    failures[key] = repr(exc)
                    failure_after = _compile_counters()
                    failure_row = {
                        "schema_version": SCHEMA_VERSION,
                        "case": case["id"],
                        "mode": mode,
                        "method": method,
                        "status": "failed",
                        "error": repr(exc),
                        "compile_counters_before": warmup_before,
                        "compile_counters_after": failure_after,
                        "new_compilations": _counter_delta(
                            warmup_before, failure_after
                        ),
                    }
                    stream.write(json.dumps(failure_row, sort_keys=True) + "\n")
                    stream.flush()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            full_key = f"full_native_{mode}"
            warmup_before = _compile_counters()
            try:
                for _ in range(warmups):
                    _forward(callable_model, full_ids)
                warmup_after = _compile_counters()
                warmup_compile_observations.append(
                    {
                        "case": case["id"],
                        "method": "full_native",
                        "before": warmup_before,
                        "after": warmup_after,
                        "new_compilations": _counter_delta(warmup_before, warmup_after),
                        "included_in_benchmark": False,
                    }
                )
                for repeat in range(repeats):
                    _sync(device)
                    compile_before = _compile_counters()
                    started = time.perf_counter()
                    output = _forward(callable_model, full_ids)
                    _sync(device)
                    finished = time.perf_counter()
                    compile_after = _compile_counters()
                    elapsed = (finished - started) * 1000.0
                    logits, tokens = _result_signature(output)
                    row = {
                        "schema_version": SCHEMA_VERSION,
                        "case": case["id"],
                        "mode": mode,
                        "method": "full_native",
                        "measurement": "end_to_end",
                        "repeat": repeat,
                        "prefix_tokens": int(prefix_ids.shape[-1]),
                        "suffix_tokens": int(suffix_ids.shape[-1]),
                        "elapsed_ms": elapsed,
                        "compile_counters_before": compile_before,
                        "compile_counters_after": compile_after,
                        "new_compilations": _counter_delta(
                            compile_before, compile_after
                        ),
                        "timed_row_triggered_compilation": _counter_delta(
                            compile_before, compile_after
                        )
                        > 0,
                        "untimed_setup_new_compilations": 0,
                        "finite_logits": bool(torch.isfinite(logits).all()),
                        "top1_tokens": tokens,
                        "reference_top1_tokens": reference_tokens,
                        "token_exact": tokens == reference_tokens,
                        "max_abs_logit_diff": float(
                            (logits - reference_logits).abs().max().item()
                        ),
                        "logits_close": bool(
                            torch.allclose(
                                logits,
                                reference_logits,
                                atol=2e-2,
                                rtol=2e-2,
                            )
                        ),
                    }
                    rows.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
            except Exception as exc:
                failures[full_key] = repr(exc)
                failure_after = _compile_counters()
                stream.write(
                    json.dumps(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "case": case["id"],
                            "mode": mode,
                            "method": "full_native",
                            "status": "failed",
                            "error": repr(exc),
                            "compile_counters_before": warmup_before,
                            "compile_counters_after": failure_after,
                            "new_compilations": _counter_delta(
                                warmup_before, failure_after
                            ),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()

    if profile_path is not None:
        # Run the profiler after all timing so it cannot perturb later rows.
        case = cases[0]
        prefix_ids = _ids(tokenizer, case["prefix"], device)
        suffix_ids = _ids(tokenizer, case["suffix"], device)
        with torch.inference_mode():
            profile_cache, profile_positions = _prepare_cache(
                model,
                callable_model,
                prefix_ids,
                int(suffix_ids.shape[-1]),
                "dynamic",
            )
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
            ) as profiler:
                _forward(
                    callable_model,
                    suffix_ids,
                    cache=profile_cache,
                    cache_position=profile_positions,
                )
                _sync(device)
        trace = Path(profile_path)
        trace.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(trace))

    grouped: dict[str, list[float]] = {}
    steady_grouped: dict[str, list[float]] = {}
    for row in rows:
        key = f"{row['method']}:{row['measurement']}"
        grouped.setdefault(key, []).append(float(row["elapsed_ms"]))
        if not row["timed_row_triggered_compilation"]:
            steady_grouped.setdefault(key, []).append(float(row["elapsed_ms"]))
    return {
        "mode": mode,
        "rows_path": str(path),
        "case_count": len(cases),
        "methods": list(selected_methods),
        "repeats": repeats,
        "warmups_excluded": warmups,
        "warmup_compile_observations": warmup_compile_observations,
        "median_ms": {
            key: statistics.median(values) for key, values in sorted(grouped.items())
        },
        "median_ms_without_new_compilation": {
            key: statistics.median(values)
            for key, values in sorted(steady_grouped.items())
        },
        "all_receiver_variants_token_exact": all(
            row.get("token_exact", True) for row in rows
        ),
        "all_receiver_variants_logits_close": all(
            row.get("logits_close", True) for row in rows
        ),
        "timed_rows_with_new_compilation": sum(
            bool(row["timed_row_triggered_compilation"]) for row in rows
        ),
        "all_static_reuse_storage_stable": (
            all(
                bool(row["static_storage_stable"]) and bool(row["static_object_stable"])
                for row in rows
                if row["method"] == "static_reuse"
            )
            if any(row["method"] == "static_reuse" for row in rows)
            else None
        ),
        "failures": failures,
        "timing_contract": (
            "suffix_only excludes cache prefill/copy; end_to_end includes it. "
            "Warmups and profiler runs are excluded from benchmark rows. Rows "
            "that create a new Dynamo graph are labeled and excluded from "
            "median_ms_without_new_compilation."
        ),
    }


def _synthetic_cases() -> list[dict[str, str]]:
    return [
        {
            "id": "synthetic-receiver-0",
            "prefix": (
                "System: Answer from the records.\n"
                "User: The cedar box is blue. The maple box is red.\n"
                "Assistant: Records loaded.\n"
            ),
            "suffix": "User: What color is the cedar box?\nAssistant:",
        }
    ]


def _load_cases(path: Path | None, count: int) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    if path is None:
        return _synthetic_cases()[:count]
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise ValueError("cases file must contain a JSON list")
    cases = [
        {"id": row["id"], "prefix": row["prefix"], "suffix": row["suffix"]}
        for row in value[:count]
    ]
    if not cases:
        raise ValueError("cases file contains no selected cases")
    return cases


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--methods", nargs="+", choices=CACHE_METHODS, default=list(CACHE_METHODS)
    )
    parser.add_argument("--mode", choices=("eager", "compile"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--target-revision", default=QWEN14_REVISION)
    parser.add_argument("--skip-revision-path-check", action="store_true")
    parser.add_argument("--profile", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if not args.skip_revision_path_check and args.target_revision not in str(
            args.target.resolve()
        ):
            raise ValueError("target path does not resolve through the pinned revision")
        cases = _load_cases(args.cases, args.count)
        dtype = getattr(torch, args.dtype)
        tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.target,
            local_files_only=True,
            torch_dtype=dtype,
            attn_implementation=args.attention,
        ).to(args.device)
        cuda_version = getattr(
            __import__("torch.version", fromlist=["cuda"]), "cuda", None
        )
        config = {
            "schema_version": SCHEMA_VERSION,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "cuda": cuda_version,
            "model_layers": getattr(model.config, "num_hidden_layers", None),
            "process_isolation": (
                "Run eager and compile modes in distinct invocations/output directories."
            ),
        }
        _write_json_exclusive(args.output / "config.json", config)
        _write_json_exclusive(args.output / "cases.json", cases)
        summary = receiver_microbenchmark(
            model,
            tokenizer,
            cases,
            args.output / "rows.jsonl",
            mode=args.mode,
            repeats=args.repeats,
            warmups=args.warmups,
            methods=args.methods,
            profile_path=args.output / "profile.json" if args.profile else None,
        )
        _write_json_exclusive(args.output / "summary.json", summary)
        _write_json_exclusive(args.output / "DONE.json", {"status": "complete"})
        return 0
    except Exception as exc:
        _write_json_exclusive(
            args.output / "FAILED.json",
            {
                "status": "failed",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
