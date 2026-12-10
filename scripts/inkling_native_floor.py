"""Measure cold native Mini and Small first-token calls on identical frozen IDs."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_online import engine_timing
from kvt_vllm.inkling_transfer import atomic_write, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--role", choices=["mini", "small"], required=True)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--max-model-len", type=int, default=65537)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--native-chunk-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--engine-config", type=Path)
    p.add_argument("--warmup-tokens", type=int, default=128)
    p.add_argument("--window", choices=["daytime", "overnight"], default="daytime")
    args = p.parse_args()
    if args.warmup_tokens <= 0:
        raise ValueError("warmup tokens must be positive")
    if args.output.exists():
        raise ValueError("output must be new")
    rows = json.loads(args.inputs.read_text())
    if any(len(r["input_ids"]) >= args.max_model_len for r in rows):
        raise ValueError("prompt exceeds context limit")
    plan = pilot.prepare_raw(rows, kind="latency", window=args.window)
    args.output.mkdir(parents=True)
    if args.native_chunk_tokens == 1024:
        llm, identity = pilot.open_engine(args, args.output, plan)
    else:
        from vllm import LLM

        if args.native_chunk_tokens not in {4096, 8192, 16384}:
            raise ValueError("experimental native chunks must be 4096, 8192, or 16384")
        settings = pilot.engine_kwargs(args, args.output, plan)
        settings["max_num_batched_tokens"] = args.native_chunk_tokens
        began = time.perf_counter()
        llm = LLM(**settings)
        geometry = llm.collective_rpc("inkling_geometry", args=(args.revision,))
        identity = {key: value for key, value in geometry[0].items() if key != "rank"}
        atomic_write(args.output / "engine.json", identity)
        atomic_write(
            args.output / "latest-launch.json",
            dict(settings=settings, startup_wall_seconds=time.perf_counter() - began),
        )
    placements = llm.collective_rpc("inkling_placement")
    if any(
        v["actual_enable_prefix_caching"] or v["actual_max_num_batched_tokens"] != args.native_chunk_tokens
        for v in placements
    ):
        raise ValueError("native timing requires prefix caching disabled and matching chunk size")
    atomic_write(args.output / "placement.json", placements)
    # Warm runtime kernels once. Every subsequent request still computes its entire prompt.
    warm_ids = rows[0]["input_ids"][:args.warmup_tokens]
    warm_start = time.perf_counter()
    pilot.native_generate(llm, warm_ids, {"max_tokens": 1, "temperature": 0, "seed": 42})
    warmup = dict(tokens=len(warm_ids), requested_tokens=args.warmup_tokens,
                  input_ids_sha256=digest(warm_ids), seconds=time.perf_counter() - warm_start,
                  prefix_caching=False, included_in_measured_calls=False)
    atomic_write(args.output / "warmup.json", warmup)
    records = []
    for row in rows:
        start = time.perf_counter()
        result = pilot.native_generate(llm, row["input_ids"], {"max_tokens": 1, "temperature": 0, "seed": 42})
        elapsed = time.perf_counter() - start
        if len(result.outputs[0].token_ids) != 1:
            raise ValueError("expected exactly one output token")
        record = dict(
            uid=row["id"],
            role=args.role,
            tp=args.tp,
            native_chunk_tokens=args.native_chunk_tokens,
            status="ok",
            prompt_tokens=len(row["input_ids"]),
            input_ids_sha256=digest(row["input_ids"]),
            output_ids=list(result.outputs[0].token_ids),
            call_seconds=elapsed,
            timing=engine_timing(result, elapsed),
        )
        atomic_write(args.output / (digest(row["id"]) + ".json"), record)
        records.append(record)
        print(json.dumps(record), flush=True)
    groups = defaultdict(list)
    for row in records:
        groups[row["prompt_tokens"]].append(row["call_seconds"])
    atomic_write(
        args.output / "summary.json",
        dict(
            role=args.role,
            tp=args.tp,
            native_chunk_tokens=args.native_chunk_tokens,
            identity=identity,
            prefix_caching=False,
            startup_excluded=True,
            scope=f"native synchronous generate to one returned token; no capture or transfer; {len(warm_ids)}-token runtime warmup",
            warmup=warmup,
            cells=[
                dict(prompt_tokens=n, n=len(values), median_seconds=median(values), values=values)
                for n, values in sorted(groups.items())
            ],
        ),
    )


if __name__ == "__main__":
    main()
