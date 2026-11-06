"""Validate the production DynamicPrefill build.

Part 1 (recall, fast): bm25 vs embed vs bm25+embed on the two measured failure
cases and one healthy case - ContractNLI (lexical failure .00), LongBench2
(partial-doc), QuALITY (healthy .87) - same shared-haystack protocol as
gpu_multibench.

Part 2 (live, n per benchmark): DynamicPrefill sessions answering real
letter-scored questions end to end with confidence routing; reports accuracy,
route distribution, and TTFT per route.

  python -m dynamic_harness.validate_production --part recall
  python -m dynamic_harness.validate_production --part live --questions 25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from .chunking import chunk_documents, est_tokens
from .gpu_multibench import doc_id_for, load_filler
from .harness import select_doc_level

LETTERS = "ABCDEFGHIJ"


def build_shared_haystack(benchmarks: list[str], examples: int, target_tokens: int, seed: int):
    from kvt.benchmarks.spec import BENCHMARKS, load_benchmark_rows, with_letter_options

    bench_rows = {}
    for name in benchmarks:
        rows = load_benchmark_rows(with_letter_options(BENCHMARKS[name]), examples=examples)
        bench_rows[name] = [r for r in rows if r.context and r.tail]
    docs: dict[str, str] = {}
    for name, rows in bench_rows.items():
        for r in rows:
            docs.setdefault(doc_id_for(name, r.context), r.context)
    hay = list(docs.items())
    used = sum(est_tokens(t) for _, t in hay)
    filler = load_filler()
    rng = random.Random(seed)
    rng.shuffle(filler)
    fi = cycle = 0
    while used < target_tokens:
        if fi >= len(filler):
            fi, cycle = 0, cycle + 1
        bid, text = filler[fi]
        fi += 1
        hay.append((f"{bid}-r{cycle}", text))
        used += est_tokens(text)
    rng.shuffle(hay)
    return bench_rows, hay, used


def part_recall(args) -> None:
    from . import embed_sel

    embed_sel.load(device=args.device)
    bench_rows, hay, used = build_shared_haystack(
        args.benchmarks, args.examples, args.haystack_tokens, args.seed)
    chunks = chunk_documents(hay, target_tokens=400)
    doc_tokens = defaultdict(int)
    for c in chunks:
        doc_tokens[c.doc_id] += c.est_tokens
    print(f"haystack ~{used:,} est tokens, {len(chunks)} chunks", flush=True)

    results = {}
    for name, rows in bench_rows.items():
        for selector in args.selectors:
            recalls = []
            t0 = time.perf_counter()
            for r in rows:
                gold = doc_id_for(name, r.context)
                sel = select_doc_level(chunks, r.tail, args.budget, selector=selector)
                got = sum(c.est_tokens for c in sel.selected if c.doc_id == gold)
                recalls.append(got / max(1, doc_tokens[gold]))
            mean_r = sum(recalls) / len(recalls)
            per_q = (time.perf_counter() - t0) / len(rows)
            results[f"{name}/{selector}"] = {"recall": mean_r, "per_q_s": per_q}
            print(f"{name:>22} {selector:>11}: recall={mean_r:.3f} ({per_q*1000:.0f}ms/q)",
                  flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print("wrote", args.out)


def part_live(args) -> None:
    import torch

    from .dynamic_prefill import DynamicPrefill

    bench_rows, hay, used = build_shared_haystack(
        args.benchmarks, args.examples, args.haystack_tokens, args.seed)
    dp = DynamicPrefill(prefill=args.prefill, decode=args.decode, mapper=args.mapper,
                        source_device=args.device, target_device=args.target_device,
                        selector=args.selector)
    session = dp.open_docs(hay)

    out_all = {}
    for name, rows in bench_rows.items():
        rows = rows[: args.questions]
        stats = {"n": 0, "correct": 0, "routes": defaultdict(int), "ttft": []}
        for i, r in enumerate(rows, 1):
            # letter-scored: ask with the lettered options as hints, score first letter
            res = session.ask(r.tail.rstrip().removesuffix("Answer:").strip(),
                              hints=[], max_new_tokens=4)
            pred = next((ch for ch in res.text if ch in LETTERS[: len(r.choices)]), "?")
            gold = LETTERS[r.label]
            ok = pred == gold
            stats["n"] += 1
            stats["correct"] += ok
            stats["routes"][res.route] += 1
            ttft = sum(v for k, v in res.timing.items() if k != "decode_s")
            stats["ttft"].append(ttft)
            print(f"[{name} {i}/{len(rows)}] route={res.route} conf={res.selection['confidence']} "
                  f"pred={pred}{'+' if ok else '-'} gold={gold} ttft={ttft:.2f}s", flush=True)
        out_all[name] = {"accuracy": stats["correct"] / stats["n"],
                         "routes": dict(stats["routes"]),
                         "mean_ttft_s": sum(stats["ttft"]) / len(stats["ttft"]),
                         "n": stats["n"]}
        print(f"== {name}: {json.dumps(out_all[name])}", flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(out_all, indent=2))
    if args.out:
        print("wrote", args.out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["recall", "live"], required=True)
    ap.add_argument("--benchmarks", nargs="+",
                    default=["quality_d50q10", "contractnli_d50q10", "longbench2_28k"])
    ap.add_argument("--selectors", nargs="+", default=["bm25", "embed", "bm25+embed"])
    ap.add_argument("--examples", type=int, default=50)
    ap.add_argument("--questions", type=int, default=25)
    ap.add_argument("--haystack-tokens", type=int, default=2_000_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target-device", default="cuda:1")
    ap.add_argument("--prefill", default="q25-3B")
    ap.add_argument("--decode", default="q25-72B")
    ap.add_argument("--mapper", default=None)
    ap.add_argument("--selector", default="bm25+embed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.part == "recall":
        part_recall(args)
    else:
        part_live(args)


if __name__ == "__main__":
    main()
