"""Multi-dataset GPU benchmark for the dynamic prefill harness (n=100 per benchmark).

For each canonical long-QA benchmark (QuALITY, ContractNLI, LongHealth, ...),
takes the byte-exact kvt lettered rows, buries every benchmark document in ONE
shared multi-million-token haystack (all benchmarks' docs + ContractNLI taskdata
filler), then answers each question under four arms on identical tails:

  dyn_mapped  selected window -> A prefill -> trained mapper (+sink1+m128) -> B
  dyn_native  B prefills the same selected window (selection-only control)
  oracle_b    the benchmark's own context -> B native (per-benchmark ceiling)
  none_b      tail only (floor)

Also reports gold-document token recall per benchmark.

  python -m dynamic_harness.gpu_multibench --mapper <path> \
      --benchmarks quality_d50q10 contractnli_d50q10 longhealth_test \
      --examples 100 --budget 16000 --haystack-tokens 5000000 --out out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from kvt import arm as arm_mod
from kvt.benchmarks.spec import BENCHMARKS, load_benchmark_rows, with_letter_options
from kvt.mapper import load_mapper_artifact
from kvt.modeling import QwenRotaryAdapter
from kvt.registry import load_model

from .chunking import Chunk, chunk_documents, est_tokens
from .harness import select_doc_level

LETTERS = "ABCDEFGHIJ"


def sync() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t0


def doc_id_for(bench: str, context: str) -> str:
    return f"{bench}-{hashlib.sha256(context.encode()).hexdigest()[:12]}"


def load_filler() -> list[tuple[str, str]]:
    import os

    taskdata = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "kvt-raw/taskdata"
    data = json.loads((taskdata / "contractnli-v1.json").read_text())
    return [(f"filler-{d['doc_id']}", d["context"]) for d in data["docs"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--benchmarks", nargs="+",
                    default=["quality_d50q10", "contractnli_d50q10", "longhealth_test"])
    ap.add_argument("--examples", type=int, default=100)
    ap.add_argument("--haystack-tokens", type=int, default=5_000_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--chunk-tokens", type=int, default=400)
    ap.add_argument("--selector", default="bm25")
    ap.add_argument("--native-window", type=int, default=128)
    ap.add_argument("--native-sink", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-device", default="cuda:0")
    ap.add_argument("--target-device", default="cuda:1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # ---- benchmark rows (byte-exact kvt lettered prompts)
    bench_rows: dict[str, list] = {}
    for name in args.benchmarks:
        spec = with_letter_options(BENCHMARKS[name])
        rows = load_benchmark_rows(spec, examples=args.examples)
        rows = [r for r in rows if r.context and r.tail]
        bench_rows[name] = rows
        print(f"{name}: {len(rows)} rows, {len({r.context for r in rows})} docs", flush=True)

    # ---- one shared haystack: every benchmark doc + filler, shuffled
    docs: dict[str, str] = {}
    for name, rows in bench_rows.items():
        for r in rows:
            docs.setdefault(doc_id_for(name, r.context), r.context)
    hay = list(docs.items())
    used = sum(est_tokens(t) for _, t in hay)
    filler = load_filler()
    rng = random.Random(args.seed)
    rng.shuffle(filler)
    cycle = fi = 0
    while used < args.haystack_tokens:
        if fi >= len(filler):
            fi, cycle = 0, cycle + 1
        bid, text = filler[fi]
        fi += 1
        hay.append((f"{bid}-r{cycle}", text))
        used += est_tokens(text)
    rng.shuffle(hay)
    t0 = time.perf_counter()
    chunks = chunk_documents(hay, target_tokens=args.chunk_tokens)
    index_s = time.perf_counter() - t0
    doc_tokens: dict[str, int] = defaultdict(int)
    for c in chunks:
        doc_tokens[c.doc_id] += c.est_tokens
    print(f"haystack: {len(hay)} docs ~{used:,} est tokens, {len(chunks)} chunks ({index_s:.1f}s)",
          flush=True)

    # ---- models
    print("loading models ...", flush=True)
    a = load_model(args.prefill, device=args.source_device)
    b = load_model(args.decode, device=args.target_device)
    A, B, tok = a.model.eval(), b.model.eval(), b.tokenizer
    tid = args.target_device.split(",")[0]
    artifact = load_mapper_artifact(args.mapper, device=tid)
    srope, trope = QwenRotaryAdapter(A), QwenRotaryAdapter(B)

    def letter_ids_for(k: int) -> list[int]:
        return [tok.encode(" " + LETTERS[i], add_special_tokens=False)[-1] for i in range(k)]

    def pick(logits: torch.Tensor, k: int) -> int:
        ids = letter_ids_for(k)
        scores = [logits[0, i].item() for i in ids]
        return max(range(k), key=lambda i: scores[i])

    results: dict = {
        "prefill": args.prefill, "decode": args.decode, "mapper": args.mapper,
        "haystack_est_tokens": used, "budget": args.budget, "selector": args.selector,
        "native_window": args.native_window, "native_sink": args.native_sink,
        "index_seconds": index_s, "benchmarks": {},
    }

    for name, rows in bench_rows.items():
        correct = {k: 0 for k in ("dyn_mapped", "dyn_native", "oracle_b", "none_b")}
        recalls: list[float] = []
        out_rows = []
        t_bench = time.perf_counter()
        for i, r in enumerate(rows, 1):
            gold_doc = doc_id_for(name, r.context)
            nopt = len(r.choices)

            t0 = time.perf_counter()
            sel = select_doc_level(chunks, r.tail, args.budget, selector=args.selector)
            sel_s = time.perf_counter() - t0
            got = sum(c.est_tokens for c in sel.selected if c.doc_id == gold_doc)
            recall = got / max(1, doc_tokens[gold_doc])
            recalls.append(recall)
            window = sel.assemble()

            ctx_ids = tok(window + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids
            tail_ids = tok(r.tail, return_tensors="pt", add_special_tokens=False).input_ids
            row = {"id": r.exact_id, "gold": r.label, "recall": recall,
                   "window_tokens": int(ctx_ids.shape[1]), "selector_seconds": sel_s}

            with torch.inference_mode():
                replay = min(args.native_window, int(ctx_ids.shape[1]) - 1)
                split = int(ctx_ids.shape[1]) - replay
                ids_a = ctx_ids.to(args.source_device)

                def a_prefill():
                    try:
                        return arm_mod.native_prefix_cache(A, ids_a[:, :split], cache_only=True)
                    except TypeError:
                        return arm_mod.native_prefix_cache(A, ids_a[:, :split])
                a_cache, t_pa = timed(a_prefill)
                mapped, t_map = timed(
                    lambda: arm_mod.bridge_cache(A, B, artifact, a_cache, bridge="mapped",
                                                 source_rope=srope, target_rope=trope))
                ids_b_ctx = ctx_ids.to(tid)

                def apply_sink(cache):
                    if args.native_sink <= 0:
                        return cache
                    if hasattr(arm_mod, "with_native_sink"):
                        return arm_mod.with_native_sink(B, cache, ids_b_ctx, args.native_sink)
                    native = arm_mod.native_prefix_cache(B, ids_b_ctx[:, : args.native_sink])
                    if hasattr(arm_mod, "splice_native_sink"):
                        return arm_mod.splice_native_sink(native, cache, args.native_sink)
                    s = args.native_sink
                    return tuple(
                        (torch.cat([nk.to(bk.device, bk.dtype), bk[:, :, s:]], dim=2),
                         torch.cat([nv.to(bv.device, bv.dtype), bv[:, :, s:]], dim=2))
                        for (nk, nv), (bk, bv) in zip(native, cache))

                def finish():
                    cache = apply_sink(mapped)
                    if replay > 0:
                        cache = arm_mod.run_on_prefix(B, ids_b_ctx[:, split:], cache).cache
                    return arm_mod.run_on_prefix(B, tail_ids.to(tid), cache)
                out, t_tail = timed(finish)
                row["dyn_mapped"] = pick(out.logits, nopt)
                row["t_prefill_a"], row["t_map"], row["t_tail"] = t_pa, t_map, t_tail
                del a_cache, mapped, out

                full_ids = torch.cat([ctx_ids, tail_ids], dim=1).to(tid)
                outn, t_pb = timed(lambda: arm_mod.run_native(B, full_ids))
                row["dyn_native"] = pick(outn.logits, nopt)
                row["t_prefill_b_window"] = t_pb
                del outn

                oracle_ids = tok(r.prompt, return_tensors="pt", add_special_tokens=False).input_ids
                outo = arm_mod.run_native(B, oracle_ids.to(tid))
                row["oracle_b"] = pick(outo.logits, nopt)
                del outo
                outf = arm_mod.run_native(B, tail_ids.to(tid))
                row["none_b"] = pick(outf.logits, nopt)
                del outf
            torch.cuda.empty_cache()

            for k in correct:
                correct[k] += row[k] == r.label
            out_rows.append(row)
            if i % 10 == 0 or i == len(rows):
                print(f"[{name} {i}/{len(rows)}] " +
                      " ".join(f"{k}={correct[k]/i:.3f}" for k in correct) +
                      f" recall={sum(recalls)/len(recalls):.3f}", flush=True)

        n = len(out_rows)
        mean = lambda key: sum(r[key] for r in out_rows) / n
        results["benchmarks"][name] = {
            "n": n,
            "accuracy": {k: c / n for k, c in correct.items()},
            "mean_gold_recall": sum(recalls) / n,
            "timing_mean": {
                "selector_s": mean("selector_seconds"), "a_prefill_s": mean("t_prefill_a"),
                "map_s": mean("t_map"), "b_tail_s": mean("t_tail"),
                "b_window_prefill_s": mean("t_prefill_b_window"),
            },
            "bench_seconds": time.perf_counter() - t_bench,
            "rows": out_rows,
        }
        acc = results["benchmarks"][name]["accuracy"]
        print(f"== {name}: " + " ".join(f"{k}={v:.3f}" for k, v in acc.items()) +
              f" recall={sum(recalls)/n:.3f}", flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
