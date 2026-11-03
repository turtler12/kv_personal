"""End-to-end dynamic prefill on GPU: select -> A prefill -> KV map -> B decode.

Builds a large haystack (QuALITY gold + ContractNLI filler), then for each real
QuALITY question runs letter-scored arms on IDENTICAL questions:

  dyn_mapped    selected window -> A(1.7B) prefill -> trained mapper -> B(8B) scores letters
  dyn_native    selected window -> B prefills natively (selection-only control)
  oracle_b      gold article only -> B native (ceiling)
  none_b        question only -> B native (floor)

Timing per question (CUDA-synced): selector, A prefill, map, B boundary,
and the native-B window prefill it replaces.

Run on a pod with kvenv sourced:
  python -m dynamic_harness.gpu_e2e --haystack-tokens 2000000 --budget 16000 \
      --questions 60 --mapper <path> --out results.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from kvt import arm as arm_mod
from kvt.mapper import load_mapper_artifact
from kvt.modeling import QwenRotaryAdapter
from kvt.registry import load_model

from .chunking import chunk_documents, est_tokens
from .experiment import build_haystack
from .harness import select_doc_level

LETTERS = "ABCD"


def sync() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t0


def build_tail(question: str, options: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return (f"Question: {question}\n{opts}\n\n"
            "Answer with the single letter of the best option.\nAnswer:")


def letter_from_logits(logits: torch.Tensor, letter_ids: list[int]) -> str:
    scores = [logits[0, i].item() for i in letter_ids]
    return LETTERS[max(range(4), key=lambda i: scores[i])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--mapper", required=True, help="mapper safetensors path")
    ap.add_argument("--haystack-tokens", type=int, default=2_000_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--questions", type=int, default=60)
    ap.add_argument("--chunk-tokens", type=int, default=400)
    ap.add_argument("--selector", default="bm25")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-device", default="cuda:0")
    ap.add_argument("--target-device", default="cuda:1")
    ap.add_argument("--native-window", type=int, default=128,
                    help="last-M tokens replayed natively on B (production arm m128)")
    ap.add_argument("--native-sink", type=int, default=1,
                    help="first-N positions replaced by B's own K/V (production arm sink1)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("loading models ...", flush=True)
    a = load_model(args.prefill, device=args.source_device)
    b = load_model(args.decode, device=args.target_device)
    A, B, tok = a.model.eval(), b.model.eval(), b.tokenizer
    artifact_device = args.target_device.split(",")[0]  # sharded receiver: artifact/inputs on the first GPU
    target_input_device = artifact_device
    artifact = load_mapper_artifact(args.mapper, device=artifact_device)
    srope, trope = QwenRotaryAdapter(A), QwenRotaryAdapter(B)
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in LETTERS]

    print(f"building haystack to ~{args.haystack_tokens:,} est tokens ...", flush=True)
    docs, questions = build_haystack(args.haystack_tokens, seed=args.seed)
    total_est = sum(est_tokens(t) for _, t in docs)
    t0 = time.perf_counter()
    chunks = chunk_documents(docs, target_tokens=args.chunk_tokens)
    index_s = time.perf_counter() - t0
    print(f"  {len(docs)} docs ~{total_est:,} est tokens {len(chunks)} chunks ({index_s:.1f}s)", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(questions)
    questions = questions[: args.questions]

    rows = []
    correct = {k: 0 for k in ("dyn_mapped", "dyn_native", "oracle_b", "none_b")}
    for n, q in enumerate(questions, 1):
        gold_letter = LETTERS[q["gold_label"] - 1]
        tail_text = build_tail(q["question"], q["options"])
        query = q["question"] + " " + " ".join(q["options"])

        t0 = time.perf_counter()
        res = select_doc_level(chunks, query, args.budget, selector=args.selector)
        sel_s = time.perf_counter() - t0
        window = res.assemble()

        ctx_ids = tok(f"Document:\n{window}\n\n", return_tensors="pt",
                      add_special_tokens=False).input_ids
        tail_ids = tok(tail_text, return_tensors="pt", add_special_tokens=False).input_ids
        full_ids = torch.cat([ctx_ids, tail_ids], dim=1)
        oracle_ids = torch.cat([
            tok(f"Document:\n{q['article']}\n\n", return_tensors="pt",
                add_special_tokens=False).input_ids, tail_ids], dim=1)

        row = {"question": q["question"], "gold": gold_letter,
               "window_tokens": int(ctx_ids.shape[1]), "selector_seconds": sel_s}

        with torch.inference_mode():
            # --- dyn_mapped (production arm): A prefills window minus replay, mapper converts,
            #     B replays the last --native-window tokens and takes B's own sink K/V.
            ids_a = ctx_ids.to(args.source_device)
            replay = min(args.native_window, int(ctx_ids.shape[1]) - 1)
            split = int(ctx_ids.shape[1]) - replay

            def a_prefill():
                try:
                    return arm_mod.native_prefix_cache(A, ids_a[:, :split], cache_only=True)
                except TypeError:  # older kvt without cache_only
                    return arm_mod.native_prefix_cache(A, ids_a[:, :split])
            a_cache, t_prefill_a = timed(a_prefill)
            mapped, t_map = timed(
                lambda: arm_mod.bridge_cache(A, B, artifact, a_cache, bridge="mapped",
                                             source_rope=srope, target_rope=trope))

            ids_b_ctx = ctx_ids.to(target_input_device)

            def apply_sink(cache):
                if args.native_sink <= 0:
                    return cache
                if hasattr(arm_mod, "with_native_sink"):
                    return arm_mod.with_native_sink(B, cache, ids_b_ctx, args.native_sink)
                native = arm_mod.native_prefix_cache(B, ids_b_ctx[:, : args.native_sink])
                if hasattr(arm_mod, "splice_native_sink"):
                    return arm_mod.splice_native_sink(native, cache, args.native_sink)
                s = args.native_sink  # manual splice (exact by causality for positions [0, s))
                return tuple(
                    (torch.cat([nk.to(bk.device, bk.dtype), bk[:, :, s:]], dim=2),
                     torch.cat([nv.to(bv.device, bv.dtype), bv[:, :, s:]], dim=2))
                    for (nk, nv), (bk, bv) in zip(native, cache))

            def finish():
                cache = apply_sink(mapped)
                if replay > 0:
                    cache = arm_mod.run_on_prefix(B, ids_b_ctx[:, split:], cache).cache
                return arm_mod.run_on_prefix(B, tail_ids.to(target_input_device), cache)
            out, t_tail = timed(finish)
            row["dyn_mapped"] = letter_from_logits(out.logits, letter_ids)
            row["t_prefill_a"], row["t_map"], row["t_tail"] = t_prefill_a, t_map, t_tail
            del a_cache, mapped, out

            # --- dyn_native: B prefills the same window itself (what the mapper replaces)
            ids_b = full_ids.to(target_input_device)
            outn, t_prefill_b = timed(lambda: arm_mod.run_native(B, ids_b))
            row["dyn_native"] = letter_from_logits(outn.logits, letter_ids)
            row["t_prefill_b_window"] = t_prefill_b
            del outn

            # --- oracle / floor
            outo = arm_mod.run_native(B, oracle_ids.to(target_input_device))
            row["oracle_b"] = letter_from_logits(outo.logits, letter_ids)
            del outo
            outf = arm_mod.run_native(B, tail_ids.to(target_input_device))
            row["none_b"] = letter_from_logits(outf.logits, letter_ids)
            del outf
        torch.cuda.empty_cache()

        for k in correct:
            correct[k] += row[k] == gold_letter
        rows.append(row)
        dyn_ttft = sel_s + t_prefill_a + t_map + t_tail
        nat_ttft = t_prefill_b
        print(f"[{n}/{len(questions)}] gold={gold_letter} "
              + " ".join(f"{k}={row[k]}{'+' if row[k] == gold_letter else '-'}" for k in correct)
              + f" win={row['window_tokens']} dynTTFT={dyn_ttft:.2f}s natTTFT={nat_ttft:.2f}s",
              flush=True)

    nq = len(rows)
    acc = {k: c / nq for k, c in correct.items()}
    mean = lambda key: sum(r[key] for r in rows) / nq
    timing = {
        "selector_s": mean("selector_seconds"),
        "a_prefill_s": mean("t_prefill_a"),
        "map_s": mean("t_map"),
        "b_tail_s": mean("t_tail"),
        "b_window_prefill_s": mean("t_prefill_b_window"),
    }
    timing["dyn_ttft_s"] = (timing["selector_s"] + timing["a_prefill_s"]
                            + timing["map_s"] + timing["b_tail_s"])
    print("\naccuracy:", {k: round(v, 3) for k, v in acc.items()})
    print("timing:", {k: round(v, 3) for k, v in timing.items()})
    if args.out:
        Path(args.out).write_text(json.dumps({
            "prefill": args.prefill, "decode": args.decode, "mapper": args.mapper,
            "native_window": args.native_window, "native_sink": args.native_sink,
            "haystack_est_tokens": total_est, "budget": args.budget,
            "selector": args.selector, "n": nq, "index_seconds": index_s,
            "accuracy": acc, "timing_mean": timing, "rows": rows,
        }, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
