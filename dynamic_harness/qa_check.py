"""Answer-quality check: selected context vs oracle (gold doc) vs no context.

Uses a small local model (Qwen3-1.7B by default, MPS-friendly) to answer
QuALITY multiple-choice questions by letter, under three context arms:

  oracle    - the gold article only (upper bound for this model)
  selected  - the harness's budgeted selection from the large haystack
  none      - question + options only (floor)

The target model never sees anything outside the selected window, exactly as it
would in the mapped-prefill production path. This isolates whether SELECTION
loses answers; the KV-mapping quality question is already covered by the
existing kvt benchmarks.

Usage:
  python -m dynamic_harness.qa_check --haystack-tokens 1000000 \
      --budget 16000 --questions 40 --out qa.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .chunking import chunk_documents, est_tokens
from .experiment import build_haystack
from .harness import select, select_doc_level

LETTERS = "ABCD"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_prompt(context: str | None, question: str, options: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    ctx = f"Document:\n{context}\n\n" if context else ""
    return (
        f"{ctx}Question: {question}\n{opts}\n\n"
        "Answer with the single letter of the best option.\nAnswer:"
    )


@torch.no_grad()
def answer_letter(model, tok, context: str | None, question: str, options: list[str],
                  device: str, max_length: int = 30000) -> str:
    """Score each option letter at the next position (no sampling noise).

    The context is trimmed to fit; the question/options/answer cue are never cut.
    """
    tail = build_prompt(None, question, options)
    tail_ids = tok(tail, return_tensors="pt").input_ids
    budget = max_length - tail_ids.shape[1] - 8
    if context is not None and budget > 0:
        ctx_ids = tok(f"Document:\n{context}\n\n", return_tensors="pt",
                      truncation=True, max_length=budget).input_ids
        ids = torch.cat([ctx_ids, tail_ids], dim=1).to(device)
    else:
        ids = tail_ids.to(device)
    try:
        out = model(input_ids=ids, logits_to_keep=1)  # avoid materializing seq_len x vocab
    except TypeError:
        out = model(input_ids=ids, num_logits_to_keep=1)
    logits = out.logits[0, -1]
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in LETTERS]
    scores = [logits[i].item() for i in letter_ids]
    return LETTERS[max(range(4), key=lambda i: scores[i])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--haystack-tokens", type=int, default=1_000_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--selector", default="bm25")
    ap.add_argument("--chunk-tokens", type=int, default=400)
    ap.add_argument("--neighbor-expansion", type=int, default=1)
    ap.add_argument("--doc-level", action="store_true")
    ap.add_argument("--max-length", type=int, default=30000,
                    help="hard token cap per forward (MPS is slow past ~8k)")
    ap.add_argument("--include-options", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = pick_device()
    print(f"device={device} model={args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()

    docs, questions = build_haystack(args.haystack_tokens, seed=args.seed)
    chunks = chunk_documents(docs, target_tokens=args.chunk_tokens)
    print(f"haystack: {len(docs)} docs, {len(chunks)} chunks, "
          f"~{sum(est_tokens(t) for _, t in docs):,} est tokens")

    rng = random.Random(args.seed)
    rng.shuffle(questions)
    questions = questions[: args.questions]

    rows = []
    correct = {"oracle": 0, "selected": 0, "none": 0}
    for n, q in enumerate(questions, 1):
        gold_letter = LETTERS[q["gold_label"] - 1]
        query = q["question"] + (" " + " ".join(q["options"]) if args.include_options else "")
        t0 = time.perf_counter()
        res = (select_doc_level(chunks, query, args.budget, selector=args.selector)
               if args.doc_level else
               select(chunks, query, args.budget, selector=args.selector,
                      neighbor_expansion=args.neighbor_expansion, keep_head=0, keep_tail=0))
        sel_s = time.perf_counter() - t0
        selected_text = res.assemble()

        arms = {
            "oracle": q["article"],
            "selected": selected_text,
            "none": None,
        }
        row = {"question": q["question"], "gold": gold_letter, "selector_seconds": sel_s,
               "selected_est_tokens": res.selected_tokens}
        for arm, ctx in arms.items():
            pred = answer_letter(model, tok, ctx, q["question"], q["options"],
                                 device, max_length=args.max_length)
            row[arm] = pred
            correct[arm] += pred == gold_letter
        rows.append(row)
        print(f"[{n}/{len(questions)}] gold={gold_letter} "
              + " ".join(f"{a}={row[a]}{'+' if row[a] == gold_letter else '-'}" for a in arms)
              + f" sel={sel_s:.2f}s tokens={res.selected_tokens}", flush=True)

    n = len(rows)
    summary = {arm: c / n for arm, c in correct.items()}
    print("\naccuracy:", {k: round(v, 3) for k, v in summary.items()})
    if args.out:
        Path(args.out).write_text(json.dumps({
            "model": args.model, "device": device, "budget": args.budget,
            "selector": args.selector, "haystack_tokens": args.haystack_tokens,
            "n": n, "accuracy": summary, "rows": rows,
        }, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
