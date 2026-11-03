"""Retrieval-recall experiment for the dynamic prefill harness.

Haystack: unique QuALITY validation articles (gold docs) concatenated with
ContractNLI documents (filler) up to --haystack-tokens (repeat filler with
fresh doc ids if needed, up to 5M+ estimated tokens).

Questions: real QuALITY validation questions whose article is in the haystack.

Primary metric per (selector, budget): gold-document token recall - the
fraction of the gold article's tokens present in the selected set - plus the
rate of questions whose gold doc has >=50% coverage ("retrievable"), retained
fraction, and selector latency.

Usage:
  python -m dynamic_harness.experiment --haystack-tokens 2000000 \
      --budgets 8000 16000 32000 --selectors bm25 hybrid random positional \
      --questions 100 --out results.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from .chunking import chunk_documents, est_tokens
from .harness import select, select_doc_level
from .selectors import SELECTORS

HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
TASKDATA = HF_HOME / "kvt-raw/taskdata"


def load_quality_questions() -> list[dict]:
    import pandas as pd

    pattern = str(HF_HOME / "hub/datasets--tasksource--QuALITY/snapshots/*/data/validation-*.parquet")
    df = pd.read_parquet(glob.glob(pattern)[0])
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "article_id": str(r["article_id"]),
            "article": r["article"],
            "question": r["question"],
            "options": list(r["options"]),
            "gold_label": int(r["gold_label"]),
        })
    return rows


def load_contractnli_docs() -> list[tuple[str, str]]:
    data = json.loads((TASKDATA / "contractnli-v1.json").read_text())
    return [(d["doc_id"], d["context"]) for d in data["docs"]]


def build_haystack(target_tokens: int, seed: int = 0) -> tuple[list[tuple[str, str]], list[dict]]:
    """Return (docs, questions). Gold articles are spread throughout the filler."""
    rng = random.Random(seed)
    questions = load_quality_questions()

    articles: dict[str, str] = {}
    for q in questions:
        articles.setdefault("quality-" + q["article_id"], q["article"])

    filler = load_contractnli_docs()
    rng.shuffle(filler)

    docs: list[tuple[str, str]] = []
    used = 0
    gold_items = list(articles.items())
    rng.shuffle(gold_items)
    gold_iter = iter(gold_items)
    filler_cycle = 0
    fi = 0
    exhausted_gold = False
    while used < target_tokens:
        # interleave: ~1 gold article per 4 filler docs
        if not exhausted_gold and len(docs) % 5 == 4:
            try:
                doc_id, text = next(gold_iter)
            except StopIteration:
                exhausted_gold = True
                continue
        else:
            if fi >= len(filler):
                fi = 0
                filler_cycle += 1
            base_id, text = filler[fi]
            doc_id = f"{base_id}-r{filler_cycle}"
            fi += 1
        docs.append((doc_id, text))
        used += est_tokens(text)

    present = {d for d, _ in docs}
    kept_questions = [q for q in questions if ("quality-" + q["article_id"]) in present]
    return docs, kept_questions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--haystack-tokens", type=int, default=2_000_000)
    ap.add_argument("--budgets", type=int, nargs="+", default=[8_000, 16_000, 32_000])
    ap.add_argument("--selectors", nargs="+", default=["bm25", "hybrid", "tfidf", "random", "positional"],
                    choices=sorted(SELECTORS))
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--chunk-tokens", type=int, default=400)
    ap.add_argument("--neighbor-expansion", type=int, default=1)
    ap.add_argument("--doc-level", action="store_true",
                    help="two-stage doc-level selection (rank docs by top-k chunk scores)")
    ap.add_argument("--include-options", action="store_true",
                    help="append the answer options to the retrieval query")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(f"building haystack to ~{args.haystack_tokens:,} est tokens ...", flush=True)
    docs, questions = build_haystack(args.haystack_tokens, seed=args.seed)
    total_est = sum(est_tokens(t) for _, t in docs)
    print(f"  {len(docs)} docs, ~{total_est:,} est tokens, {len(questions)} candidate questions")

    t0 = time.perf_counter()
    chunks = chunk_documents(docs, target_tokens=args.chunk_tokens)
    chunk_seconds = time.perf_counter() - t0
    doc_tokens: dict[str, int] = defaultdict(int)
    for c in chunks:
        doc_tokens[c.doc_id] += c.est_tokens
    print(f"  {len(chunks)} chunks in {chunk_seconds:.1f}s")

    rng = random.Random(args.seed)
    rng.shuffle(questions)
    questions = questions[: args.questions]

    results: dict = {
        "haystack_est_tokens": total_est,
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "chunk_tokens": args.chunk_tokens,
        "chunk_seconds": chunk_seconds,
        "n_questions": len(questions),
        "neighbor_expansion": args.neighbor_expansion,
        "include_options": args.include_options,
        "seed": args.seed,
        "arms": [],
    }

    for selector in args.selectors:
        for budget in args.budgets:
            recalls: list[float] = []
            retrievable = 0
            sel_secs: list[float] = []
            retained: list[float] = []
            for q in questions:
                gold = "quality-" + q["article_id"]
                query = q["question"]
                if args.include_options:
                    query += " " + " ".join(q["options"])
                res = (select_doc_level(chunks, query, budget, selector=selector)
                       if args.doc_level else
                       select(chunks, query, budget, selector=selector,
                              neighbor_expansion=args.neighbor_expansion,
                              keep_head=0, keep_tail=0))
                got = sum(c.est_tokens for c in res.selected if c.doc_id == gold)
                recall = got / max(1, doc_tokens[gold])
                recalls.append(recall)
                retrievable += recall >= 0.5
                sel_secs.append(res.selector_seconds)
                retained.append(res.retained_fraction)
            arm = {
                "selector": selector + ("+doc" if args.doc_level else ""),
                "budget_tokens": budget,
                "mean_gold_token_recall": sum(recalls) / len(recalls),
                "retrievable_at_50pct": retrievable / len(recalls),
                "mean_selector_seconds": sum(sel_secs) / len(sel_secs),
                "mean_retained_fraction": sum(retained) / len(retained),
            }
            results["arms"].append(arm)
            print(f"{selector:>10} @ {budget:>7,}: recall={arm['mean_gold_token_recall']:.3f} "
                  f"retrievable@50%={arm['retrievable_at_50pct']:.2f} "
                  f"sel={arm['mean_selector_seconds']:.2f}s "
                  f"retained={arm['mean_retained_fraction']:.4f}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
