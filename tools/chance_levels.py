#!/usr/bin/env python3
"""Pure-guessing ("chance") accuracy of each benchmark, computed from the ACTUAL eval items -- nothing hardcoded.

chance = mean over the scored questions of 1 / (number of answer options of that question), i.e. the expected
accuracy of picking uniformly at random among each question's own options (questions may differ: ZebraLogic has
3-6 options, ARC 3-5). Thinking off: the benchmark rows exactly as scored (`--option-format letters` for long QA,
option text for short QA; `len(row.choices)`). Thinking on: the reasoning items in their scored order, options =
the lettered option lines ("A. ...") of each question. Benchmarks without options (exact numeric answers) -> None.
`n` restricts to the first n scored questions (the prefix a screen run covers).

    python tools/chance_levels.py [bench ...] [--n N]          # table: chance, n, option-count histogram
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SHORT = ("hellaswag", "piqa", "arc_challenge", "arc_easy")
EVAL_ROWS = 500  # thinking-off evals score --examples 500 (every long-QA set is smaller; short QA = first 500)
EVAL_N = {"zebralogic": 200, "zebralogic_cot": 200}  # eval sets smaller than what the loader returns (ZebraLogic: first 200 of 474)
OPTION_LINE = re.compile(r"^\s*([A-J])\.\s", re.M)


@lru_cache(maxsize=None)
def option_counts(bench: str) -> tuple[int, ...] | None:
    """Number of answer options per scored question, in scored order (None: no options, e.g. numeric answers)."""
    import importlib

    R = importlib.import_module("kvt.reason")
    importlib.import_module("kvt.reason_benches")
    if bench in R.REASON_BENCHES:  # thinking on
        counts = []
        for it in R.REASON_BENCHES[bench].load():
            letters = OPTION_LINE.findall(it.question)
            counts.append(len(dict.fromkeys(letters)))
        counts = counts[: EVAL_N.get(bench, len(counts))]
        return tuple(counts) if counts and all(counts) else None
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    spec = get_specs([bench])[0]
    if bench not in SHORT:
        spec = with_letter_options(spec)
    return tuple(len(r.choices) for r in load_benchmark_rows(spec, examples=EVAL_ROWS))


NO_CHANCE = ("deveval", "qmsum")  # 1014 generation benchmarks: free text (the option-line regex would run on code)


def chance(bench: str, n: int | None = None) -> float | None:
    if bench in NO_CHANCE:
        return None
    counts = option_counts(bench)
    if not counts:
        return None
    sel = counts[:n] if n else counts
    return sum(1.0 / k for k in sel) / len(sel)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/chance_levels.py")
    ap.add_argument("benches", nargs="*", default=[
        "hellaswag", "piqa", "arc_challenge", "zebralogic", "quality_d50q10", "contractnli_d50q10",
        "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k", "quality_d50q10_think",
        "contractnli_d50q10_think", "bamboo_paperqa_16k_think", "longhealth_test_think", "longbench2_28k_think"])
    ap.add_argument("--n", type=int, default=None, help="first n scored questions only")
    a = ap.parse_args(argv)
    print(f"{'benchmark':28s} {'chance':>7s} {'n':>5s}  options per question")
    for b in a.benches:
        counts = option_counts(b)
        if not counts:
            print(f"{b:28s} {'—':>7s}        (no answer options)")
            continue
        sel = counts[: a.n] if a.n else counts
        hist = ", ".join(f"{k} opts: {c}" for k, c in sorted(Counter(sel).items()))
        print(f"{b:28s} {chance(b, a.n):7.3f} {len(sel):5d}  {hist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
