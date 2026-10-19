#!/usr/bin/env python3
"""1018 Mistral study (reports/1018_nonqwen_generic.md §2): the 1013-layout accuracy plot for Ministral-3-3B ->
Mistral-Medium-3.5-128B, and the per-eval table for the report. A thin wrapper: the plot is tools/plot_1013_p1.py
--receiver-pair (same drawing code, readers and clustered bootstrap), the table is tools/receiver_sweep_table.py --wide.

Bars per eval (exactly 3): Ministral-3-3B native (white), the ONE generic map ministral-3B -> mistral-128B @
rc-f6d4a0544319 (KVLingo generic sup1k, green), Mistral-Medium-3.5-128B native (black); an arm without (complete)
results shows "pending", so the script is re-run as results arrive.

Protocol (declared in the plot header):
* thinking off: evaluate-benchmark rows of the BOS variant (``--bos``: cache names ``<b>_abcd_bos`` long QA, ctx split;
  ``<b>_bos`` short QA): raw letters / option text with ``<s>`` prepended, as the Qwen 1013 rows but with BOS; arms
  A / B natives, A->B(ctx)@rc-f6d4a0544319 (long QA) / A->B@rc-f6d4a0544319 (short QA); n <= 200 (A ∩ B rows).
* reasoning on + generation: kvt.reason results, arms A / B / A->B@rc-f6d4a0544319, every arm in Mistral's chat
  template with reasoning_effort none (the 3B has no thinking toggle); "reasoning on" = the bench's own think-then-answer
  instruction under that template; ZebraLogic = ``zebralogic_cot`` (zebralogic's items / ids / gold / order with the
  think benches' instruction).
* n: DevEval 500 and QMSum 274 (every item); every other eval the first 200 items (BAMBOO 84 / LongBench v2 97 = all;
  LongHealth 200). Clusters as in the readers (documents / patients / papers / puzzles / repos / meetings / library
  groups); paired, 10,000 resamples, seed 0.
* scorers: DevEval $KVT_DEVEVAL_SCORER_VERSION (required deveval-score-v2-clean), BigCodeBench --bcb-scorer (required
  kvt.gen_bcb.scorer_key()), MATH-500 kvt.gen_math500.scorer_key(), QMSum judge key-fact recall (qmsum-score-v1).

On the pod (analysis only, no GPU):
    source /root/rs/rs_env.sh
    CUDA_VISIBLE_DEVICES= nice -n 10 python tools/plot_1018_mistral.py [--out plots/1018_mistral_accuracy.png] \\
        [--table-json t.json --table-md t.md] [--bcb-scorer KEY] [--no-validate]
``--table-only`` skips the plot. ``--only quality_d50q10 zebralogic_cot deveval`` restricts plot + table to those evals
(names as in OFF / ON / GEN; the 1018 core-3 plot); ``--header-line TEXT`` (repeat) adds protocol lines to the plot.
Extra arguments after ``--`` go to plot_1013_p1.py unchanged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SRC, RECV = "ministral-3B", "mistral-128B"
PAIR = f"{SRC}-to-{RECV}"
# The winning map (report §2.3-2.4): sup1k with kv_nu 16 and <s>-prefixed stage-1 docs (base.bos), 2xB200; it beat the
# nu 8 map rc-f6d4a0544319 under the pre-registered rule (DevEval +.042*, QuALITY tie). Override with --cfg.
CFG = "rc-fdbb2bdf6ef3"
MAP_NAME = "sup1k ν16+BOS"
CFG_DEFAULT, MAP_NAME_DEFAULT = CFG, MAP_NAME
NAMES = ("Ministral-3-3B", "Mistral-Medium-3.5-128B")
TICK_NAMES = ("3B", "128B")
OFF = ("hellaswag", "piqa", "arc_challenge", "quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k",
       "longhealth_test", "longbench2_28k")
ON = ("zebralogic_cot",)
# The 5 long-QA _think benches are NOT evaluated / plotted for Mistral (user decision 2026-10-18): under reasoning_effort
# none the 3B answers immediately ("Answer: X" first in 72-100% of its outputs), so those cells don't test reasoning.
DROPPED = ("quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think", "longhealth_test_think",
           "longbench2_28k_think")
GEN = ("deveval", "qmsum", "math500", "bcb")
FIRST_N = 200  # thinking on, MATH-500, BigCodeBench: the first 200 items (DevEval / QMSum: every item)
GEN_N = {"math500": FIRST_N, "bcb": FIRST_N}
DEVEVAL_KEY = "deveval-score-v2-clean"
ZEBRA_NOTE = "think-then-answer instruction\n(visible CoT; no thinking toggle in the 3B)"


def _math_key() -> str:
    from plot_1013_p1 import _math_key as mk

    return mk()


def header_lines(bcb_key: str) -> list[str]:
    return [
        "Thinking off: raw letters (long QA; ctx split: the 3B prefills the document, the 128B reads the question) / option "
        "text (short QA) with <s> prepended (Mistral's BOS), as the Qwen 1013 rows but with BOS (evaluate-benchmark --bos); "
        f"n ≤ {FIRST_N}.",
        "ZebraLogic + generation: every arm in Mistral's chat template, reasoning_effort none (the 3B has no thinking "
        "toggle); ZebraLogic = zebralogic_cot (its items + the think-then-answer instruction: visible CoT for every arm). "
        "The long-QA reasoning-on benches are omitted: under reasoning_effort none the 3B answers immediately, so they "
        "would not test reasoning.",
        f"n: DevEval 500, QMSum 274 (every item); every other eval the first {FIRST_N} items (BAMBOO 84, LongBench v2 97: all). "
        f"Scorers: DevEval {DEVEVAL_KEY}; BigCodeBench {bcb_key}; MATH-500 {_math_key()}; QMSum judge key-fact recall "
        "(qmsum-score-v1). 95% CIs: paired cluster bootstrap (documents / repos / meetings / puzzles / library groups).",
    ]


ONLY: tuple[str, ...] = ()  # --only: plot / table just these evals (OFF / ON / GEN names)
EXTRA_HEADER: list[str] = []
# plot_1013_p1's SUPER names of the evals (zebralogic_cot is read in zebralogic's slot via --bench-sub)
_PLOT_NAME = {"zebralogic_cot": "zebralogic"}


def _keep(b: str) -> bool:
    return not ONLY or b in ONLY


def plot_argv(out: str, bcb_key: str, extra: list[str]) -> list[str]:
    argv = ["--receiver-pair", PAIR, "--receiver-cfg", CFG, "--receiver-name", MAP_NAME, "--out", out,
            "--names", *NAMES, "--tick-names", *TICK_NAMES, "--deveval-scorer", DEVEVAL_KEY, "--bcb-scorer", bcb_key,
            "--examples", str(FIRST_N), "--group-note", f"zebralogic_cot={ZEBRA_NOTE}"]
    argv += [x for b in OFF for x in ("--bench-sub", f"{b}={b}_bos")] + ["--bench-sub", "zebralogic=zebralogic_cot"]
    argv += [x for b, n in GEN_N.items() for x in ("--bench-n", f"{b}={n}")]
    argv += [x for b in DROPPED for x in ("--drop-bench", b)]
    argv += [x for b in (*OFF, *ON, *GEN) if not _keep(b) for x in ("--drop-bench", _PLOT_NAME.get(b, b))]
    argv += [x for hl in header_lines(bcb_key) + EXTRA_HEADER for x in ("--header-line", hl)]
    return argv + extra


def table_argv(js: str | None, md: str | None) -> list[str]:
    benches = ([f"off/{b}_bos" for b in OFF if _keep(b)] + [f"on/{b}" for b in ON if _keep(b)]
               + [f"gen/{b}" for b in GEN if _keep(b)])
    argv = ["--source", SRC, "--models", SRC, RECV, "--map", f"{RECV}={CFG}", "--benches", *benches,
            "--examples", str(FIRST_N), "--wide"]
    argv += [x for b, n in GEN_N.items() for x in ("--bench-n", f"{b}={n}")]
    return argv + (["--json", js] if js else []) + (["--md", md] if md else [])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="tools/plot_1018_mistral.py")
    ap.add_argument("--out", default="plots/1018_mistral_accuracy.png")
    ap.add_argument("--cfg", default=None, help=f"map cfg (default {CFG_DEFAULT})")
    ap.add_argument("--map-name", default=None, help=f"map name in labels (default {MAP_NAME_DEFAULT!r})")
    ap.add_argument("--bcb-scorer", default=None, help="required BigCodeBench scorer key (default: plot_1013_p1.BCB_KEY)")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--table-json", default=None, help="also write the per-eval table JSON (receiver_sweep_table)")
    ap.add_argument("--table-md", default=None, help="also write the per-eval table markdown (--wide)")
    ap.add_argument("--table-only", action="store_true", help="only the table (no plot)")
    ap.add_argument("--only", nargs="+", default=None, help="plot / table only these evals (OFF / ON / GEN names)")
    ap.add_argument("--header-line", action="append", default=[], help="an extra protocol line in the plot (repeat)")
    a = ap.parse_args(argv)
    if a.only and set(a.only) - set(OFF + ON + GEN):
        ap.error(f"--only: unknown evals {sorted(set(a.only) - set(OFF + ON + GEN))}")
    globals().update(CFG=a.cfg or CFG_DEFAULT, MAP_NAME=a.map_name or MAP_NAME_DEFAULT, ONLY=tuple(a.only or ()),
                     EXTRA_HEADER=list(a.header_line))
    import os

    import plot_1013_p1 as P

    bcb = a.bcb_scorer or P.BCB_KEY
    if os.environ.get("KVT_DEVEVAL_SCORER_VERSION") != DEVEVAL_KEY:
        print(f"[1018] WARNING: KVT_DEVEVAL_SCORER_VERSION={os.environ.get('KVT_DEVEVAL_SCORER_VERSION')!r}, "
              f"expected {DEVEVAL_KEY!r}")
    rc = 0
    if not a.table_only:
        rc = P.main(plot_argv(a.out, bcb, extra + (["--no-validate"] if a.no_validate else [])))
    if a.table_json or a.table_md or a.table_only:
        try:
            from kvt.gen_bcb import scorer_key

            if scorer_key() != bcb:
                print(f"[1018] WARNING: BigCodeBench scorer key {scorer_key()!r} != {bcb!r} (table reads the current key)")
        except Exception as e:  # noqa: BLE001
            print(f"[1018] BigCodeBench scorer key unavailable ({type(e).__name__}: {e})")
        import receiver_sweep_table as T

        rc = T.main(table_argv(a.table_json, a.table_md)) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
