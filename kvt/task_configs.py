"""Typed run configs of the 1013 sweep (instructions/1013_sweep.md §3): the three GENERIC mappers (§3.1) and the
task-specific mappers (§3.2). Every field is pinned here; ``python -m kvt.task_configs generic|task <bench> ...``
writes them as JSON (``sweeps/1013_*.json``) and prints slug + run hash.

Generic (pair-independent; the pair is given at ``kvt learn --prefill A --decode B``):

* stage 1, identical docs for all three methods: 200 FineWeb-Edu docs reaching 32,768 tokens (primary window rows
  [0, 160k) then the long-doc pool rows [250k, 2.25M)), 32 selection docs, stride 16;
* stage 2 (HeteroFold, KVLingo): FineWeb docs reaching 1,024 tokens in key order, held-out block (100) first then up
  to 1,280 training docs, base docs NOT excluded (``doc_overlap="allow"``); early stopping by the end-to-end
  held-out continuation KL (128 tokens) every 40 training docs, patience 4, min_delta 0, cap 1,280 docs (one pass),
  constant lr after a 5% warmup.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .runconfig import BaseFit, CalibStage, DistillStage, RunConfig

GENERIC_BASE = BaseFit(corpus="fineweb", n_train=200, n_select=32, context_len=32768, stride=16, draw_len=0,
                       scan_limit=160000, extra_pool="rows250k-2250k", reseed=0, chat_wrap=False, dedupe=False)

# Stage 2, shared by HeteroFold and KVLingo (sweep §3.1 table)
N_TRAIN2, N_HELDOUT2, L2, ES_EVERY_DOCS, ES_PATIENCE, CONT = 1280, 100, 1024, 40, 4, 128

GENERIC_CALIB = CalibStage(
    n_train=N_TRAIN2, n_heldout=N_HELDOUT2, context_len=L2, epochs=1, rank=16, tail_window=64, lr=3e-4,
    weight_decay=1e-4, grad_clip=1.0, init_std=0.02, key_kl_weight=1.0, key_out_weight=1.0, value_eps=1e-6,
    max_train_docs=None, stopping="early_stop", es_patience=ES_PATIENCE, es_min_delta=0.0,
    es_eval_every=ES_EVERY_DOCS,  # batch 1: one per-layer step = one doc
    es_continuation=CONT, doc_overlap="allow", warmup_frac=0.05)

GENERIC_DISTILL = DistillStage(
    n_train=N_TRAIN2, n_heldout=N_HELDOUT2, context_len=L2, draw_len=0, steps=160, rank=16, continuation=CONT,
    eff_batch=8, lr=3e-4, weight_decay=0.0, warmup_frac=0.05, grad_clip=1.0, init_std=0.02,
    eval_every=ES_EVERY_DOCS // 8,  # 5 steps x eff_batch 8 = 40 docs
    train_means=False, teacher_topk=None, loss_kl=1.0, loss_attn_out=0.0, loss_attn_map=0.0, loss_hidden=0.0,
    loss_every=1, max_train_docs=None, lr_schedule="constant", stopping="early_stop", es_patience=ES_PATIENCE,
    es_min_delta=0.0, doc_overlap="allow")


def generic_configs() -> dict[str, RunConfig]:
    """{"ridge" | "heterofold" | "kvlingo": RunConfig} of sweep §3.1."""
    return {
        # closed form: seed None (no effect; the canonical unseeded slot)
        "ridge": RunConfig(method="ridge", base=GENERIC_BASE, learned=None, ridge_lambda=0.01, k_candidates=(1, 2, 4),
                           kv_nu=None, kv_center_ridge=None, store_tag=None, seed=None),
        "heterofold": RunConfig(method="heterofold", base=GENERIC_BASE, learned=GENERIC_CALIB, ridge_lambda=0.01,
                                k_candidates=(1, 2, 4), kv_nu=None, kv_center_ridge=None, store_tag=None, seed=0),
        "kvlingo": RunConfig(method="ridge_distill", base=GENERIC_BASE, learned=GENERIC_DISTILL, ridge_lambda=0.01,
                             k_candidates=(1, 2, 4), kv_nu=2, kv_center_ridge=False, store_tag=None, seed=0),
    }


def write(rc: RunConfig, path: Path) -> None:
    d = rc.to_dict()
    again = RunConfig.from_dict(json.loads(json.dumps(d)))  # refuses a record that does not rebuild
    if (again.run_hash(), again.calib_key(), again.slug(), again.learned, again.base, again.seed, again.tag()) != (
            rc.run_hash(), rc.calib_key(), rc.slug(), rc.learned, rc.base, rc.seed, rc.tag()):
        raise RuntimeError(f"{path}: RunConfig.from_dict does not round-trip")
    path.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(f"{path}\trc-{rc.run_hash()}\tcalib_key {rc.calib_key()}\t{rc.slug()}")


# ----------------------------------------------------------------------------------------------- queue lines
REPO = "/opt/kv_cache"                       # pod checkout
PY = "/opt/kv-venv/bin/python"
PRE = f"cd {REPO}; export HF_DATASETS_OFFLINE=1; {PY}"
OFF_SHORT = ("hellaswag", "piqa", "arc_challenge")                       # option-text continuation, 500 rows
OFF_LONG = ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")
ON_BENCHES = ("zebralogic", "quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think",
              "longhealth_test_think", "longbench2_28k_think")
# host-RAM budgets (GB) per fit (tools/qmulti.py mem=): stage-1 statistics + HeteroFold calibration captures
# (1,380 docs x 1,024 tokens: ~11.6 GB per target layer -> layer groups within 75% of mem) / KVLingo teacher memo
FIT_MEM = {"ridge": 40, "heterofold": 300, "ridge_distill": 80}


def generic_jobs(pairs: list[str], *, on_examples: int = 100, timeout_fit: int = 28800,
                 timeout_eval: int = 21600) -> list[str]:
    """tools/qmulti.py lines: capture warm (A, B), the three fits, thinking-off evals (all rows) and thinking-on evals
    (first ``on_examples`` items, then the out-of-budget retry) for every pair. Job ids ``rc-<hash>__<kind>__<pair>``
    (an eval waits for ``rc-<hash>__fit__<pair>``). GPU = the worker's (CUDA_VISIBLE_DEVICES pinned -> cuda:0)."""
    rcs = generic_configs()
    out = []
    for pair in pairs:
        a, b = pair.split("-")
        cap = [f"cap_{m}__generic__{pair}" for m in ("A", "B")]
        cfg_ridge = f"{REPO}/sweeps/1013_generic_ridge.json"
        for m, model in zip(("A", "B"), (a, b)):
            out.append(f"cap_{m}__generic__{pair}\t{timeout_fit}\t{PRE} -m kvt.capstore warm --model {model} "
                       f"--run-config {cfg_ridge} --device cuda:0")
        for name, rc in rcs.items():
            rid = f"rc-{rc.run_hash()}"
            js = f"{REPO}/sweeps/1013_generic_{name}.json"
            out.append(f"{rid}__fit__{pair}\t{timeout_fit}\t{PRE} -m kvt --device cuda:0 learn --prefill {a} "
                       f"--decode {b} --run-config {js} --fit-device cuda:0\tafter={','.join(cap)} "
                       f"mem={FIT_MEM[rc.method]}")
            for bench in OFF_SHORT:
                out.append(f"{rid}__off_{bench}__{pair}\t{timeout_eval}\t{PRE} -m kvt evaluate-benchmark --prefill {a} "
                           f"--decode {b} --run-config {js} --benchmarks {bench} --option-format text --examples 500 "
                           f"--gpus all")
            for bench in OFF_LONG:
                out.append(f"{rid}__off_{bench}__{pair}\t{timeout_eval}\t{PRE} -m kvt evaluate-benchmark --prefill {a} "
                           f"--decode {b} --run-config {js} --benchmarks {bench} --option-format letters "
                           f"--transfer-split ctx --examples 500 --gpus all")
            for bench in ON_BENCHES:
                first = f"{rid}__on_{bench}__{pair}"
                base = (f"{PRE} -m kvt.reason --bench {bench} --prefill {a} --decode {b} --cfg {rid} "
                        f"--examples {on_examples} --batch auto --seed 0")
                out.append(f"{first}\t{timeout_eval}\t{base} --max-new 4096")
                out.append(f"{rid}__onretry_{bench}__{pair}\t{timeout_eval}\t{base} --retry-oob-from 4096 "
                           f"--max-new 8192\tafter={first}")
    return out


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kvt.task_configs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generic", help="write sweeps/1013_generic_{ridge,heterofold,kvlingo}.json")
    g.add_argument("--out-dir", default="sweeps")
    j = sub.add_parser("generic-jobs", help="print tools/qmulti.py lines for the generic mappers")
    j.add_argument("--pairs", nargs="+", required=True)
    j.add_argument("--on-examples", type=int, required=True, help="thinking-on items (100 first, then all)")
    a = ap.parse_args(argv)
    if a.cmd == "generic-jobs":
        print("\n".join(generic_jobs(a.pairs, on_examples=a.on_examples)))
    if a.cmd == "generic":
        for name, rc in generic_configs().items():
            write(rc, Path(a.out_dir) / f"1013_generic_{name}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
