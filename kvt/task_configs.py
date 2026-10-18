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

Thinking-OFF task benches (instructions/1014_code_summ.md §3: QMSum, DevEval; ``kvt.taskdata.nothink_budget``): the
same recipe with "trace" = B's RESPONSE, T = trace_tokens = the bench's first-pass budget (QMSum 512, DevEval 1,024);
every other field identical. Their jobs (:func:`task_jobs`, :func:`gen_eval_jobs`) use the per-bench budgets
(first pass + out-of-budget retry, :data:`NOTHINK_RETRY_MAX_NEW`) and ALL eval rows; the matched A + LoRA (task)
arm on them: :func:`lora_gen_jobs` (``python -m kvt.task_configs lora-gen-jobs qmsum deveval``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dataclasses import replace

from .runconfig import BaseFit, CalibStage, DistillStage, RunConfig
from .registry import split_pair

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


# ----------------------------------------------------------------------------------------------- task maps (§3.2)
TRACE_TOKENS = 1024               # first 1,024 trace tokens (training KL rows / HeteroFold query positions / val KL)
TOKEN_CAP = 200 * 32768           # the generic stage-1 token count (6,553,600)
MAX_DOC_TOKENS = 32768            # task documents are <= 32,768 tokens, never truncated
TASK_PAIR = ("1.7B", "8B")        # P1 only tonight (sweep §3.3)


def task_counts(bench: str) -> dict[str, int]:
    """Explicit counts of a task bench from its task file (run ON the pod after `python -m kvt.taskdata build`)."""
    from .registry import load_tokenizer
    from .task_corpus import documents
    from .taskdata import task_documents, task_items

    tok = load_tokenizer(TASK_PAIR[0])
    tr, _ids, tot = documents(bench, "train", tok, max_tokens=MAX_DOC_TOKENS, token_cap=TOKEN_CAP)
    va, _vids, vtot = documents(bench, "val", tok, max_tokens=MAX_DOC_TOKENS)
    return {"train_docs": len(tr), "train_docs_all": len(task_documents(bench, "train")), "train_tokens": tot,
            "val_docs": len(va), "val_tokens": vtot, "train_items": len(task_items(bench, "train")),
            "val_items": len(task_items(bench, "val"))}


def trace_tokens_of(bench: str) -> int:
    """T of a task bench: TRACE_TOKENS (thinking on, 1013) or the thinking-off bench's response budget."""
    from .taskdata import nothink_budget

    return nothink_budget(bench) or TRACE_TOKENS


def task_configs(bench: str, counts: dict[str, int]) -> dict[str, RunConfig]:
    """{"ridge" | "heterofold" | "kvlingo": RunConfig} of the task map of ``bench`` (sweep §3.2): the generic recipe
    with ONLY the declared differences -- corpus = the bench's own training documents at their natural length,
    stride 1, token cap = the generic stage-1 token count, k selection on the bench's val documents, and stage 2 on
    B's thinking traces of the train items (first 1,024 trace tokens; early stopping by the val-item trace KL every 40
    items, patience 4, cap 1,280 item-views, repeats when fewer items). Fields that do not apply to trace stages keep
    the generic values (HeteroFold tail_window; context_len = the per-document maximum)."""
    base = BaseFit(corpus=f"task:{bench}", n_train=counts["train_docs"], n_select=counts["val_docs"],
                   context_len=MAX_DOC_TOKENS, stride=1, draw_len=0, scan_limit=0, extra_pool="", reseed=0,
                   chat_wrap=False, dedupe=False, token_cap=TOKEN_CAP)
    views = N_TRAIN2  # 1,280 item-views (= the generic one-pass doc budget)
    tt = trace_tokens_of(bench)  # 1,024 (thinking on); thinking off: the response budget (QMSum 512)
    calib = replace(GENERIC_CALIB, n_train=counts["train_items"], n_heldout=counts["val_items"],
                    context_len=MAX_DOC_TOKENS, doc_overlap="exclude", data="traces", trace_tokens=tt,
                    item_views=views, es_continuation=tt)
    distill = replace(GENERIC_DISTILL, n_train=counts["train_items"], n_heldout=counts["val_items"],
                      context_len=MAX_DOC_TOKENS, continuation=tt, doc_overlap="exclude", data="traces",
                      trace_tokens=tt)
    assert distill.steps * distill.eff_batch == views and calib.es_eval_every == distill.eval_every * distill.eff_batch
    g = generic_configs()
    return {"ridge": replace(g["ridge"], base=base),
            "heterofold": replace(g["heterofold"], base=base, learned=calib),
            "kvlingo": replace(g["kvlingo"], base=base, learned=distill)}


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
        a, b = split_pair(pair)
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


def _hf_mem_gb(bench: str) -> int:
    """Host-RAM budget (qmulti mem=) of a task HeteroFold fit: its trace-calibration captures (upper bound: full
    1,024-token traces; 8B dims) / 0.75 + 60 GB, capped at 800 (beyond that: more layer groups, same result)."""
    from .reason import build_ids
    from .registry import load_tokenizer
    from .task_stage2 import TraceItem, _trace_bytes_per_layer
    from .taskdata import nothink_budget, task_items

    tok = load_tokenizer(TASK_PAIR[1])
    thinking, tt = nothink_budget(bench) is None, trace_tokens_of(bench)
    docs, items = {}, []
    for it in task_items(bench, "train"):
        ids, split = build_ids(tok, it) if thinking else build_ids(tok, it, thinking=False)
        docs.setdefault(it.meta["doc_id"], ids[:split])
        items.append(TraceItem(id=it.id, doc_id=it.meta["doc_id"], ids=tuple(ids) + (0,) * tt, split=split,
                               q_len=len(ids) - split, t_len=tt))
    per_layer = _trace_bytes_per_layer(docs, items, n_kv=8, head_dim=128, n_heads=32, d_model=4096, elem=2)
    return int(min(800, per_layer * 36 / 0.75 / 1e9 + 60))


def task_jobs(benches: list[str], cfg_dir: str, *, on_examples: int = 100, timeout_fit: int = 43200,
              timeout_eval: int = 21600) -> list[str]:
    """tools/qmulti.py lines for the task maps of ``benches`` (P1): stage-1 captures (A, B), the three fits (HeteroFold / KVLingo after the traces), thinking-on evals of the matching eval bench (first
    ``on_examples`` + the out-of-budget retry). Configs are read from ``cfg_dir``/1013_task_<bench>_<method>.json."""
    from .taskdata import EVAL_BENCH, nothink_budget, task_items, trace_cmd

    a, b = TASK_PAIR
    pair = f"{a}-{b}"
    out = []
    for bench in benches:
        rcs = {m: RunConfig.from_dict(json.loads((Path(cfg_dir) / f"1013_task_{bench}_{m}.json").read_text()))
               for m in ("ridge", "heterofold", "kvlingo")}
        # B's traces (train + val items) are the orchestrator's jobs trace__<bench>__{train,val}__P1 (kvt.taskdata
        # TRACE_CMD: --max-new 1088 --alloc-new 4096 --seed 0); the learned fits wait for both
        tr = [f"trace__{bench}__train__P1", f"trace__{bench}__val__P1"]
        nothink = nothink_budget(bench)
        if nothink is not None:  # thinking off: B's RESPONSES (kvt.taskdata.TRACE_CMD_NOTHINK), emitted here
            for split, jid in zip(("train", "val"), tr):
                cmd = trace_cmd(bench, split, len(task_items(bench, split)), 0).replace("python ", f"{PRE} ", 1)
                out.append(f"{jid}\t{timeout_eval}\t{cmd}")
        js = {m: f"{REPO}/sweeps/1013_task_{bench}_{m}.json" for m in rcs}
        cap = [f"tcap_{m}__{bench}__{pair}" for m in ("A", "B")]
        for m, model in zip(("A", "B"), (a, b)):
            out.append(f"tcap_{m}__{bench}__{pair}\t{timeout_fit}\t{PRE} -m kvt.capstore warm --model {model} "
                       f"--run-config {js['ridge']} --device cuda:0")
        mem = {"ridge": 60, "heterofold": _hf_mem_gb(bench), "kvlingo": 80}
        for m, rc in rcs.items():
            rid = f"rc-{rc.run_hash()}"
            deps = cap + (tr if rc.learned is not None else [])
            out.append(f"{rid}__fit__{pair}\t{timeout_fit}\t{PRE} -m kvt --device cuda:0 learn --prefill {a} --decode {b} "
                       f"--run-config {js[m]} --fit-device cuda:0\tafter={','.join(deps)} mem={mem[m]}")
            ev = EVAL_BENCH[bench]
            if nothink is not None:  # thinking off: ALL eval rows, first pass + out-of-budget retry in one job
                out.append(f"{rid}__gen_{ev}__{pair}\t{timeout_eval}\t{gen_eval_cmd(ev, a, b, f'--cfg {rid}')}")
                continue
            first = f"{rid}__on_{ev}__{pair}"
            base = (f"{PRE} -m kvt.reason --bench {ev} --prefill {a} --decode {b} --cfg {rid} --examples {on_examples} "
                    "--batch auto --seed 0")
            out.append(f"{first}\t{timeout_eval}\t{base} --max-new 4096")
            out.append(f"{rid}__onretry_{ev}__{pair}\t{timeout_eval}\t{base} --retry-oob-from 4096 --max-new 8192"
                       f"\tafter={first}")
    return out


# ----------------------------------------------------------------------------------------------- 1014 gen evals
# thinking-off generation benches (instructions/1014_code_summ.md §1): first pass at the registered max_new, then the
# out-of-budget items once more at this budget (kvt.reason --retry-oob-from <first> --max-new <retry>)
NOTHINK_RETRY_MAX_NEW = {"qmsum": 1024, "deveval": 4096, "math500": 16384, "bcb": 16384}
GEN_GENERIC = ("rc-9e9550b4a812", "rc-aba17df13c7f", "rc-a11b3dc31fd7")  # the 1013 P1 generic ridge / HF / KVLingo


def gen_eval_cmd(bench: str, a: str, b: str, arms: str) -> str:
    """kvt.reason command of a thinking-off generation eval: every row, --batch auto, seed 0, retry flags."""
    from .reason import REASON_BENCHES
    from . import reason_benches  # noqa: F401

    rb = REASON_BENCHES[bench]
    if rb.thinking:
        raise ValueError(f"{bench} is a thinking-on bench")
    n = len(rb.load())
    return (f"{PRE} -m kvt.reason --bench {bench} --prefill {a} --decode {b} {arms} --examples {n} --batch auto "
            f"--seed 0 --retry-oob-from {rb.max_new} --max-new {NOTHINK_RETRY_MAX_NEW[bench]}")


def gen_eval_jobs(benches: list[str], pairs: list[str], *, generic: tuple[str, ...] = GEN_GENERIC,
                  timeout_eval: int = 21600) -> list[str]:
    """tools/qmulti.py lines of the 1014 generation evals: natives A, B, Bq and the generic maps (stored 1013 fits;
    no refit) on every row of each thinking-off bench. Scoring is a separate CPU/API step (tools/qmsum_score.py,
    python -m kvt.gen_deveval score)."""
    out = []
    for pair in pairs:
        a, b = split_pair(pair)
        for bench in benches:
            for arm in ("A", "B", "Bq"):
                out.append(f"gen_{arm}__{bench}__{pair}\t{timeout_eval}\t{gen_eval_cmd(bench, a, b, f'--arms {arm}')}")
            for rid in generic:
                out.append(f"{rid}__gen_{bench}__{pair}\t{timeout_eval}\t{gen_eval_cmd(bench, a, b, f'--cfg {rid}')}")
    return out


LORA_RANKS = (3, 32)  # instructions/1013_sweep_lora.md: rank 3 (parameter-matched) first, then rank 32 (generous)


def lora_gen_jobs(benches: list[str], *, ranks: tuple[int, ...] = LORA_RANKS, timeout_fit: int = 21600,
                  timeout_eval: int = 21600) -> list[str]:
    """tools/qmulti.py lines of the matched A + LoRA (task) arm on the THINKING-OFF generation benches (P1): per rank
    (all rank-3 lines first), per bench the fit (kvt.reason_sft task mode on the bench's KVLingo task config: the same
    response items / rows / KL / budget / stopping) and the eval of the 1.7B + LoRA ALONE on every eval row with the
    bench's generation settings (:func:`gen_eval_cmd`: first pass + out-of-budget retry, seed 0), after the fit. The
    LoRA's B responses are the task map's (trace__<bench>__{train,val}__P1). If early stopping selects step 0 (= A)
    no LoRA is written and the eval fails: report "selected step 0 = A" instead."""
    from .taskdata import EVAL_BENCH, nothink_budget

    a, b = TASK_PAIR
    pair = f"{a}-{b}"
    out = []
    for r in ranks:
        for bench in benches:
            if nothink_budget(bench) is None:
                raise ValueError(f"{bench}: not a thinking-off task bench (the 1013 LoRA arms: instructions/"
                                 "1013_sweep_lora.md jobs)")
            name = f"lora_r{r}_task_{bench}"
            fit = f"{name}__fit__{pair}"
            out.append(f"{fit}\t{timeout_fit}\t{PRE} -m kvt.reason_sft --task {bench} --task-config "
                       f"sweeps/1013_task_{bench}_kvlingo.json --rank {r} --out {name}"
                       f"\tafter=trace__{bench}__train__P1,trace__{bench}__val__P1 mem=80")
            ev = EVAL_BENCH[bench]
            out.append(f"{name}__gen_{ev}__{pair}\t{timeout_eval}\t"
                       f"{gen_eval_cmd(ev, a, b, f'--arms A@lora:{name}')}\tafter={fit}")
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
    t = sub.add_parser("task", help="write 1013_task_<bench>_{ridge,heterofold,kvlingo}.json (ON the pod: needs the "
                                    "built task files)")
    t.add_argument("benches", nargs="+")
    t.add_argument("--out-dir", required=True)
    tj = sub.add_parser("task-jobs", help="print tools/qmulti.py lines for the task maps (P1)")
    tj.add_argument("benches", nargs="+")
    tj.add_argument("--cfg-dir", required=True)
    tj.add_argument("--on-examples", type=int, required=True)
    gj = sub.add_parser("gen-jobs", help="print tools/qmulti.py lines for the 1014 generation evals (A, B, Bq, generic)")
    gj.add_argument("benches", nargs="+")
    gj.add_argument("--pairs", nargs="+", required=True)
    lj = sub.add_parser("lora-gen-jobs", help="print tools/qmulti.py lines for the A + LoRA (task) arm on the "
                                              "thinking-off generation benches (fit + eval per rank)")
    lj.add_argument("benches", nargs="+")
    lj.add_argument("--ranks", nargs="+", type=int, default=list(LORA_RANKS))
    a = ap.parse_args(argv)
    if a.cmd == "lora-gen-jobs":
        print("\n".join(lora_gen_jobs(a.benches, ranks=tuple(a.ranks))))
    if a.cmd == "task":
        for bench in a.benches:
            counts = task_counts(bench)
            print(f"{bench}: {json.dumps(counts)}")
            if counts["train_docs"] != counts["train_docs_all"]:
                print(f"  NOTE: the {TOKEN_CAP}-token cap keeps {counts['train_docs']} of {counts['train_docs_all']} "
                      "train documents")
            for name, rc in task_configs(bench, counts).items():
                write(rc, Path(a.out_dir) / f"1013_task_{bench}_{name}.json")
    if a.cmd == "task-jobs":
        print("\n".join(task_jobs(a.benches, a.cfg_dir, on_examples=a.on_examples)))
    if a.cmd == "gen-jobs":
        print("\n".join(gen_eval_jobs(a.benches, a.pairs)))
    if a.cmd == "generic-jobs":
        print("\n".join(generic_jobs(a.pairs, on_examples=a.on_examples)))
    if a.cmd == "generic":
        for name, rc in generic_configs().items():
            write(rc, Path(a.out_dir) / f"1013_generic_{name}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
