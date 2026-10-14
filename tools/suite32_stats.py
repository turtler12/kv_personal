#!/usr/bin/env python3
"""Data checks + statistics for the 8B->32B suite (instructions/1014_8b32b_suite.md; BENCHMARKS.md numbers), CPU only.

    python tools/suite32_stats.py logiqa2                # splits, eval set, lengths, answers, example prompts, pool
    python tools/suite32_stats.py gsminf 8 12 16 20      # per op level: rows, gold sanity, eval lengths, answers, pool
    python tools/suite32_stats.py batches 8 12 16 20     # kvt.reason.auto_batch per (model, arm, budget) on an H200

Lengths are Qwen3 tokens (every size shares the tokenizer): "prefill" = the span A prefills (thinking off: the
benchmark context; thinking on: chat header + stripped context + blank line), "prompt" = the whole prompt.
Needs the raw files (first run with HF_DATASETS_OFFLINE=0 downloads them; the GSM-Infinite / LogiQA loaders use
urllib on pinned URLs).
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

H200_BYTES = 143771 * 2**20


def _mmm(xs: list[int]) -> str:
    xs = sorted(xs)
    return f"{xs[0]:,} / {int(statistics.median(xs)):,} / {xs[-1]:,}"


def _tok():
    from kvt.registry import load_tokenizer

    return load_tokenizer("1.7B")


def logiqa2() -> None:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt import taskdata as TD
    from kvt.benchmarks import BENCHMARKS, load_benchmark_rows
    from kvt.benchmarks import logiqa2 as LQ
    from kvt.benchmarks.spec import with_letter_options

    tok = _tok()
    n = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
    for split in LQ.SPLITS:
        recs = LQ.records(split)
        per = Counter(r["doc"] for r in recs)
        print(f"{split}: {len(recs)} questions / {len(per)} passages (max {max(per.values())} per passage); answers "
              f"{dict(sorted(Counter('ABCD'[r['label']] for r in recs).items()))}")
    rows = load_benchmark_rows(with_letter_options(BENCHMARKS["logiqa2"]), examples=500)
    test_by_id = {r["id"]: r for r in LQ.records("test")}
    ids = [r.exact_id.split(":")[3] for r in rows]
    recs = [test_by_id[i] for i in ids]
    ans = Counter("ABCD"[r.label] for r in rows)
    print(f"eval logiqa2: {len(rows)} items / {len({r.context for r in rows})} passages; answers "
          f"{dict(sorted(ans.items()))}, majority {max(ans.values()) / len(rows):.3f}")
    types = Counter(t for r in recs for t in r["types"].split("|") if t)
    print("eval reasoning types (multi-label):", dict(types.most_common()))
    print("eval passage (prefill, thinking off) tokens min/median/max:", _mmm([n(r.context) for r in rows]))
    print("eval prompt (thinking off) tokens:", _mmm([n(r.prompt) for r in rows]))
    items = R.REASON_BENCHES["logiqa2_think"].load()
    assert [it.id for it in items] == [r.exact_id for r in rows]
    lens = [R.build_ids(tok, it) for it in items]
    print("eval thinking-on prefill tokens:", _mmm([s for _ids, s in lens]), "prompt tokens:",
          _mmm([len(ids) for ids, _s in lens]))
    qo = [len(R.build_ids(tok, it, with_context=False)[0]) for it in items]
    print("eval thinking-on question-only prompt tokens:", _mmm(qo))
    print("example (thinking off, row 1):\n" + rows[0].prompt + "  <gold " + "ABCD"[rows[0].label] + ">")
    ids0, _s = R.build_ids(tok, items[0])
    print("example (thinking on, row 1):\n" + tok.decode(ids0))
    qrows = load_benchmark_rows(with_letter_options(BENCHMARKS["logiqa2_qonly"]), examples=500)
    print("example (question only, off):\n" + qrows[0].prompt)
    print("test items whose passage+question+options occur verbatim in train:",
          sum(1 for r in LQ.records("test") if (r["passage"], r["question"], tuple(r["options"])) in
              {(t["passage"], t["question"], tuple(t["options"])) for t in LQ.records("train")}))
    TD.build("logiqa2")
    print(json.dumps(TD.stats("logiqa2")))


def _gold_sane(sol: str, gold: int) -> bool:
    """The reference solution's last computed value (".. = N." before "Answer:") equals the gold."""
    body = sol[: sol.rfind("Answer:")]
    m = re.findall(r"=\s*(-?\d+)\s*\.", body)
    return bool(m) and int(m[-1]) == gold


def gsminf(ops: list[int]) -> None:
    from kvt import reason as R
    from kvt import reason_benches as RB
    from kvt import taskdata as TD

    tok = _tok()
    for op in ops:
        rows = RB._parquet(*RB._GSMINF, f"data/ops_{op}-00000-of-00001.parquet")
        allit = RB._gsminf_items(op)
        by_id = {f"op{op}-{i}": r for i, r in enumerate(rows)}
        bad = [it.id for it in allit if not _gold_sane(by_id[it.id]["solution"], it.answer)]
        ev = RB.gsminf_eval(op)
        ans = Counter(it.answer for it in ev)
        lens = [R.build_ids(tok, it) for it in ev]
        cells = Counter((it.meta["template"], it.meta["mode"]) for it in ev)
        print(f"op {op}: {len(rows)} rows, {len(allit)} with a gold answer ({len(rows) - len(allit)} without), "
              f"gold != last solution value: {len(bad)} {bad[:5]}; distinct problems {len({it.context for it in allit})}")
        print(f"  eval: {len(ev)} items; answers min {min(ans)} max {max(ans)} distinct {len(ans)}, majority "
              f"{ans.most_common(1)[0][0]} = {ans.most_common(1)[0][1] / len(ev):.3f}; top {ans.most_common(5)}")
        print(f"  eval template x mode: {dict(sorted(cells.items()))}")
        print(f"  eval prefill tokens (thinking on) min/median/max: {_mmm([s for _i, s in lens])}; prompt tokens "
              f"{_mmm([len(i) for i, _s in lens])}; question-only prompt "
              f"{_mmm([len(R.build_ids(tok, it, with_context=False)[0]) for it in ev])}")
        if op == ops[0]:
            ids0, s0 = R.build_ids(tok, ev[0])
            txt = tok.decode(ids0)
            print("  example prompt (row 1, problem cut):\n" + txt[:1900] + "\n …\n" + txt[-700:] + f"\n  <gold {ev[0].answer}>")
        if op in TD.GSMINF_TASK_OPS:
            TD.build(f"gsminf16k_op{op}")
            print("  pool:", json.dumps(TD.stats(f"gsminf16k_op{op}")))


def batches(ops: list[int]) -> None:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    tok = _tok()
    benches = [f"gsminf16k_op{op}" for op in ops] + ["logiqa2_think", "longbench2_28k_think"]
    print(f"auto_batch on an H200 ({H200_BYTES:.4g} B); pad = the benchmark's longest prompt (all its items)")
    for b in benches:
        items = R.REASON_BENCHES[b].load()
        full = max(len(R.build_ids(tok, it)[0]) for it in items)
        qonly = max(len(R.build_ids(tok, it, with_context=False)[0]) for it in items)
        cells = []
        for model in ("8B", "32B"):
            for arm, pad in (("full", full), ("qonly", qonly)):
                for mx in (4096, 8192):
                    cells.append(f"{model} {arm} {mx}: {R.auto_batch(model, None, pad_to=pad, max_new=mx, gpu_bytes=H200_BYTES)}")
        xfer = [f"8B->32B xfer {mx}: {R.auto_batch('32B', '8B', pad_to=full, max_new=mx, gpu_bytes=H200_BYTES)}"
                for mx in (4096, 8192)]
        print(f"{b}: max prompt {full} (question-only {qonly}); " + "; ".join(cells + xfer))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"logiqa2": lambda: logiqa2(), "gsminf": lambda: gsminf([int(x) for x in rest]),
     "batches": lambda: batches([int(x) for x in rest])}[cmd]()
