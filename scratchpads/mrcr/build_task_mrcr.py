"""Build the MRCR task prompt-set pin (branch mrcr-investigate, 2026-10-24): the MRCR conversations NO eval uses.

The MRCR eval set (kvt/evals/benches/longctx.py MrcrBench) takes, per (needles, length bin) cell, the first
``per_cell`` (60) records in salted-sha order; openai/mrcr has 100 per cell, so ranks 60..99 are never evaluated.
This pin = those ranks of the bins whose whole prompt fits the 1.7B -> 8B window (prompt <= context_len -
answers_cap in the Qwen3-8B chat template, thinking off), one multichat row per conversation: history = every
message but the last (real prior turns, the mapped prefix), fill ask = the last user message stripped (as the eval's
question). Rows round-robin over the sorted cells by rank, so the first n_heldout rows span every cell.

task-mrcr-v1-qwen3 = a broken first build (lengths read as 2: the window rule never applied); unused.
Run on the pod: python scratchpads/mrcr/build_task_mrcr.py --out-pin task-mrcr-v2-qwen3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from kvt import paths
from kvt.evals.benches.core import Record, salted_sha
from kvt.evals.benches.longctx import MRCR_DIR, MRCR_FILES, mrcr_bin, pin_file, round_robin_cells

EVAL_PER_CELL = 60
CONTEXT_LEN = 32768
ANSWERS_CAP = 1024
TOKENIZER = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
FINGERPRINT = "2eb4363eec701dc7"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-pin", default="task-mrcr-v2-qwen3")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION)
    cells: dict[tuple[int, int], list[tuple[str, str, int]]] = {}
    for f in MRCR_FILES:
        meta = pq.read_table(pin_file(f"{MRCR_DIR}/{f}"), columns=["n_needles", "n_chars"]).to_pylist()
        for i, m in enumerate(meta):
            rid = f"{f.split('/')[1].removesuffix('.parquet')}-{i}"
            cells.setdefault((int(m["n_needles"]), mrcr_bin(int(m["n_chars"]))), []).append((rid, f, i))
    picked: dict[tuple[int, int], list[tuple[str, str, int]]] = {}
    for c, rs in cells.items():
        ranked = sorted(rs, key=lambda r: salted_sha("mrcr-v1", r[0]))
        if c[1] <= 2:
            picked[c] = ranked[EVAL_PER_CELL:]
    # the eval set as the bench draws it (round_robin_cells, salt mrcr-v1, per_cell 60): no overlap allowed
    recs = {c: [Record(id=r[0], doc=f"document:{r[0]}", fields={}) for r in rs] for c, rs in cells.items()}
    evalset = {r.id for r in round_robin_cells(recs, "mrcr-v1", EVAL_PER_CELL)}
    overlap = {r[0] for v in picked.values() for r in v} & evalset
    assert not overlap and len(evalset) == EVAL_PER_CELL * len(cells), (len(overlap), len(evalset))
    order = sorted(picked)
    flat = [picked[c][k] for k in range(max(len(v) for v in picked.values())) for c in order if k < len(picked[c])]
    by_file: dict[str, list[int]] = {}
    for _, f, i in flat:
        by_file.setdefault(f, []).append(i)
    full = {}
    for f, idx in by_file.items():
        t = pq.read_table(pin_file(f"{MRCR_DIR}/{f}"), columns=["prompt", "answer"]).take(sorted(idx))
        for i, row in zip(sorted(idx), t.to_pylist(), strict=True):
            full[(f, i)] = row
    rows, dropped, lens = [], 0, []
    budget = CONTEXT_LEN - ANSWERS_CAP
    for rid, f, i in flat:
        msgs = json.loads(full[(f, i)]["prompt"])
        assert msgs[-1]["role"] == "user" and msgs[-2]["role"] == "assistant" and msgs[0]["role"] == "user", rid
        hist = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
        ask = msgs[-1]["content"].strip()
        text = tok.apply_chat_template(hist + [{"role": "user", "content": ask}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        if n > budget:
            dropped += 1
            continue
        lens.append(n)
        rows.append({"id": f"mrcr-task:{rid}", "family": "multichat", "context": "", "fill": {"ask": ask},
                     "messages": hist})
    out = paths.hot(paths.data_rel(a.out_pin))
    out.mkdir(parents=True, exist_ok=False)
    body = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows)
    (out / "contexts.jsonl").write_bytes(body)
    lens.sort()
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]  # noqa: E731
    counts = {"rows": len(rows), "dropped_over_budget": dropped, "cells": {f"{c[0]}needle/bin{c[1]}": len(picked[c])
                                                                          for c in order},
              "prompt_tokens_p10_p50_p90_max": [q(.1), q(.5), q(.9), lens[-1]]}
    prov = provenance(counts)
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": [{"path": "contexts.jsonl", "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}],
           "pin": a.out_pin, "provenance": prov}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps(counts), f"{time.time() - t0:.0f}s", out)


def provenance(counts: dict) -> dict:
    return {
        "context_cap": CONTEXT_LEN - ANSWERS_CAP,
        "max_prompt": CONTEXT_LEN - ANSWERS_CAP,
        "context_len": CONTEXT_LEN,
        "answers_cap": ANSWERS_CAP,
        "count_tokenizer": {"cut": f"{TOKENIZER}@{REVISION}", "fingerprint": FINGERPRINT},
        "derived_from": {"builder": "scratchpads/mrcr/build_task_mrcr.py (branch mrcr-investigate)",
                         "data_pin": "eval-longctx", "dataset": "openai/mrcr@f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"},
        "rules": {"items": f"per (needles, length bin) cell, ranks {EVAL_PER_CELL}..99 in the MRCR bench's salted-sha "
                           "order (salt mrcr-v1): the eval set takes ranks 0..59, so no row is an eval item; bins "
                           "0-2 (4k-32k estimated)",
                  "rows": "one multichat row per conversation: messages = every message but the last, fill ask = "
                          "the last user message stripped; round-robin over sorted cells by rank",
                  "length": "whole prompt (Qwen3-8B chat template, history + ask + generation prompt, thinking "
                            f"off) <= {CONTEXT_LEN - ANSWERS_CAP} tokens, else dropped",
                  "counts": json.dumps(counts, sort_keys=True)},
    }


if __name__ == "__main__":
    main()
