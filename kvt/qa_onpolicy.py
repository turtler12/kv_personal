"""On-policy distillation data for NON-reasoning long-context QA maps (does on-policy help without reasoning?).

All variants continue training the SAME canonical KVLingo map (kv_r16_d500_v2@fineweb-16k-s16-n200: 200×16k ridge
base + FineWeb distillation 500×1k) with ``kvt.reason_distill --docs-jsonl``, same rank / steps / lr; only the training
docs differ. Each doc = (token ids, split): A prefills ids[:split], B is supervised (full-vocab KL vs B native) on
ids[split:].

  fineweb --continuation real   CONTROL ("just more training"): the canonical 500 + 25 FineWeb distillation docs
                                (1024 tokens; same docs as the campaign map, kvt.calibration.disjoint_docs), split at
                                896: continuation = the doc's REAL last 128 tokens (the original KVLingo objective).
  fineweb --continuation policy VARIANT 1: the SAME 896-token prefixes, continuation = 128 tokens SAMPLED from B
                                (native) -- off-policy prompt, on-policy continuation.
  own --bench longhealth_f1|_f2 VARIANT 2 for LongHealth (all 20 patients are evaluated): the 2-fold PATIENT split
                                of kvt/evalmatched.py -- train on one fold's patients, score only the other fold's.
  own --bench <b>               VARIANT 2 (eval-specific): the benchmark's OWN non-eval documents and questions in the
                                EXACT eval format (letters; ``kvt.evalmatched`` exclusion of every evaluated document),
                                split at the context; continuation = question tail + 64 tokens SAMPLED from B after
                                "Answer:". One map per benchmark (per-eval rule).

Sampling: Qwen3 non-thinking settings (t 0.7, top-p 0.8, top-k 20), seeded. Output:
``$KVT_ROOT/reason/qa_onpolicy/<out>.jsonl`` (rows: id, kind, split, ids; the first ``n_heldout`` rows are the
held-out block used for checkpoint selection).

    python -m kvt.qa_onpolicy fineweb --continuation policy --out fw_policy
    python -m kvt.qa_onpolicy own --bench quality --n 500 --n-heldout 40 --out own_quality
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

NONTHINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
CANON = "fineweb-16k-s16-n200"  # base docs of the canonical KVLingo map (its distill docs are disjoint from these)


def out_path(name: str) -> Path:
    root = Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "reason" / "qa_onpolicy"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{name}.jsonl"


def fineweb_docs(tok: Any) -> tuple[list[list[int]], list[list[int]]]:
    """(train 500, held-out 25) x 1024-token FineWeb docs: exactly the canonical KVLingo distillation docs."""
    from .calibration import CALIBRATIONS, disjoint_docs
    from .registry import FINEWEB

    return disjoint_docs(CALIBRATIONS[CANON], tok, length=1024, n_train=500, n_heldout=25, dataset=FINEWEB,
                         draw_length=0, heldout_first=True)


def _order(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def own_items(bench: str, n: int) -> list[tuple[str, str, str]]:
    """(id, context, tail) for questions on the benchmark's OWN non-eval documents, eval format (letters), round-robin
    over documents (many distinct contexts). A document-sampled eval (e.g. ``quality_d50q10``) draws from its base
    benchmark's data but excludes ITS OWN evaluated documents."""
    from datasets import load_dataset

    from . import evalmatched as em
    from .benchmarks import BENCHMARKS
    from .benchmarks.spec import _letter_options

    test = em.eval_doc_keys(bench) if bench not in em.LONGHEALTH_FOLDS else set()
    base = BENCHMARKS[bench].base or bench if bench in BENCHMARKS else bench
    rows: list[tuple[str, str, str, str]] = []  # (doc key, id, context, tail)
    if base == "quality":
        from .benchmarks.quality import _REV, _choices, _context

        for split in ("train", "validation"):
            for r in load_dataset("tasksource/QuALITY", split=split, revision=_REV):
                ctx = _context(r)
                k = em._norm_key(em._body(ctx))
                if k in test:
                    continue
                tail, _ = _letter_options(BENCHMARKS[bench].build_tail(r), _choices(r))  # eval's own question format
                rows.append((k, f"quality-{r['question_unique_id']}", ctx, tail))
    elif base == "contractnli":
        from .benchmarks.contractnli import _CHOICES, _REV, _context

        for split in ("train", "validation", "test"):
            url = (f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{_REV}/"
                   f"contractnli_b/{split}/0000.parquet")
            for i, r in enumerate(load_dataset("parquet", data_files={split: url}, split=split)):
                ctx = _context(r)
                k = em._norm_key(em._body(ctx))
                if k in test:
                    continue
                tail, _ = _letter_options(BENCHMARKS[bench].build_tail(r), list(_CHOICES))  # eval's own question format
                rows.append((k, f"contractnli-{split}-{i}", ctx, tail))
    elif bench in em.LONGHEALTH_FOLDS:  # every patient is evaluated: 2-fold PATIENT split (train on this fold's patients;
        # the map is scored only on the other fold's patients -- kvt/evalmatched.longhealth_test_patients)
        from .benchmarks.longhealth import _LETTERS, _context, _records, _tail

        train_patients = set(em.LONGHEALTH_FOLDS[bench])
        for r in _records():
            if str(r["patient_id"]) not in train_patients:
                continue
            tail, _ = _letter_options(_tail(r), [" " + str(r[c]) for c in _LETTERS])
            rows.append((str(r["patient_id"]), f"longhealth-{r['patient_id']}-q{r['question_no']}", _context(r), tail))
    else:
        raise KeyError(bench)
    by_doc: dict[str, list] = {}
    for k, iid, ctx, tail in sorted(rows, key=lambda x: _order(x[1])):
        by_doc.setdefault(k, []).append((iid, ctx, tail))
    docs = sorted(by_doc, key=_order)
    out, r = [], 0
    while len(out) < n and any(r < len(by_doc[d]) for d in docs):
        out += [by_doc[d][r] for d in docs if r < len(by_doc[d])]
        r += 1
    return out[:n]


def sample_continuations(model: Any, prompts: list[list[int]], max_new: int, batch: int, seed: int) -> list[list[int]]:
    """B (native) continues each prompt by ``max_new`` sampled tokens (no stop token: fixed-length continuation);
    ``batch`` generation slots, prompt i sampled from its own stream (kvt.reason.item_seed(seed, str(i)))."""
    import torch

    from . import arm as arm_mod
    from .reason import GenJob, cache_len, generate, item_seed

    out: list[list[int]] = [[] for _ in prompts]

    def start(p: list[int]) -> tuple[Any, Any]:
        res = arm_mod.run_native(model, torch.tensor([p]))
        return res.logits[0], res.cache

    def done(job: GenJob, g: list[int], _fin: bool) -> None:
        out[job.key] = g[:max_new]
        if sum(map(bool, out)) % 64 == 0:
            print(f"[qa_onpolicy] sampled {sum(map(bool, out))}/{len(prompts)}", flush=True)

    jobs = [GenJob(key=i, seed=item_seed(seed, str(i)), length=len(p), budget=max_new, start=lambda p=p: start(p))
            for i, p in enumerate(prompts)]
    generate(model, jobs, slots=batch, cache_len=cache_len(max(map(len, prompts)), max_new), stop_ids=set(),
             on_done=done, sampling=NONTHINK, label="qa_onpolicy")
    torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> int:
    from .registry import load_model

    ap = argparse.ArgumentParser(prog="python -m kvt.qa_onpolicy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fineweb")
    f.add_argument("--continuation", choices=["real", "policy"], required=True)
    o = sub.add_parser("own")
    o.add_argument("--bench", required=True, choices=["quality", "contractnli", "longhealth_f1", "longhealth_f2"])
    o.add_argument("--n", type=int, required=True)
    o.add_argument("--n-heldout", type=int, required=True)
    for p in (f, o):
        p.add_argument("--out", required=True)
        p.add_argument("--batch", type=int, default=16)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    path = out_path(a.out)
    rows = []
    if a.cmd == "fineweb":
        from .registry import load_tokenizer

        train, held = fineweb_docs(load_tokenizer("1.7B"))
        docs = [("ho", d) for d in held] + [("tr", d) for d in train]  # held-out block first
        split = 1024 - 128
        if a.continuation == "real":
            rows = [{"id": f"fw-{k}-{i}", "kind": "fineweb-real", "split": split, "ids": d[:1024]}
                    for i, (k, d) in enumerate(docs)]
        else:
            b = load_model("8B", device=a.device, dtype="bfloat16")
            conts = sample_continuations(b.model.eval(), [d[:split] for _, d in docs], 128, a.batch, a.seed)
            rows = [{"id": f"fw-{k}-{i}", "kind": "fineweb-policy", "split": split, "ids": d[:split] + c}
                    for i, ((k, d), c) in enumerate(zip(docs, conts))]
        meta = {"n_heldout": 25}
    else:
        b = load_model("8B", device=a.device, dtype="bfloat16")
        tok = b.tokenizer
        items = own_items(a.bench, a.n)
        prompts, splits = [], []
        for _iid, ctx, tail in items:
            c = tok.encode(ctx, add_special_tokens=False)
            t = tok.encode(tail, add_special_tokens=False)
            prompts.append(c + t)
            splits.append(len(c))
        conts = sample_continuations(b.model.eval(), prompts, 64, a.batch, a.seed)
        rows = [{"id": iid, "kind": f"own-{a.bench}-policy", "split": s, "ids": p + c}
                for (iid, _c, _t), p, s, c in zip(items, prompts, splits, conts)]
        meta = {"n_heldout": a.n_heldout}
        tok_dec = tok
        print("[qa_onpolicy] example:\n--- TAIL+RESPONSE ---\n" + tok_dec.decode(rows[0]["ids"][rows[0]["split"]:]), flush=True)
    with path.open("w") as fh:
        fh.write(json.dumps({"meta": {**meta, **vars(a)}}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[qa_onpolicy] wrote {path}: {len(rows)} docs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
