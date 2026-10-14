#!/usr/bin/env python3
"""Tokenizer-equality gate for the 72B source sweep (docs/1015-72b-source-sweep-plan.md §2.2).

kvt captures A and B on IDENTICAL token ids (kvt/learn.py builds one id sequence and feeds it
to both models), so a source model is only admissible if its tokenizer produces byte-identical
ids to the target's on every text either model will read. This tool checks that, exactly.

Usage (CPU, no weights):
    python -m tools.tok_gate --target q25-72B --candidates q25-1.5B q25-7B q25-14B 8B 1.7B \
        [--fineweb-docs 500] [--bench quality contractnli ...]

Exit code 0 = all candidates pass; 1 = at least one mismatch (per-candidate report on stdout).
Texts checked: a fixed slice of FineWeb-Edu (the calibration corpus), each requested benchmark's
eval documents + questions + option texts, and a small adversarial set (unicode, code, digits).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable

ADVERSARIAL = (
    "The quick brown fox jumps over the lazy dog. 1234567890",
    "def f(x):\n    return x**2  # compute square\n",
    "Les na\u00effs \u00e6githales h\u00e2tifs pondant \u00e0 No\u00ebl o\u00f9 il g\u00e8le\u2026 \u4e2d\u6587\u6d4b\u8bd5 7,062 tokens",
    "Clause 14.3(b): the Receiving Party shall not disclose Confidential Information.\t\u00a77",
    " leading space, trailing space ",
    "\n\n\nmultiple\n\nnewlines\n",
    "emoji \U0001f600\U0001f680 and \u200bzero-width\u200b joiners",
)


def _tokenizer(name: str):
    from kvt.registry import load_tokenizer

    return load_tokenizer(name)


def _fineweb_texts(n: int) -> Iterable[str]:
    if n <= 0:
        return []
    from kvt.registry import FINEWEB

    import datasets  # lazy

    ds = datasets.load_dataset(
        FINEWEB.dataset_id, FINEWEB.name, split=FINEWEB.split,
        revision=FINEWEB.revision, streaming=True,
    )
    out = []
    for row in ds:
        out.append(row[FINEWEB.text_key])
        if len(out) >= n:
            break
    return out


def _bench_texts(bench: str) -> Iterable[str]:
    from kvt.evaluate_benchmark import load_benchmark_rows  # type: ignore

    texts: list[str] = []
    for row in load_benchmark_rows(bench):
        for field in ("prompt", "context", "question", "document", "text"):
            value = getattr(row, field, None) or (row.get(field) if isinstance(row, dict) else None)
            if isinstance(value, str) and value:
                texts.append(value)
        options = getattr(row, "options", None) or (row.get("options") if isinstance(row, dict) else None)
        if options:
            texts.extend(str(o) for o in options)
    return texts


def run_gate(target: str, candidates: list[str], fineweb_docs: int, benches: list[str]) -> int:
    tgt = _tokenizer(target)
    corpora: list[tuple[str, list[str]]] = [("adversarial", list(ADVERSARIAL))]
    if fineweb_docs:
        corpora.append((f"fineweb[{fineweb_docs}]", list(_fineweb_texts(fineweb_docs))))
    for bench in benches:
        corpora.append((f"bench:{bench}", list(_bench_texts(bench))))

    failed = False
    for cand in candidates:
        tok = _tokenizer(cand)
        mismatches: list[tuple[str, int]] = []
        total = 0
        for label, texts in corpora:
            bad = 0
            for text in texts:
                total += 1
                if tok.encode(text, add_special_tokens=False) != tgt.encode(text, add_special_tokens=False):
                    bad += 1
            if bad:
                mismatches.append((label, bad))
        if mismatches:
            failed = True
            detail = ", ".join(f"{label}: {bad}" for label, bad in mismatches)
            print(f"FAIL {cand} -> {target}: {detail} (of {total} texts)")
        else:
            print(f"PASS {cand} -> {target}: {total} texts byte-identical")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--fineweb-docs", type=int, default=500)
    ap.add_argument("--bench", nargs="*", default=[])
    args = ap.parse_args()
    return run_gate(args.target, args.candidates, args.fineweb_docs, args.bench)


if __name__ == "__main__":
    sys.exit(main())
