"""LongBench v2 exact-architecture Qwen sibling KV-transfer workflow.

Dataset assumptions are intentionally narrow and fail closed: rows must expose
an id (``_id`` or ``id``), one official six-way ``category``, ``question``, four
choices, and a single-letter answer.  The frozen prompt is multiple choice with
``Answer:`` as the raw-tokenized probe marker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .ruler_recall import atomic_write_json, atomic_write_jsonl, read_jsonl

CASE_SCHEMA = "kv-transfer-longbench-v2-case/v1"
RESULT_SCHEMA = "kv-transfer-longbench-v2-result/v1"
REPORT_SCHEMA = "kv-transfer-longbench-v2-report/v1"
UPSTREAM_DATASET = "THUDM/LongBench-v2"
UPSTREAM_REVISION = "a8696f4b2243f9b30fcaaf5a7dab86bff0b9fc24"
CATEGORIES = ("single-document QA", "multi-document QA", "long in-context learning", "long-dialogue history", "code repository understanding", "long structured data understanding")
CHOICE_RE = re.compile(r"\b([ABCD])\b", re.I)


def stable_json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def build_prompt(row: Mapping[str, Any]) -> tuple[str, str]:
    q = row.get("question")
    choices = row.get("choices") or row.get("options")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("row question must be a non-empty string")
    if isinstance(choices, Mapping):
        choices = [choices.get(k) for k in "ABCD"]
    if not (isinstance(choices, list) and len(choices) == 4 and all(isinstance(x, str) and x for x in choices)):
        raise ValueError("row choices/options must provide non-empty A/B/C/D strings")
    prefix = (
        "You are answering a LongBench v2 multiple-choice task.\n"
        "Choose exactly one option. Return only A, B, C, or D.\n\n"
        f"Question:\n{q.strip()}\n\n"
        f"A. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n\nAnswer:"
    )
    return prefix, " "


def _answer(row: Mapping[str, Any]) -> str:
    value = row.get("answer")
    if isinstance(value, str) and value.strip().upper() in set("ABCD"):
        return value.strip().upper()
    raise ValueError("row answer must be one of A/B/C/D")


def _row_id(row: Mapping[str, Any]) -> str:
    value = row.get("_id", row.get("id"))
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    raise ValueError("row must contain string/int _id or id")


def _category(row: Mapping[str, Any]) -> str:
    value = row.get("category")
    if value not in CATEGORIES:
        raise ValueError(f"row category must be one of official categories: {CATEGORIES}")
    return str(value)


def _tok_len(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=True)
    if not isinstance(ids, list):
        ids = list(ids)
    return len(ids)


def make_case(row: Mapping[str, Any], *, source_tokenizer: Any, target_tokenizer: Any) -> dict[str, Any]:
    rid = _row_id(row); cat = _category(row); prefix, probe = build_prompt(row)
    source_tokens = _tok_len(source_tokenizer, prefix + probe)
    target_tokens = _tok_len(target_tokenizer, prefix + probe)
    if source_tokens > 65536 or target_tokens > 65536:
        raise ValueError(f"{rid}: tokenized length exceeds 64K")
    if source_tokens <= 8192 and target_tokens <= 8192:
        length_bucket = "short"
    elif source_tokens <= 32768 and target_tokens <= 32768:
        length_bucket = "medium"
    else:
        length_bucket = "long"
    return {"schema_version": CASE_SCHEMA, "id": rid, "category": cat, "prefix": prefix, "probe": probe, "expected_answer": _answer(row), "source_token_count": source_tokens, "target_token_count": target_tokens, "length_bucket": length_bucket, "provenance": {"dataset": UPSTREAM_DATASET, "revision": UPSTREAM_REVISION, "selection": "outcome-blind deterministic balanced by category and length bucket", "row_sha256": stable_json_sha256(row)}}


def freeze_sample(rows: Sequence[Mapping[str, Any]], *, source_tokenizer: Any, target_tokenizer: Any, seed: int = 20260819, per_category: int = 10) -> list[dict[str, Any]]:
    cases = [make_case(r, source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer) for r in rows]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases: by_cat[c["category"]].append(c)
    selected: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for cat in CATEGORIES:
        pool = by_cat.get(cat, [])
        if len(pool) < per_category:
            raise ValueError(f"category {cat!r} has {len(pool)} eligible rows, need {per_category}")
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in sorted(pool, key=lambda x: x["id"]): buckets[c["length_bucket"]].append(c)
        ordered = []
        for bucket in ("short", "medium", "long"):
            part = buckets.get(bucket, []); rng.shuffle(part); ordered.extend(part)
        selected.extend(sorted(ordered[:per_category], key=lambda x: (x["length_bucket"], x["id"])))
    return selected


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if len(cases) != 60: raise ValueError("LongBench v2 frozen sample must contain exactly 60 cases")
    counts = Counter(c.get("category") for c in cases)
    if any(counts.get(cat, 0) != 10 for cat in CATEGORIES): raise ValueError("sample must contain exactly 10 cases per official category")
    seen=set()
    for c in cases:
        if c.get("schema_version") != CASE_SCHEMA: raise ValueError("invalid case schema")
        if c.get("id") in seen: raise ValueError("duplicate case id")
        seen.add(c.get("id"))
        if c.get("expected_answer") not in set("ABCD"): raise ValueError("invalid expected answer")
        if c.get("source_token_count", 65537) > 65536 or c.get("target_token_count", 65537) > 65536: raise ValueError("case exceeds 64K")


def write_freeze(cases: Sequence[Mapping[str, Any]], out_dir: Path, *, seed: int, per_category: int) -> None:
    validate_cases(cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(out_dir / "cases.jsonl", cases)
    ids = [c["id"] for c in cases]
    manifest = {"schema_version": "kv-transfer-longbench-v2-freeze/v1", "dataset": UPSTREAM_DATASET, "revision": UPSTREAM_REVISION, "seed": seed, "per_category": per_category, "case_count": len(cases), "ids": ids, "cases_sha256": stable_json_sha256(list(cases)), "ids_sha256": stable_json_sha256(ids)}
    atomic_write_json(out_dir / "manifest.json", manifest)


def extract_answer(text: str) -> str | None:
    m = CHOICE_RE.search(text.strip())
    return m.group(1).upper() if m else None


def score_results(cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *, bootstrap_seed: int = 20260819, bootstrap_samples: int = 2000) -> dict[str, Any]:
    validate_cases(cases)
    expected = {str(c["id"]): c for c in cases}
    by = {(str(r.get("case_id")), str(r.get("variant"))): r for r in rows}
    variants = sorted({v for _, v in by})
    per_variant = {}
    for v in variants:
        total=correct=mal=0
        for cid,c in expected.items():
            r=by.get((cid,v))
            if r is None: raise ValueError(f"missing result for {cid}/{v}")
            ans = r.get("answer") or extract_answer(str(r.get("generated_text", "")))
            total += 1; mal += ans not in set("ABCD"); correct += ans == c["expected_answer"]
        per_variant[v] = {"total": total, "correct": correct, "accuracy": correct/total, "malformed": mal}
    diffs=[]
    if "mapped" in variants and "target_native" in variants:
        pairs=[((by[(cid,"mapped")].get("answer") or extract_answer(str(by[(cid,"mapped")].get("generated_text","")))) == c["expected_answer"], (by[(cid,"target_native")].get("answer") or extract_answer(str(by[(cid,"target_native")].get("generated_text","")))) == c["expected_answer"]) for cid,c in expected.items()]
        rng=random.Random(bootstrap_seed)
        for _ in range(bootstrap_samples):
            sample=[pairs[rng.randrange(len(pairs))] for _ in pairs]
            diffs.append(sum(int(a)-int(b) for a,b in sample)/len(sample))
    ci = [None, None] if not diffs else [sorted(diffs)[int(.025*len(diffs))], sorted(diffs)[int(.975*len(diffs))-1]]
    disagreements=[cid for cid in expected if "mapped" in variants and "target_native" in variants and (by[(cid,"mapped")].get("answer") or extract_answer(str(by[(cid,"mapped")].get("generated_text","")))) != (by[(cid,"target_native")].get("answer") or extract_answer(str(by[(cid,"target_native")].get("generated_text",""))))]
    def slice_acc(field: str) -> dict[str, Any]:
        out={}
        for value in sorted({str(c[field]) for c in expected.values()}):
            ids=[cid for cid,c in expected.items() if str(c[field])==value]
            out[value]={v: sum(((by[(cid,v)].get("answer") or extract_answer(str(by[(cid,v)].get("generated_text","")))) == expected[cid]["expected_answer"]) for cid in ids)/len(ids) for v in variants}
        return out
    return {"schema_version": REPORT_SCHEMA, "case_count": len(cases), "variants": per_variant, "mapped_minus_native_bootstrap_ci": ci, "disagreements": disagreements, "category_slices": slice_acc("category"), "length_slices": slice_acc("length_bucket")}


def main(argv: Sequence[str] | None = None) -> int:
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd", required=True)
    fr=sub.add_parser("freeze"); fr.add_argument("--out-dir", type=Path, required=True); fr.add_argument("--source-tokenizer", required=True); fr.add_argument("--target-tokenizer", required=True); fr.add_argument("--seed", type=int, default=20260819); fr.add_argument("--per-category", type=int, default=10)
    sc=sub.add_parser("score"); sc.add_argument("--cases", type=Path, required=True); sc.add_argument("--results", type=Path, required=True); sc.add_argument("--report", type=Path, required=True)
    a=p.parse_args(argv)
    if a.cmd == "freeze":
        try:
            from datasets import load_dataset
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise SystemExit(f"freeze requires datasets and transformers: {exc}") from exc
        ds = load_dataset(UPSTREAM_DATASET, split="test", revision=UPSTREAM_REVISION)
        source_tok = AutoTokenizer.from_pretrained(a.source_tokenizer, trust_remote_code=False)
        target_tok = AutoTokenizer.from_pretrained(a.target_tokenizer, trust_remote_code=False)
        cases = freeze_sample(list(ds), source_tokenizer=source_tok, target_tokenizer=target_tok, seed=a.seed, per_category=a.per_category)
        write_freeze(cases, a.out_dir, seed=a.seed, per_category=a.per_category)
        return 0
    if a.cmd == "score": atomic_write_json(a.report, score_results(read_jsonl(a.cases), read_jsonl(a.results))); return 0
    raise AssertionError(a.cmd)

if __name__ == "__main__": raise SystemExit(main())
