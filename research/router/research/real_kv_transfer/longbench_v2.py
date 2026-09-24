"""Focused LongBench v2 60-item multiple-choice pilot workflow.

Public CLI:
  python -m research.real_kv_transfer.longbench_v2 freeze ...
  python -m research.real_kv_transfer.longbench_v2 run ...   # GPU path, not used by tests
  python -m research.real_kv_transfer.longbench_v2 score ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .ruler_recall import atomic_write_json, atomic_write_jsonl, read_jsonl

CASE_SCHEMA = "kv-transfer-longbench-v2-case/v2"
RESULT_SCHEMA = "kv-transfer-longbench-v2-result/v2"
REPORT_SCHEMA = "kv-transfer-longbench-v2-report/v2"
UPSTREAM_DATASET = "THUDM/LongBench-v2"
DEFAULT_UPSTREAM_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
MAX_CONTEXT_TOKENS = 65_536
MAX_SUPPORTED_CONTEXT_TOKENS = 131_072
SHORT_CONTEXT_TOKENS = 32_768
DEFAULT_SEED = 20260819
PILOT_CASE_COUNT = 60
CATEGORIES = (
    "Single-Document QA",
    "Multi-Document QA",
    "Long In-context Learning",
    "Long-dialogue History Understanding",
    "Code Repository Understanding",
    "Long Structured Data Understanding",
)
CATEGORY_ALIASES = {c.casefold(): c for c in CATEGORIES} | {
    "single_document_qa": CATEGORIES[0],
    "multi_document_qa": CATEGORIES[1],
    "long_in_context_learning": CATEGORIES[2],
    "long_dialogue_history": CATEGORIES[3],
    "code_repository_understanding": CATEGORIES[4],
    "long_structured_data_understanding": CATEGORIES[5],
}
VARIANTS = ("target_native", "direct", "mapped", "optimized_mapped")
CHOICE_RE = re.compile(r"(?:^|[^A-Za-z])([ABCD])(?:[^A-Za-z]|$)", re.I | re.S)


@dataclass(frozen=True)
class ExclusionCaseFile:
    path: Path
    cases: tuple[Mapping[str, Any], ...]
    raw_sha256: str


def stable_json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_exclusion_case_files(paths: Sequence[Path]) -> list[ExclusionCaseFile]:
    """Read and bind exclusion freezes, rejecting ambiguous duplicate IDs."""
    files: list[ExclusionCaseFile] = []
    seen_ids: set[str] = set()
    for path in paths:
        raw = path.read_bytes()
        cases = read_jsonl(path)
        if path.read_bytes() != raw:
            raise ValueError(f"exclusion file changed while being read: {path}")
        validate_cases(cases)
        ids = {str(case["id"]) for case in cases}
        overlap = seen_ids & ids
        if overlap:
            raise ValueError(f"duplicate case IDs across exclusion files: {sorted(overlap)}")
        seen_ids.update(ids)
        files.append(
            ExclusionCaseFile(
                path=path,
                cases=tuple(cases),
                raw_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    return files


def build_prompt(row: Mapping[str, Any]) -> tuple[str, str]:
    q = row.get("question") or row.get("input")
    context = row.get("context") or row.get("evidence") or row.get("passage") or ""
    choices = row.get("choices") or row.get("options")
    if choices is None and all(f"choice_{k}" in row for k in "ABCD"):
        choices = {k: row[f"choice_{k}"] for k in "ABCD"}
    if not isinstance(q, str) or not q.strip():
        raise ValueError("row question/input must be a non-empty string")
    if isinstance(choices, Mapping):
        choices = [choices.get(k) for k in "ABCD"]
    if not (isinstance(choices, list) and len(choices) == 4 and all(isinstance(x, str) and x.strip() for x in choices)):
        raise ValueError("row choices/options must provide non-empty A/B/C/D strings")
    validated_choices = cast(list[str], choices)
    evidence = f"Evidence:\n{str(context).strip()}\n\n" if str(context).strip() else ""
    prompt = (
        "You are answering a LongBench v2 multiple-choice task.\n"
        "Choose exactly one option. Return only A, B, C, or D.\n\n"
        f"{evidence}Question:\n{q.strip()}\n\n"
        f"A. {validated_choices[0].strip()}\nB. {validated_choices[1].strip()}\nC. {validated_choices[2].strip()}\nD. {validated_choices[3].strip()}\n\nAnswer:"
    )
    return prompt, " "


def extract_answer(text: str) -> str | None:
    tail_match = re.search(r"answer\s*[:\-]?\s*([ABCD])\b", text, re.I)
    if tail_match:
        return tail_match.group(1).upper()
    stripped = text.strip().upper()
    if stripped[:1] in set("ABCD"):
        return stripped[0]
    m = CHOICE_RE.search(text)
    return m.group(1).upper() if m else None


def _answer(row: Mapping[str, Any]) -> str:
    value = row.get("answer")
    if isinstance(value, int) and 0 <= value <= 3:
        return "ABCD"[value]
    if isinstance(value, str):
        value = value.strip().upper()
        if value in set("ABCD"):
            return value
        if value in {"0", "1", "2", "3"}:
            return "ABCD"[int(value)]
    raise ValueError("row answer must be one of A/B/C/D or 0..3")


def _row_id(row: Mapping[str, Any]) -> str:
    value = row.get("_id", row.get("id", row.get("uid")))
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    raise ValueError("row must contain string/int _id, id, or uid")


def _category(row: Mapping[str, Any]) -> str:
    raw = row.get("category", row.get("domain"))
    if isinstance(raw, str):
        key = raw.strip().casefold()
        if key in CATEGORY_ALIASES:
            return CATEGORY_ALIASES[key]
    raise ValueError(f"row category/domain must map to one of official categories: {CATEGORIES}")


def _encode_for_eligibility(tokenizer: Any, text: str, *, max_context_tokens: int) -> list[int]:
    """Encode at most the configured limit plus one sentinel token.

    Retained prompts are not truncated because their returned length is at
    most ``max_context_tokens``.  Oversized upstream contexts stop at one
    sentinel token beyond the cap, avoiding model-limit warnings and large
    temporary token arrays solely to reject the row.
    """
    try:
        ids = tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_context_tokens + 1,
        )
    except TypeError:
        ids = tokenizer.encode(text, add_special_tokens=True)
    return list(ids) if not isinstance(ids, list) else ids


def _would_truncate(tokenizer: Any, text: str, full_len: int) -> bool:
    max_len = getattr(tokenizer, "model_max_length", None)
    if isinstance(max_len, int) and 0 < max_len < 10**9 and full_len > max_len:
        return True
    return False


def make_case(
    row: Mapping[str, Any],
    *,
    source_tokenizer: Any,
    target_tokenizer: Any,
    dataset_revision: str,
    seed: int,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> dict[str, Any]:
    if not 0 < max_context_tokens <= MAX_SUPPORTED_CONTEXT_TOKENS:
        raise ValueError(f"max_context_tokens must be between 1 and {MAX_SUPPORTED_CONTEXT_TOKENS}")
    rid = _row_id(row)
    cat = _category(row)
    prefix, probe = build_prompt(row)
    full_text = prefix + probe
    s_ids = _encode_for_eligibility(source_tokenizer, full_text, max_context_tokens=max_context_tokens)
    t_ids = _encode_for_eligibility(target_tokenizer, full_text, max_context_tokens=max_context_tokens)
    if len(s_ids) > max_context_tokens or len(t_ids) > max_context_tokens:
        raise ValueError(f"{rid}: tokenized length exceeds {max_context_tokens} tokens")
    if _would_truncate(source_tokenizer, full_text, len(s_ids)) or _would_truncate(target_tokenizer, full_text, len(t_ids)):
        raise ValueError(f"{rid}: tokenizer would truncate fully formatted evidence")
    # Split the configured exact-fit range at 32K so both strata are meaningful
    # for LongBench v2, whose nominal "short" examples commonly exceed 8K.
    length_bucket = "short" if max(len(s_ids), len(t_ids)) <= SHORT_CONTEXT_TOKENS else "medium"
    return {
        "schema_version": CASE_SCHEMA,
        "id": rid,
        "category": cat,
        "prefix": prefix,
        "probe": probe,
        "prompt_sha256": text_sha256(full_text),
        "expected_answer": _answer(row),
        "source_token_count": len(s_ids),
        "target_token_count": len(t_ids),
        "max_context_tokens": max_context_tokens,
        "length_bucket": length_bucket,
        "upstream_length": row.get("length"),
        "provenance": {"dataset": UPSTREAM_DATASET, "dataset_revision": dataset_revision, "seed": seed, "row_sha256": stable_json_sha256(row)},
    }


def freeze_sample(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_tokenizer: Any,
    target_tokenizer: Any,
    seed: int = DEFAULT_SEED,
    per_category: int = 10,
    dataset_revision: str = DEFAULT_UPSTREAM_REVISION,
    exclude_case_ids: set[str] | None = None,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> list[dict[str, Any]]:
    if not 0 < max_context_tokens <= MAX_SUPPORTED_CONTEXT_TOKENS:
        raise ValueError(f"max_context_tokens must be between 1 and {MAX_SUPPORTED_CONTEXT_TOKENS}")
    excluded_ids = exclude_case_ids or set()
    eligible: list[dict[str, Any]] = []
    deferred_long: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    def add_if_eligible(r: Mapping[str, Any]) -> bool:
        try:
            eligible.append(
                make_case(
                    r,
                    source_tokenizer=source_tokenizer,
                    target_tokenizer=target_tokenizer,
                    dataset_revision=dataset_revision,
                    seed=seed,
                    max_context_tokens=max_context_tokens,
                )
            )
            return True
        except ValueError as exc:
            if "tokenized length exceeds" in str(exc) or "truncate" in str(exc):
                return False
            raise
    for r in rows:
        if _row_id(r) in excluded_ids:
            continue
        # Tokenize the upstream short/medium strata first. Extremely large
        # upstream `long` rows are considered only as a deterministic fallback
        # for categories that otherwise cannot supply ten exact-fit examples.
        if str(r.get("length", "")).strip().casefold() == "long":
            deferred_long[_category(r)].append(r)
        else:
            add_if_eligible(r)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in eligible:
        by_cat[c["category"]].append(c)
    for cat in CATEGORIES:
        if len(by_cat[cat]) >= per_category:
            continue
        fallback = sorted(
            (
                row
                for row in deferred_long.get(cat, [])
                if len(str(row.get("context", row.get("evidence", row.get("passage", "")))))
                <= max_context_tokens * 4
            ),
            key=lambda r: (len(str(r.get("context", r.get("evidence", r.get("passage", ""))))), _row_id(r)),
        )
        for r in fallback:
            if add_if_eligible(r):
                by_cat[cat].append(eligible[-1])
            if len(by_cat[cat]) >= per_category:
                break
    rng = random.Random(seed)
    # `per_category` is the preferred balanced quota.  The pinned upstream
    # dataset can contain fewer than ten exact-fit examples in one
    # category (notably Code Repository Understanding).  Preserve the frozen
    # 60-item pilot by redistributing only the unavoidable shortfall, one item
    # per other category per round, rather than truncating benchmark evidence.
    quotas = {cat: min(per_category, len(by_cat.get(cat, []))) for cat in CATEGORIES}
    remaining = per_category * len(CATEGORIES) - sum(quotas.values())
    while remaining:
        advanced = False
        for cat in CATEGORIES:
            if quotas[cat] >= len(by_cat.get(cat, [])):
                continue
            quotas[cat] += 1
            remaining -= 1
            advanced = True
            if not remaining:
                break
        if not advanced:
            available = sum(len(by_cat.get(cat, [])) for cat in CATEGORIES)
            raise ValueError(
                f"only {available} exact-fit rows remain after {max_context_tokens}-token/no-truncation filtering; "
                f"need {per_category * len(CATEGORIES)}"
            )

    selected: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        # Freeze a useful, reproducible exact-token short/medium mix.
        short = sorted((x for x in by_cat.get(cat, []) if x["length_bucket"] == "short"), key=lambda x: x["id"])
        medium = sorted((x for x in by_cat.get(cat, []) if x["length_bucket"] == "medium"), key=lambda x: x["id"])
        rng.shuffle(short)
        rng.shuffle(medium)
        quota = quotas[cat]
        short_count = min(5, len(short), quota)
        medium_count = min(quota - short_count, len(medium))
        chosen = short[:short_count] + medium[:medium_count]
        if len(chosen) < quota:
            chosen.extend(short[short_count : short_count + quota - len(chosen)])
        if len(chosen) < quota:
            raise ValueError(
                f"category {cat!r} has only {len(chosen)} eligible short/medium rows "
                f"after {max_context_tokens}-token/no-truncation filtering, need {quota}"
            )
        selected.extend(sorted(chosen, key=lambda x: x["id"]))
    return selected


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if len(cases) != PILOT_CASE_COUNT:
        raise ValueError(f"LongBench v2 frozen sample must contain exactly {PILOT_CASE_COUNT} cases")
    counts = Counter(c.get("category") for c in cases)
    if any(counts.get(cat, 0) == 0 for cat in CATEGORIES):
        raise ValueError("sample must contain every official category")
    seen: set[str] = set()
    for c in cases:
        if c.get("category") not in CATEGORIES:
            raise ValueError("invalid official category")
        cid = str(c.get("id"))
        if cid in seen:
            raise ValueError("duplicate case id")
        seen.add(cid)
        if c.get("expected_answer") not in set("ABCD"):
            raise ValueError("invalid expected answer")
        try:
            case_limit = int(c.get("max_context_tokens", MAX_CONTEXT_TOKENS))
            source_count = int(c["source_token_count"])
            target_count = int(c["target_token_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("case has invalid token counts or context limit") from exc
        if not 0 < case_limit <= MAX_SUPPORTED_CONTEXT_TOKENS:
            raise ValueError(f"case context limit exceeds supported maximum {MAX_SUPPORTED_CONTEXT_TOKENS}")
        if source_count < 0 or target_count < 0 or source_count > case_limit or target_count > case_limit:
            raise ValueError("case exceeds its declared context limit")
        if not c.get("prompt_sha256"):
            raise ValueError("case missing prompt hash")


def write_freeze(
    cases: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    seed: int,
    per_category: int,
    dataset_revision: str,
    exclusion_cases: Sequence[Mapping[str, Any]] | None = None,
    exclusion_case_files: Sequence[ExclusionCaseFile] | None = None,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> None:
    if not 0 < max_context_tokens <= MAX_SUPPORTED_CONTEXT_TOKENS:
        raise ValueError(f"max_context_tokens must be between 1 and {MAX_SUPPORTED_CONTEXT_TOKENS}")
    validate_cases(cases)
    if any(int(c.get("max_context_tokens", MAX_CONTEXT_TOKENS)) != max_context_tokens for c in cases):
        raise ValueError("case context limit does not match freeze context limit")
    if exclusion_cases is not None and exclusion_case_files is not None:
        raise ValueError("provide exclusion_cases or exclusion_case_files, not both")
    exclusion_files = list(exclusion_case_files or [])
    if exclusion_files:
        exclusion_cases = [case for exclusion_file in exclusion_files for case in exclusion_file.cases]
        seen_ids: set[str] = set()
        for exclusion_file in exclusion_files:
            if hashlib.sha256(exclusion_file.path.read_bytes()).hexdigest() != exclusion_file.raw_sha256:
                raise ValueError(f"exclusion file changed after validation: {exclusion_file.path}")
            validate_cases(exclusion_file.cases)
            file_ids = {str(case["id"]) for case in exclusion_file.cases}
            overlap = seen_ids & file_ids
            if overlap:
                raise ValueError(f"duplicate case IDs across exclusion files: {sorted(overlap)}")
            seen_ids.update(file_ids)
    exclusion_ids: list[str] = []
    if exclusion_cases is not None:
        if not exclusion_files:
            validate_cases(exclusion_cases)
        exclusion_ids = [str(c["id"]) for c in exclusion_cases]
        overlap = set(exclusion_ids) & {str(c["id"]) for c in cases}
        if overlap:
            raise ValueError(f"new freeze overlaps excluded cases: {sorted(overlap)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(out_dir / "cases.jsonl", cases)
    ids = [c["id"] for c in cases]
    counts = Counter(c["category"] for c in cases)
    manifest = {"schema_version": "kv-transfer-longbench-v2-freeze/v2", "dataset": UPSTREAM_DATASET, "dataset_revision": dataset_revision, "seed": seed, "preferred_per_category": per_category, "max_context_tokens": max_context_tokens, "exact_fit_long_fallback_max_characters": max_context_tokens * 4, "length_bucket_thresholds": {"short_max_tokens": SHORT_CONTEXT_TOKENS, "medium_max_tokens": max_context_tokens}, "category_counts": dict(sorted(counts.items())), "category_exact_fit_shortfalls": {cat: per_category - counts[cat] for cat in CATEGORIES if counts[cat] < per_category}, "case_count": len(cases), "ids": ids, "cases_sha256": stable_json_sha256(list(cases)), "ids_sha256": stable_json_sha256(ids)}
    if exclusion_cases is not None:
        unique_exclusion_ids = sorted(set(exclusion_ids))
        manifest.update(
            {
                "exclusion_case_count": len(exclusion_cases),
                "exclusion_cases_sha256": stable_json_sha256(list(exclusion_cases)),
                "exclusion_ids_sha256": stable_json_sha256(exclusion_ids),
                "exclusion_unique_case_count": len(unique_exclusion_ids),
                "exclusion_unique_ids_sha256": stable_json_sha256(unique_exclusion_ids),
            }
        )
    if exclusion_files:
        manifest["exclusion_files"] = [
            {
                "path": str(exclusion_file.path),
                "case_count": len(exclusion_file.cases),
                "raw_sha256": exclusion_file.raw_sha256,
                "stable_sha256": stable_json_sha256(list(exclusion_file.cases)),
                "ids_sha256": stable_json_sha256([str(case["id"]) for case in exclusion_file.cases]),
            }
            for exclusion_file in exclusion_files
        ]
    atomic_write_json(out_dir / "manifest.json", manifest)


def _answer_for(row: Mapping[str, Any]) -> str | None:
    ans = row.get("answer")
    return ans if ans in set("ABCD") else extract_answer(str(row.get("generated_text", "")))


def score_results(cases: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *, bootstrap_seed: int = DEFAULT_SEED, bootstrap_samples: int = 2000) -> dict[str, Any]:
    validate_cases(cases)
    expected = {str(c["id"]): c for c in cases}
    by = {(str(r.get("case_id")), str(r.get("variant"))): r for r in rows}
    present_variants = [v for v in VARIANTS if any(k[1] == v for k in by)]
    per_variant: dict[str, Any] = {}
    correctness: dict[tuple[str, str], bool] = {}
    for v in present_variants:
        total = correct = malformed = 0
        for cid, c in expected.items():
            r = by.get((cid, v))
            if r is None:
                raise ValueError(f"missing result for {cid}/{v}")
            ans = _answer_for(r)
            total += 1
            malformed += ans not in set("ABCD")
            ok = ans == c["expected_answer"]
            correct += ok
            correctness[(cid, v)] = ok
        per_variant[v] = {"total": total, "correct": correct, "accuracy": correct / total, "malformed": malformed, "malformed_rate": malformed / total, "truncation_rate": sum(bool(by[(cid, v)].get("truncated")) for cid in expected) / total}
    def delta(a: str, b: str) -> float | None:
        if a not in present_variants or b not in present_variants:
            return None
        return per_variant[a]["accuracy"] - per_variant[b]["accuracy"]
    opt_diffs: list[float] = []
    mapped_diffs: list[float] = []
    rng = random.Random(bootstrap_seed)
    if "optimized_mapped" in present_variants and "target_native" in present_variants:
        pairs = [(correctness[(cid, "optimized_mapped")], correctness[(cid, "target_native")]) for cid in expected]
        for _ in range(bootstrap_samples):
            sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            opt_diffs.append(sum(int(a) - int(b) for a, b in sample) / len(sample))
    if "mapped" in present_variants and "target_native" in present_variants:
        pairs = [(correctness[(cid, "mapped")], correctness[(cid, "target_native")]) for cid in expected]
        for _ in range(bootstrap_samples):
            sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            mapped_diffs.append(sum(int(a) - int(b) for a, b in sample) / len(sample))
    def ci_for(values: list[float]) -> list[float | None]:
        s = sorted(values)
        return [None, None] if not s else [s[int(.025 * len(s))], s[max(0, int(.975 * len(s)) - 1)]]
    ci = ci_for(opt_diffs)
    mapped_ci = ci_for(mapped_diffs)
    disagreements = []
    for cid, case in expected.items():
        answers = {v: (_answer_for(by[(cid, v)]) if (cid, v) in by else None) for v in present_variants}
        if len(set(answers.values())) > 1:
            disagreements.append({
                "case_id": cid,
                "category": case.get("category"),
                "length_bucket": case.get("length_bucket"),
                "expected_answer": case.get("expected_answer"),
                "answers": answers,
                "correct": {v: correctness[(cid, v)] for v in present_variants},
            })
    def slice_acc(field: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for value in sorted({str(c[field]) for c in expected.values()}):
            ids = [cid for cid, c in expected.items() if str(c[field]) == value]
            out[value] = {v: sum(correctness[(cid, v)] for cid in ids) / len(ids) for v in present_variants}
        return out
    return {"schema_version": REPORT_SCHEMA, "case_count": len(cases), "selection_seed": next(iter(expected.values())).get("provenance", {}).get("seed"), "dataset_revision": next(iter(expected.values())).get("provenance", {}).get("dataset_revision"), "category_counts": dict(sorted(Counter(str(c["category"]) for c in expected.values()).items())), "length_counts": dict(sorted(Counter(str(c["length_bucket"]) for c in expected.values()).items())), "variants": per_variant, "mapped_minus_native_bootstrap_ci": mapped_ci, "optimized_minus_native": delta("optimized_mapped", "target_native"), "optimized_minus_native_bootstrap_ci": ci, "improvement_over_direct": delta("optimized_mapped", "direct"), "improvement_over_mapped": delta("optimized_mapped", "mapped"), "disagreements": disagreements, "category_slices": slice_acc("category"), "length_slices": slice_acc("length_bucket")}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LongBench v2 60-item KV-transfer pilot. GPU work only happens in `run`.")
    sub = p.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("freeze", help="download pinned THUDM/LongBench-v2 and write frozen 60-case sample")
    fr.add_argument("--dataset-revision", required=True, help="explicit THUDM/LongBench-v2 revision or commit")
    fr.add_argument("--out-dir", type=Path, required=True)
    fr.add_argument("--source-tokenizer", required=True)
    fr.add_argument("--target-tokenizer", required=True)
    fr.add_argument("--source-revision", required=True)
    fr.add_argument("--target-revision", required=True)
    fr.add_argument("--seed", type=int, default=DEFAULT_SEED)
    fr.add_argument("--per-category", type=int, default=10)
    fr.add_argument("--max-context-tokens", type=int, default=MAX_CONTEXT_TOKENS)
    fr.add_argument(
        "--exclude-cases",
        type=Path,
        action="append",
        default=[],
        help="previously frozen cases.jsonl whose IDs must be excluded; repeat for multiple freezes",
    )
    sc = sub.add_parser("score", help="score raw per-example results, no LLM judge")
    sc.add_argument("--cases", type=Path, required=True)
    sc.add_argument("--results", type=Path, required=True)
    sc.add_argument("--report", type=Path, required=True)
    sc.add_argument("--bootstrap-seed", type=int, default=DEFAULT_SEED)
    sc.add_argument("--bootstrap-samples", type=int, default=2000)
    run = sub.add_parser("run", help="run target_native/direct/mapped/optimized_mapped on split GPUs")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--results", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--residual-checkpoint", type=Path, default=None)
    run.add_argument("--residual-scale", type=float, default=None)
    run.add_argument("--source-device", default=None)
    run.add_argument("--target-device", default=None)
    run.add_argument("--max-new-tokens", type=int, default=1)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "freeze":
        if args.per_category != 10:
            raise SystemExit("LongBench v2 pilot freezes exactly --per-category 10")
        if not 0 < args.max_context_tokens <= MAX_SUPPORTED_CONTEXT_TOKENS:
            raise SystemExit(f"--max-context-tokens must be between 1 and {MAX_SUPPORTED_CONTEXT_TOKENS}")
        exclusion_files = read_exclusion_case_files(args.exclude_cases)
        exclusion_cases = [case for exclusion_file in exclusion_files for case in exclusion_file.cases]
        from datasets import load_dataset
        from transformers import AutoTokenizer
        ds = load_dataset(UPSTREAM_DATASET, split="train", revision=args.dataset_revision)
        source_tok = AutoTokenizer.from_pretrained(args.source_tokenizer, revision=args.source_revision, trust_remote_code=False, use_fast=True)
        target_tok = AutoTokenizer.from_pretrained(args.target_tokenizer, revision=args.target_revision, trust_remote_code=False, use_fast=True)
        excluded_ids = {str(c["id"]) for c in exclusion_cases} or None
        cases = freeze_sample(list(ds), source_tokenizer=source_tok, target_tokenizer=target_tok, seed=args.seed, per_category=10, dataset_revision=args.dataset_revision, exclude_case_ids=excluded_ids, max_context_tokens=args.max_context_tokens)
        write_freeze(cases, args.out_dir, seed=args.seed, per_category=10, dataset_revision=args.dataset_revision, exclusion_case_files=exclusion_files or None, max_context_tokens=args.max_context_tokens)
        return 0
    if args.cmd == "score":
        atomic_write_json(args.report, score_results(read_jsonl(args.cases), read_jsonl(args.results), bootstrap_seed=args.bootstrap_seed, bootstrap_samples=args.bootstrap_samples))
        return 0
    if args.cmd == "run":
        from .longbench_v2_runner import run_from_pipeline
        run_from_pipeline(config_path=args.config, run_dir=args.run_dir, cases_path=args.cases, results_path=args.results, source_device=args.source_device, target_device=args.target_device, residual_checkpoint=args.residual_checkpoint, residual_scale=args.residual_scale, max_new_tokens=args.max_new_tokens)
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
