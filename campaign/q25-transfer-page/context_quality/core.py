"""Controlled context-quality protocol for the Qwen2.5 transfer page.

CPU-only preparation, planning, scoring, and reporting live here. Model execution is
intentionally delegated to campaign/q25-full-benchmark/runner.py and kvt_factory.py.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LENGTHS = (2048, 8192, 16384, 32768, 65536, 131072)
OFFICIAL_RULER_LENGTHS = frozenset((8192, 16384))
ARMS = ("native-3b", "native-7b", "transfer-3b-72b", "native-72b")
CASE_SCHEMA = "q25-context-quality-case-v1"
SCORE_SCHEMA = "q25-context-quality-score-v1"
PLAN_SCHEMA = "q25-context-quality-plan-v1"
UPSTREAM_RULER = {
    "repository": "https://github.com/NVIDIA/RULER",
    "revision": "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a",
    "tasks": ["niah_single_2", "niah_multikey_1", "niah_multivalue", "niah_multiquery"],
}


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path: Path, *, include_source_lines: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
                if include_source_lines:
                    row["_source_line"] = number
                rows.append(row)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows))
    temporary.replace(path)


def _case_payload(*, case_id: str, task: str, prefix: str, probe: str, expected: Sequence[str],
                  context_length: int, benchmark_class: str, provenance: Mapping[str, Any]) -> dict[str, Any]:
    if benchmark_class not in {"official-ruler-compatible", "synthetic-extension"}:
        raise ValueError("invalid benchmark class")
    source = {
        "dataset": "ruler" if benchmark_class == "official-ruler-compatible" else "repository-needle-synthetic",
        "task": task,
        "context_length": context_length,
        "benchmark_class": benchmark_class,
        "official_ruler_compatible": benchmark_class == "official-ruler-compatible",
        "synthetic": benchmark_class == "synthetic-extension",
        "benchmark_claim_eligible": benchmark_class == "official-ruler-compatible",
        "provenance": dict(provenance),
        "expected_answer_atoms": list(expected),
    }
    payload = {
        "schema_version": CASE_SCHEMA, "id": case_id, "task": task,
        "prefix": prefix, "probe": probe, "expected": list(expected), "source": source,
    }
    payload["case_sha256"] = stable_hash({k: payload[k] for k in ("id", "task", "prefix", "probe", "expected")})
    return payload


def prepare_official_rows(rows: Sequence[Mapping[str, Any]], *, task: str, context_length: int,
                          source: str) -> list[dict[str, Any]]:
    """Import official RULER rows through the repository's pinned importer."""
    if context_length not in OFFICIAL_RULER_LENGTHS:
        raise ValueError(f"{context_length} is not an official RULER-compatible length in this suite")
    from research.router.research.real_kv_transfer.ruler_recall import import_ruler_rows, validate_cases

    imported = import_ruler_rows(rows, task=task, context_length=context_length, source=source)
    validate_cases(imported)
    output = []
    for row in imported:
        output.append(_case_payload(
            case_id=str(row["id"]), task=task, prefix=str(row["prefix"]), probe=str(row["probe"]),
            expected=[str(value) for value in row["expected_answer_atoms"]], context_length=context_length,
            benchmark_class="official-ruler-compatible",
            provenance={"upstream": UPSTREAM_RULER, "imported_case": row.get("provenance", {}), "source": source},
        ))
    return output


def synthetic_needle_cases(corpus: str, tokenizer: Any, *, lengths: Sequence[int] = LENGTHS,
                           cases_per_length: int = 20, seed: int = 25072) -> list[dict[str, Any]]:
    """Build deterministic repository-style needle cases, including 64K/128K extensions.

    The tokenizer must provide encode/decode. The same seeded corpus stream and case index
    are used at every length, so arms consume byte-identical prepared cases. These cases are
    always labeled synthetic and are never represented as official RULER measurements.
    """
    if cases_per_length < 1 or not corpus.strip():
        raise ValueError("non-empty corpus and positive cases_per_length required")
    corpus_ids = list(tokenizer.encode(corpus, add_special_tokens=False))
    if not corpus_ids:
        raise ValueError("corpus tokenized to zero tokens")
    rows: list[dict[str, Any]] = []
    for length in lengths:
        if length not in LENGTHS:
            raise ValueError(f"unsupported context length {length}")
        for index in range(cases_per_length):
            rng = random.Random(f"q25-context-quality:{seed}:{index}")
            answer = str(rng.randrange(10000000, 99999999))
            noun = ("passkey", "registry number", "verification code", "archive key")[index % 4]
            needle = f"The {noun} is {answer}.\n"
            question = f"What is the {noun}? Answer with only the number."
            needle_ids = list(tokenizer.encode(needle, add_special_tokens=False))
            probe_ids = list(tokenizer.encode("\n" + question, add_special_tokens=False))
            budget = length - len(needle_ids)
            if budget < 1:
                raise ValueError(f"length {length} cannot fit needle")
            offset = rng.randrange(len(corpus_ids))
            stream = (corpus_ids[offset:] + corpus_ids[:offset])
            repeats = (budget + len(stream) - 1) // len(stream)
            body = (stream * repeats)[:budget]
            depth = (0.1, 0.5, 0.9)[index % 3]
            insertion = int(len(body) * depth)
            prefix_ids = body[:insertion] + needle_ids + body[insertion:]
            prefix = tokenizer.decode(prefix_ids)
            probe = tokenizer.decode(probe_ids)
            case_id = f"q25-needle-synth-{length}-{index:04d}-{stable_hash([seed, index])[:10]}"
            rows.append(_case_payload(
                case_id=case_id, task="needle_retrieval", prefix=prefix, probe=probe,
                expected=[answer], context_length=length, benchmark_class="synthetic-extension",
                provenance={
                    "generator": "repository-compatible deterministic needle construction",
                    "repository_reference": "kvt/benchmarks/needle.py and kvt/benchmarks/needle2.py",
                    "seed": seed, "case_index": index, "depth": depth,
                    "requested_context_tokens": length, "actual_prefix_tokens": len(prefix_ids),
                    "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
                },
            ))
    return rows


def validate_case_matrix(cases: Sequence[Mapping[str, Any]]) -> None:
    ids = [str(case.get("id", "")) for case in cases]
    if not cases or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("cases must be non-empty with unique ids")
    for case in cases:
        source = case.get("source", {})
        length = source.get("context_length")
        klass = source.get("benchmark_class")
        if length not in LENGTHS:
            raise ValueError(f"{case['id']}: unsupported context length")
        if klass == "official-ruler-compatible" and length not in OFFICIAL_RULER_LENGTHS:
            raise ValueError(f"{case['id']}: official label used for synthetic extension length")
        if case.get("case_sha256") != stable_hash({k: case[k] for k in ("id", "task", "prefix", "probe", "expected")}):
            raise ValueError(f"{case['id']}: case hash mismatch")


def make_plan(cases: Sequence[Mapping[str, Any]], *, shards: int, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Return stable case-level shards. Every arm for a case stays on one shard."""
    validate_case_matrix(cases)
    if shards < 1 or not set(arms).issubset(ARMS):
        raise ValueError("invalid shard count or arms")
    assignments = []
    for case in sorted(cases, key=lambda item: str(item["id"])):
        shard = int(stable_hash(case["id"]), 16) % shards
        assignments.append({"case_id": case["id"], "case_sha256": case["case_sha256"], "shard": shard})
    return {
        "schema_version": PLAN_SCHEMA, "shards": shards, "arms": list(arms),
        "runner": "campaign/q25-full-benchmark/runner.py",
        "factory": "campaign/q25-full-benchmark/kvt_factory.py:build_runners",
        "transfer_contract": {"source": "q25-3B", "target": "q25-72B", "native_sink": 1, "native_window": 128},
        "resume_key": ["case_id", "arm"], "assignments": assignments,
        "cases_sha256": stable_hash([(row["case_id"], row["case_sha256"]) for row in assignments]),
    }


def shard_cases(cases: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], shard: int) -> list[Mapping[str, Any]]:
    selected = {row["case_id"] for row in plan["assignments"] if row["shard"] == shard}
    return [case for case in cases if case["id"] in selected]


def normalize_atoms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9._-]+", text.casefold())


def score_response(expected: Sequence[Any], response: str) -> dict[str, Any]:
    want = {str(value).strip().casefold() for value in expected}
    atoms = normalize_atoms(response)
    observed = set(re.findall(r"\d+", response)) if want and all(value.isdigit() for value in want) else set(atoms)
    found = want & observed
    hallucinated = observed - want
    recall = len(found) / len(want) if want else 0.0
    precision = len(found) / len(observed) if observed else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"exact_match": observed == want, "recall": recall, "precision": precision, "f1": f1,
            "missing_count": len(want - observed), "hallucinated_count": len(hallucinated)}


def score_results(cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    case_map = {case["id"]: case for case in cases}
    scored = []
    seen = set()
    for result in results:
        key = (result.get("case_id"), result.get("arm"))
        if key in seen or key[0] not in case_map or key[1] not in ARMS:
            raise ValueError(f"invalid or duplicate result {key}")
        seen.add(key)
        case = case_map[key[0]]
        if result.get("case_sha256") != case["case_sha256"]:
            raise ValueError(f"{key[0]}: result case hash mismatch")
        output = result.get("output", {})
        metrics = score_response(case["expected"], str(output.get("response", "")))
        scored.append({
            "schema_version": SCORE_SCHEMA, "case_id": case["id"], "arm": key[1],
            "task": case["task"], "context_length": case["source"]["context_length"],
            "benchmark_class": case["source"]["benchmark_class"], "case_sha256": case["case_sha256"],
            "generation_truncated": bool(output.get("generation_truncated", False)), **metrics,
        })
    return scored


def paired_bootstrap(rows: Sequence[Mapping[str, Any]], candidate: str, baseline: str = "native-72b",
                     *, metric: str = "f1", samples: int = 10000, seed: int = 25072) -> dict[str, Any]:
    by_case: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_case[str(row["case_id"])][str(row["arm"])] = float(row[metric])
    pairs = [(values[candidate], values[baseline]) for values in by_case.values() if candidate in values and baseline in values]
    if not pairs:
        raise ValueError("no paired rows")
    delta = sum(a - b for a, b in pairs) / len(pairs)
    rng = random.Random(seed)
    boot = []
    for _ in range(samples):
        draw = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        boot.append(sum(a - b for a, b in draw) / len(draw))
    boot.sort()
    lo = boot[int(0.025 * (samples - 1))]
    hi = boot[int(0.975 * (samples - 1))]
    return {"candidate": candidate, "baseline": baseline, "metric": metric, "n_pairs": len(pairs),
            "mean_delta": delta, "ci95": [lo, hi], "bootstrap_samples": samples, "seed": seed}


def analyze(scored: Sequence[Mapping[str, Any]], *, bootstrap_samples: int = 10000, seed: int = 25072) -> dict[str, Any]:
    groups: dict[tuple[str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[(str(row["benchmark_class"]), int(row["context_length"]), str(row["arm"]))].append(row)
    cells = []
    for (klass, length, arm), rows in sorted(groups.items()):
        cells.append({"benchmark_class": klass, "context_length": length, "arm": arm, "n": len(rows),
                      "f1": sum(float(row["f1"]) for row in rows) / len(rows),
                      "exact_match": sum(bool(row["exact_match"]) for row in rows) / len(rows),
                      "truncation_rate": sum(bool(row["generation_truncated"]) for row in rows) / len(rows)})
    comparisons = []
    for klass in sorted({str(row["benchmark_class"]) for row in scored}):
        for length in sorted({int(row["context_length"]) for row in scored if row["benchmark_class"] == klass}):
            subset = [row for row in scored if row["benchmark_class"] == klass and int(row["context_length"]) == length]
            for arm in ARMS[:-1]:
                try:
                    value = paired_bootstrap(subset, arm, samples=bootstrap_samples, seed=seed + length)
                except ValueError:
                    continue
                value.update(benchmark_class=klass, context_length=length)
                comparisons.append(value)
    return {"schema_version": "q25-context-quality-analysis-v1", "cells": cells, "paired_vs_native_72b": comparisons,
            "interpretation": {"official-ruler-compatible": "Eligible for RULER-compatible reporting if imported from pinned official rows.",
                               "synthetic-extension": "Repository-style stress test only; not an official RULER result."}}


def render_paper_markdown(analysis: Mapping[str, Any]) -> str:
    lines = ["# Qwen2.5 context-quality results", "",
             "Official RULER-compatible cells and synthetic extensions are reported separately. Synthetic 64K/128K cells must not be described as official RULER.", "",
             "| Class | Context | Arm | n | F1 | Exact match | Truncation |", "|---|---:|---|---:|---:|---:|---:|"]
    for row in analysis["cells"]:
        lines.append(f"| {row['benchmark_class']} | {row['context_length']:,} | {row['arm']} | {row['n']} | {row['f1']:.3f} | {row['exact_match']:.3f} | {row['truncation_rate']:.3f} |")
    lines.extend(["", "## Paired F1 deltas versus native 72B", "",
                  "| Class | Context | Candidate | n | Mean delta | Paired bootstrap 95% CI |", "|---|---:|---|---:|---:|---:|"])
    for row in analysis["paired_vs_native_72b"]:
        lo, hi = row["ci95"]
        lines.append(f"| {row['benchmark_class']} | {row['context_length']:,} | {row['candidate']} | {row['n_pairs']} | {row['mean_delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines.extend(["", "## Reporting guardrail", "", analysis["interpretation"]["synthetic-extension"], ""])
    return "\n".join(lines)
