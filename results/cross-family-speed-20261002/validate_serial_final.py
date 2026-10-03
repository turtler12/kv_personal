#!/usr/bin/env python3
"""Independently validate a completed serial-final-v3 result directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_FINAL_CASES = HERE / "final-cases.json"
DEFAULT_FINAL_MANIFEST = HERE / "final-manifest.json"
DEFAULT_ORIGINAL_PROTOCOL = (
    HERE.parent
    / "cross-family-scale-20261001"
    / "remote-evidence"
    / "campaign-v2"
    / "14b-full"
)
EXPECTED_VARIANT = "optimized_bf16"
EXPECTED_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)
EXPECTED_PER_BUCKET = 64
EXPECTED_CASES = EXPECTED_PER_BUCKET * len(EXPECTED_BUCKETS)
EXPECTED_REPEATS = 3
EXPECTED_ARMS = (
    "native",
    "split_native",
    "mapped",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)


class AuditError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, expected: type | tuple[type, ...] = dict) -> Any:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, expected):
        raise AuditError(f"{path} has unexpected JSON type")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        values = [json.loads(line) for line in path.read_text().splitlines() if line]
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read {path}: {exc}") from exc
    if any(not isinstance(value, dict) for value in values):
        raise AuditError(f"{path} contains a non-object row")
    return values


def _normalized(value: Any) -> str:
    if not isinstance(value, str):
        raise AuditError("answer fields must be strings")
    return value.casefold().strip().strip(". !\n")


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _median(values: list[float]) -> float:
    if not values:
        raise AuditError("median requires observations")
    return float(statistics.median(values))


def _mean(values: list[float]) -> float:
    if not values:
        raise AuditError("mean requires observations")
    return float(statistics.fmean(values))


def _same_number(actual: Any, expected: float, tolerance: float = 1e-9) -> bool:
    return _finite_number(actual) and math.isclose(
        float(actual), expected, rel_tol=tolerance, abs_tol=tolerance
    )


def _quality_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    original_correct = []
    counterfactual_correct = []
    nll = []
    for row in rows:
        terminated = row.get("terminated") is True
        original = terminated and _normalized(row.get("answer")) == _normalized(
            row.get("gold")
        )
        counterfactual = terminated and _normalized(
            row.get("answer")
        ) == _normalized(row.get("counterfactual_gold"))
        if row.get("correct") is not original:
            raise AuditError(
                f"stored correctness mismatch for {row.get('case')} {row.get('arm')}"
            )
        if row.get("counterfactual_correct") is not counterfactual:
            raise AuditError(
                f"stored counterfactual correctness mismatch for {row.get('case')} "
                f"{row.get('arm')}"
            )
        if row.get("finite_logits") is not True:
            raise AuditError("quality row contains nonfinite logits")
        current_nll = row.get("gold_first_token_nll")
        if not _finite_number(current_nll) or float(current_nll) < 0:
            raise AuditError("quality row contains invalid first-token NLL")
        if row.get("timing_mode") != "instrumented_breakdown":
            raise AuditError("quality row is not instrumented as declared")
        original_correct.append(original)
        counterfactual_correct.append(counterfactual)
        nll.append(float(current_nll))
    return {
        "count": len(rows),
        "correct": sum(original_correct),
        "accuracy": sum(original_correct) / len(rows),
        "counterfactual_correct": sum(counterfactual_correct),
        "counterfactual_accuracy": sum(counterfactual_correct) / len(rows),
        "termination_rate": sum(row["terminated"] is True for row in rows)
        / len(rows),
        "mean_gold_first_token_nll": _mean(nll),
        "all_finite_logits": True,
    }


def _quality_audit(
    result_dir: Path,
    cases_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    expected = {"original": ("mapped",), EXPECTED_VARIANT: EXPECTED_ARMS}
    report: dict[str, Any] = {}
    for variant, arms in expected.items():
        path = result_dir / "final" / "quality" / f"{variant}.jsonl"
        rows = _jsonl(path)
        rows_by_variant[variant] = rows
        expected_keys = {(case_id, arm) for case_id in cases_by_id for arm in arms}
        observed_keys: set[tuple[str, str]] = set()
        for row in rows:
            key = (row.get("case"), row.get("arm"))
            if key in observed_keys:
                raise AuditError(f"duplicate quality row {key}")
            observed_keys.add(key)
            if key[0] not in cases_by_id:
                raise AuditError(f"unknown quality case {key[0]!r}")
            case = cases_by_id[key[0]]
            if row.get("bucket") != case["bucket"]:
                raise AuditError(f"quality bucket mismatch for {key[0]}")
            if row.get("gold") != case["answer"]:
                raise AuditError(f"quality gold mismatch for {key[0]}")
            if row.get("counterfactual_gold") != case["wrong_answer"]:
                raise AuditError(f"counterfactual gold mismatch for {key[0]}")
        if observed_keys != expected_keys:
            missing = len(expected_keys - observed_keys)
            extra = len(observed_keys - expected_keys)
            raise AuditError(
                f"quality coverage mismatch for {variant}: missing={missing}, extra={extra}"
            )
        by_arm = {
            arm: _quality_metrics([row for row in rows if row["arm"] == arm])
            for arm in arms
        }
        by_bucket = {
            str(bucket): {
                arm: _quality_metrics(
                    [
                        row
                        for row in rows
                        if row["arm"] == arm and row["bucket"] == bucket
                    ]
                )
                for arm in arms
            }
            for bucket in EXPECTED_BUCKETS
        }
        report[variant] = {
            "row_count": len(rows),
            "by_arm": by_arm,
            "by_bucket": by_bucket,
            "rows_sha256": _sha256(path),
        }
    selected = rows_by_variant[EXPECTED_VARIANT]
    indexed = {(row["case"], row["arm"]): row for row in selected}
    split_exact = all(
        indexed[(case_id, "native")]["generated_tokens"]
        == indexed[(case_id, "split_native")]["generated_tokens"]
        and indexed[(case_id, "native")]["terminated"]
        == indexed[(case_id, "split_native")]["terminated"]
        for case_id in cases_by_id
    )
    report[EXPECTED_VARIANT]["native_split_behavior_exact"] = split_exact
    return report, rows_by_variant


def _timing_audit(
    result_dir: Path,
    cases_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    report: dict[str, Any] = {}
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    expected_repeats = set(range(EXPECTED_REPEATS))
    for variant in ("original", EXPECTED_VARIANT):
        path = result_dir / "final" / "timing" / f"{variant}.jsonl"
        rows = _jsonl(path)
        rows_by_variant[variant] = rows
        expected_keys = {
            (case_id, repeat, arm)
            for case_id in cases_by_id
            for repeat in expected_repeats
            for arm in ("native", "mapped")
        }
        observed: dict[tuple[str, int, str], dict[str, Any]] = {}
        order_counts: Counter[tuple[str, str]] = Counter()
        for row in rows:
            repeat = row.get("repeat")
            if repeat not in expected_repeats:
                raise AuditError(f"warmup/unexpected repeat leaked into {path}: {repeat}")
            key = (row.get("case"), repeat, row.get("arm"))
            if key in observed:
                raise AuditError(f"duplicate timing row {key}")
            observed[key] = row
            if key[0] not in cases_by_id:
                raise AuditError(f"unknown timing case {key[0]!r}")
            case = cases_by_id[key[0]]
            if row.get("bucket") != case["bucket"]:
                raise AuditError(f"timing bucket mismatch for {key[0]}")
            if row.get("variant") != variant:
                raise AuditError(f"timing variant mismatch in {path}")
            if row.get("measurement") != "outer_boundary_cold_source_first_logit":
                raise AuditError("timing measurement contract mismatch")
            if row.get("timing_mode") != "end_to_end_noninstrumented":
                raise AuditError("timing row is instrumented or mislabeled")
            if row.get("stage_ms") is not None:
                raise AuditError("timing row contains instrumented stage timing")
            if row.get("finite_logits") is not True:
                raise AuditError("timing row contains nonfinite logits")
            elapsed = row.get("total_first_logit_ms")
            if not _finite_number(elapsed) or float(elapsed) <= 0:
                raise AuditError("timing row contains invalid latency")
        if set(observed) != expected_keys:
            raise AuditError(
                f"timing coverage mismatch for {variant}: "
                f"missing={len(expected_keys - set(observed))}, "
                f"extra={len(set(observed) - expected_keys)}"
            )
        pairs = []
        by_bucket_pairs: dict[int, list[dict[str, float]]] = defaultdict(list)
        for case_id, case in cases_by_id.items():
            for repeat in range(EXPECTED_REPEATS):
                native = observed[(case_id, repeat, "native")]
                mapped = observed[(case_id, repeat, "mapped")]
                order = tuple(
                    row["arm"]
                    for row in sorted(
                        (native, mapped), key=lambda row: row["order_index"]
                    )
                )
                order_counts[order] += 1
                native_ms = float(native["total_first_logit_ms"])
                mapped_ms = float(mapped["total_first_logit_ms"])
                pair = {
                    "native_ms": native_ms,
                    "mapped_ms": mapped_ms,
                    "delta_ms": mapped_ms - native_ms,
                    "percent_saved": 100.0 * (1.0 - mapped_ms / native_ms),
                }
                pairs.append(pair)
                by_bucket_pairs[int(case["bucket"])].append(pair)

        def summarize(values: list[dict[str, float]]) -> dict[str, Any]:
            return {
                "pair_count": len(values),
                "median_native_ms": _median([pair["native_ms"] for pair in values]),
                "median_mapped_ms": _median([pair["mapped_ms"] for pair in values]),
                "median_delta_ms": _median([pair["delta_ms"] for pair in values]),
                "median_percent_saved": _median(
                    [pair["percent_saved"] for pair in values]
                ),
            }

        report[variant] = {
            **summarize(pairs),
            "row_count": len(rows),
            "repeats": EXPECTED_REPEATS,
            "warmup_rows_present": False,
            "order_counts": {"->".join(key): value for key, value in order_counts.items()},
            "by_bucket": {
                str(bucket): summarize(by_bucket_pairs[bucket])
                for bucket in EXPECTED_BUCKETS
            },
            "rows_sha256": _sha256(path),
        }
    return report, rows_by_variant


def _compare_reported(
    result_dir: Path,
    quality: dict[str, Any],
    timing: dict[str, Any],
) -> dict[str, Any]:
    path = result_dir / "final" / "summary.json"
    if not path.is_file():
        return {"available": False, "matches": None}
    reported = _json(path)
    mismatches = []
    for variant in ("original", EXPECTED_VARIANT):
        current = reported.get(variant)
        if not isinstance(current, dict):
            mismatches.append(f"missing variant {variant}")
            continue
        reported_quality = current.get("quality", {}).get("arms", {})
        for arm, recomputed in quality[variant]["by_arm"].items():
            candidate = reported_quality.get(arm, {})
            for field in (
                "count",
                "correct",
                "accuracy",
                "counterfactual_accuracy",
                "termination_rate",
                "mean_gold_first_token_nll",
            ):
                expected = recomputed[field]
                actual = candidate.get(field)
                if isinstance(expected, int):
                    equal = actual == expected
                else:
                    equal = _same_number(actual, float(expected))
                if not equal:
                    mismatches.append(f"{variant}.quality.{arm}.{field}")
        reported_timing = current.get("timing", {})
        for field in (
            "case_count",
            "repeats",
            "median_native_ms",
            "median_mapped_ms",
            "median_percent_saved",
        ):
            expected = (
                EXPECTED_CASES
                if field == "case_count"
                else timing[variant][field]
            )
            actual = reported_timing.get(field)
            if isinstance(expected, int):
                equal = actual == expected
            else:
                equal = _same_number(actual, float(expected))
            if not equal:
                mismatches.append(f"{variant}.timing.{field}")
        if reported_timing.get("warmup_pairs_excluded") != 1:
            mismatches.append(f"{variant}.timing.warmup_pairs_excluded")
    return {
        "available": True,
        "matches": not mismatches,
        "mismatches": mismatches,
        "sha256": _sha256(path),
    }


def audit(
    result_dir: Path,
    final_cases_path: Path,
    final_manifest_path: Path,
    original_protocol: Path,
) -> dict[str, Any]:
    if not (result_dir / "DONE.json").is_file():
        raise AuditError("DONE.json is required; partial results are not auditable")
    if (result_dir / "FAILED.json").exists():
        raise AuditError("result contains FAILED.json")
    done = _json(result_dir / "DONE.json")
    config = _json(result_dir / "config.json")
    result_manifest = _json(result_dir / "final" / "manifest.json")
    final_manifest = _json(final_manifest_path)
    cases = _json(final_cases_path, list)
    if len(cases) != EXPECTED_CASES:
        raise AuditError(f"expected {EXPECTED_CASES} final rows, found {len(cases)}")
    ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise AuditError("final cases require nonempty string ids")
    if len(set(ids)) != EXPECTED_CASES:
        raise AuditError("final case ids are not unique")
    buckets = Counter(case.get("bucket") for case in cases)
    expected_buckets = Counter({bucket: EXPECTED_PER_BUCKET for bucket in EXPECTED_BUCKETS})
    if buckets != expected_buckets:
        raise AuditError(f"final bucket counts differ: {dict(buckets)}")
    base_ids = {case.get("base_id") for case in cases}
    if None in base_ids or len(base_ids) != EXPECTED_PER_BUCKET:
        raise AuditError("expected 64 fact sets reused across seven length buckets")
    for base_id in base_ids:
        base_rows = [case for case in cases if case.get("base_id") == base_id]
        if {case["bucket"] for case in base_rows} != set(EXPECTED_BUCKETS):
            raise AuditError(f"fact set {base_id!r} does not cover all length buckets")
    cases_by_id = {case["id"]: case for case in cases}

    final_sha = _sha256(final_cases_path)
    if final_manifest.get("sha256") != final_sha:
        raise AuditError("local final-manifest hash mismatch")
    if result_manifest.get("input_sha256") != final_sha:
        raise AuditError("result used a different frozen final manifest")
    selected_ids = result_manifest.get("selected_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != EXPECTED_CASES:
        raise AuditError("result manifest does not select exactly 448 cases")
    if len(set(selected_ids)) != EXPECTED_CASES or set(selected_ids) != set(ids):
        raise AuditError("result selected ids differ from frozen final cases")

    frozen = _json(original_protocol / "frozen-heldout.json")
    expected_checkpoint = frozen.get("checkpoint_sha256")
    if not isinstance(expected_checkpoint, str):
        raise AuditError("original protocol lacks checkpoint hash")
    if config.get("checkpoint_sha256") != expected_checkpoint:
        raise AuditError("config checkpoint differs from frozen checkpoint")
    if result_manifest.get("checkpoint_sha256") != expected_checkpoint:
        raise AuditError("result manifest checkpoint differs from frozen checkpoint")
    if done.get("checkpoint_sha256") != expected_checkpoint:
        raise AuditError("DONE checkpoint differs from frozen checkpoint")
    if result_manifest.get("variant") != EXPECTED_VARIANT:
        raise AuditError("result manifest variant is not optimized_bf16")
    if done.get("selected_variant") != EXPECTED_VARIANT:
        raise AuditError("DONE selected variant is not optimized_bf16")
    arguments = config.get("arguments", {})
    expected_arguments = {
        "stage": "final",
        "selected_variant": EXPECTED_VARIANT,
        "final_count": EXPECTED_PER_BUCKET,
        "timing_repeats": EXPECTED_REPEATS,
    }
    for field, expected in expected_arguments.items():
        if arguments.get(field) != expected:
            raise AuditError(f"config argument {field!r} differs from {expected!r}")
    protocol_hashes = config.get("original_protocol", {}).get("artifact_sha256", {})
    local_protocol_hashes = {
        name: _sha256(original_protocol / name)
        for name in (
            "config.json",
            "selection.json",
            "frozen-heldout.json",
            "train-cases.json",
            "dev-cases.json",
            "test-cases.json",
            "warmup-cases.json",
        )
    }
    if protocol_hashes != local_protocol_hashes:
        raise AuditError("result original-protocol artifact hashes differ from local evidence")

    quality, _ = _quality_audit(result_dir, cases_by_id)
    timing, _ = _timing_audit(result_dir, cases_by_id)
    reported = _compare_reported(result_dir, quality, timing)
    if reported.get("available") and not reported.get("matches"):
        raise AuditError(f"reported summary mismatch: {reported['mismatches']}")

    selected_arms = quality[EXPECTED_VARIANT]["by_arm"]
    gates = {
        "native_accuracy_at_least_95pct": selected_arms["native"]["accuracy"] >= 0.95,
        "split_native_matches_native_tokens_and_eos": quality[EXPECTED_VARIANT][
            "native_split_behavior_exact"
        ],
        "mapped_gap_at_most_5pp": selected_arms["mapped"]["accuracy"]
        >= selected_arms["native"]["accuracy"] - 0.05,
        "wrong_source_counterfactual_at_least_90pct": selected_arms["wrong_source"][
            "counterfactual_accuracy"
        ]
        >= 0.90,
        "wrong_native_counterfactual_at_least_95pct": selected_arms["wrong_native"][
            "counterfactual_accuracy"
        ]
        >= 0.95,
        "source_zero_original_at_most_40pct": selected_arms["source_zero"][
            "accuracy"
        ]
        <= 0.40,
        "target_zero_original_at_most_40pct": selected_arms["target_zero"][
            "accuracy"
        ]
        <= 0.40,
        "no_context_original_at_most_40pct": selected_arms["no_context"][
            "accuracy"
        ]
        <= 0.40,
    }
    per_bucket_gates = {}
    for bucket in EXPECTED_BUCKETS:
        arms = quality[EXPECTED_VARIANT]["by_bucket"][str(bucket)]
        per_bucket_gates[str(bucket)] = {
            "native_accuracy_at_least_95pct": arms["native"]["accuracy"] >= 0.95,
            "mapped_gap_at_most_5pp": arms["mapped"]["accuracy"]
            >= arms["native"]["accuracy"] - 0.05,
            "wrong_source_counterfactual_at_least_90pct": arms["wrong_source"][
                "counterfactual_accuracy"
            ]
            >= 0.90,
            "wrong_native_counterfactual_at_least_95pct": arms["wrong_native"][
                "counterfactual_accuracy"
            ]
            >= 0.95,
            "zero_and_no_context_at_most_40pct": all(
                arms[arm]["accuracy"] <= 0.40
                for arm in ("source_zero", "target_zero", "no_context")
            ),
        }

    hashes = {
        "DONE.json": _sha256(result_dir / "DONE.json"),
        "config.json": _sha256(result_dir / "config.json"),
        "final/manifest.json": _sha256(result_dir / "final" / "manifest.json"),
        "final-cases.json": final_sha,
        "final-manifest.json": _sha256(final_manifest_path),
        **{
            f"original-protocol/{name}": digest
            for name, digest in local_protocol_hashes.items()
        },
    }
    quality_acceptance_passed = all(gates.values()) and all(
        all(values.values()) for values in per_bucket_gates.values()
    )
    return {
        "validation_passed": True,
        "quality_acceptance_passed": quality_acceptance_passed,
        "scope": {
            "case_ids": EXPECTED_CASES,
            "fact_sets_reused_across_lengths": EXPECTED_PER_BUCKET,
            "buckets": list(EXPECTED_BUCKETS),
            "cases_per_bucket": EXPECTED_PER_BUCKET,
            "checkpoint_sha256": expected_checkpoint,
            "selected_variant": EXPECTED_VARIANT,
        },
        "gates": gates,
        "per_bucket_gates": per_bucket_gates,
        "quality": quality,
        "timing": timing,
        "reported_summary": reported,
        "hashes": hashes,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--final-cases", type=Path, default=DEFAULT_FINAL_CASES)
    parser.add_argument("--final-manifest", type=Path, default=DEFAULT_FINAL_MANIFEST)
    parser.add_argument(
        "--original-protocol", type=Path, default=DEFAULT_ORIGINAL_PROTOCOL
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to RESULT_DIR/independent-validation.json; use '-' for stdout only.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    output = args.output
    if output is None:
        output = args.result_dir / "independent-validation.json"
    try:
        result = audit(
            args.result_dir,
            args.final_cases,
            args.final_manifest,
            args.original_protocol,
        )
    except AuditError as exc:
        result = {"validation_passed": False, "error": str(exc)}
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if str(output) != "-":
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            stream.write(payload)
    print(payload, end="")
    return 0 if result.get("validation_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
