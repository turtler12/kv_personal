"""Fresh-split replay and uncertainty-aware k selection for fitted KV mappers.

This module is intentionally self-contained: the pure schema, aggregation, paired
comparison, and selection helpers can be tested without models, while
``run_replay`` can be used by the existing real-kv-transfer artifacts when model
and cache dependencies are available.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from .artifacts import sha256_bytes, stable_json_bytes, write_artifact_json

SCHEMA_VERSION = "kv-transfer-k-replay/v1"
PRIMARY_METRIC = "multistep_kl"
LOWER_IS_BETTER = {
    "next_token_kl",
    "continuation_nll",
    "continuation_perplexity",
    "multistep_kl",
    "mapping_time_s",
}
HIGHER_IS_BETTER = {"next_token_top1_agreement", "attention_cosine", "common_prefix_token_agreement"}


@dataclass(frozen=True, slots=True)
class ReplaySampleRef:
    """Identity for one held-out fresh split sample.

    ``split`` must name a replay/selection split, never a final test split. The
    content hash is caller supplied when available and otherwise derived from the
    sample payload by the runner.
    """

    sample_index: int
    split: str
    exact_id: str | None
    token_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "split": self.split,
            "exact_id": self.exact_id,
            "token_hash": self.token_hash,
        }


@dataclass(frozen=True, slots=True)
class ReplayMetrics:
    """Per-candidate metrics measured on one replay sample."""

    next_token_kl: float
    next_token_top1_agreement: float
    oracle_forced_checkpoint_kl: tuple[float, ...] = ()
    continuation_nll: float | None = None
    continuation_perplexity: float | None = None
    attention_cosine: float | None = None
    mapping_time_s: float | None = None
    common_prefix_token_agreement: float | None = None
    multistep_kl: float | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def primary_value(self) -> float:
        if self.multistep_kl is not None:
            return float(self.multistep_kl)
        if self.oracle_forced_checkpoint_kl:
            return float(sum(self.oracle_forced_checkpoint_kl) / len(self.oracle_forced_checkpoint_kl))
        return float(self.next_token_kl)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "next_token_kl": self.next_token_kl,
            "next_token_top1_agreement": self.next_token_top1_agreement,
            "oracle_forced_checkpoint_kl": list(self.oracle_forced_checkpoint_kl),
            "continuation_nll": self.continuation_nll,
            "continuation_perplexity": self.continuation_perplexity,
            "attention_cosine": self.attention_cosine,
            "mapping_time_s": self.mapping_time_s,
            "common_prefix_token_agreement": self.common_prefix_token_agreement,
            "multistep_kl": self.primary_value(),
        }
        payload.update(dict(self.extras))
        return payload


@dataclass(frozen=True, slots=True)
class CandidateReplayRecord:
    k: int
    sample: ReplaySampleRef
    metrics: ReplayMetrics

    def to_dict(self) -> dict[str, Any]:
        return {"k": self.k, "sample": self.sample.to_dict(), "metrics": self.metrics.to_dict()}


def sample_hash(sample: Mapping[str, Any]) -> str:
    """Return a deterministic hash for sample identity/audit records."""

    return sha256_bytes(stable_json_bytes(sample))


def standard_error(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def bootstrap_standard_error(
    values: Sequence[float], *, resamples: int = 1000, seed: int = 0
) -> float:
    """Deterministic bootstrap standard error of the mean."""

    if len(values) <= 1 or resamples <= 1:
        return 0.0
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    return standard_error(means) * math.sqrt(len(means))


def validate_no_final_test_leakage(samples: Sequence[ReplaySampleRef | Mapping[str, Any]]) -> None:
    for sample in samples:
        split = sample.split if isinstance(sample, ReplaySampleRef) else str(sample.get("split", ""))
        if split.lower() in {"test", "final", "final_test", "heldout_test"}:
            raise ValueError("k replay selection cannot use final-test samples")


def _metric_value(metrics: Mapping[str, Any], metric: str) -> float | None:
    value = metrics.get(metric)
    if value is None:
        return None
    # Rich evaluators may retain structured evidence such as per-checkpoint
    # oracle-forced traces.  Those payloads belong in per-sample records, but
    # they are not scalar metrics and must not be coerced during aggregation.
    if isinstance(value, Mapping):
        return None
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        try:
            numeric = [float(item) for item in value]
        except (TypeError, ValueError):
            return None
        if not numeric:
            return None
        return sum(numeric) / len(numeric)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def aggregate_records(
    records: Sequence[CandidateReplayRecord | Mapping[str, Any]],
    *,
    baseline_k: int,
    primary_metric: str = PRIMARY_METRIC,
    uncertainty: str = "standard_error",
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Aggregate per-sample records by k with paired deltas to the baseline."""

    by_k: dict[int, list[dict[str, Any]]] = {}
    sample_ids_by_k: dict[int, list[tuple[int, str]]] = {}
    for record in records:
        item = record.to_dict() if isinstance(record, CandidateReplayRecord) else dict(record)
        k = int(item["k"])
        sample = dict(item["sample"])
        validate_no_final_test_leakage([sample])
        by_k.setdefault(k, []).append(item)
        sample_ids_by_k.setdefault(k, []).append((int(sample["sample_index"]), str(sample["token_hash"])))
    if baseline_k not in by_k:
        raise ValueError("baseline_k is missing from replay records")
    expected = sample_ids_by_k[baseline_k]
    for k, ids in sample_ids_by_k.items():
        if ids != expected:
            raise ValueError(f"candidate k={k} samples are not aligned with baseline")

    baseline_values = [_metric_value(item["metrics"], primary_metric) for item in by_k[baseline_k]]
    if any(value is None for value in baseline_values):
        raise ValueError(f"primary metric {primary_metric!r} missing from baseline")
    baseline = [float(value) for value in baseline_values if value is not None]
    candidates = []
    for k in sorted(by_k):
        primary_values = [_metric_value(item["metrics"], primary_metric) for item in by_k[k]]
        if any(value is None for value in primary_values):
            raise ValueError(f"primary metric {primary_metric!r} missing for k={k}")
        values = [float(value) for value in primary_values if value is not None]
        se = (
            bootstrap_standard_error(values, resamples=bootstrap_resamples, seed=bootstrap_seed + k)
            if uncertainty == "bootstrap"
            else standard_error(values)
        )
        deltas = [value - base for value, base in zip(values, baseline, strict=True)]
        metric_names = sorted({name for item in by_k[k] for name in item["metrics"] if item["metrics"][name] is not None})
        metrics = {}
        for name in metric_names:
            metric_values = [
                value
                for item in by_k[k]
                if (value := _metric_value(item["metrics"], name)) is not None
            ]
            if not metric_values:
                continue
            metrics[name] = {
                "mean": sum(metric_values) / len(metric_values),
                "standard_error": standard_error(metric_values),
                "n": len(metric_values),
            }
        candidates.append(
            {
                "k": k,
                "n": len(values),
                "primary_metric": primary_metric,
                "primary_mean": sum(values) / len(values),
                "primary_standard_error": se,
                "paired_delta_to_baseline_mean": sum(deltas) / len(deltas),
                "paired_delta_to_baseline_standard_error": standard_error(deltas),
                "metrics": metrics,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_k": baseline_k,
        "primary_metric": primary_metric,
        "uncertainty": uncertainty,
        "sample_count": len(expected),
        "sample_ids": [{"sample_index": index, "token_hash": token_hash} for index, token_hash in expected],
        "candidates": candidates,
    }


def select_k(
    aggregate: Mapping[str, Any],
    *,
    constraints: Mapping[str, float] | None = None,
    one_se: bool = True,
) -> dict[str, Any]:
    """Select smallest k within one SE of best primary KL and satisfying constraints."""

    constraints = constraints or {}
    candidates = list(aggregate["candidates"])

    def passes(candidate: Mapping[str, Any]) -> bool:
        metrics = candidate.get("metrics", {})
        for raw_name, threshold in constraints.items():
            if raw_name.endswith("_max"):
                name = raw_name[:-4]
                value = metrics.get(name, {}).get("mean", candidate.get(name))
                if value is None or float(value) > threshold:
                    return False
            elif raw_name.endswith("_min"):
                name = raw_name[:-4]
                value = metrics.get(name, {}).get("mean", candidate.get(name))
                if value is None or float(value) < threshold:
                    return False
            else:
                raise ValueError("constraints must end with _min or _max")
        return True

    eligible = [candidate for candidate in candidates if passes(candidate)]
    if not eligible:
        raise ValueError("no candidate satisfies quality constraints")
    best = min(eligible, key=lambda item: (float(item["primary_mean"]), int(item["k"])))
    threshold = float(best["primary_mean"]) + (float(best["primary_standard_error"]) if one_se else 0.0)
    selected = min(
        (candidate for candidate in eligible if float(candidate["primary_mean"]) <= threshold),
        key=lambda item: int(item["k"]),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "selection_rule": "smallest_k_within_one_standard_error_of_best_primary_metric" if one_se else "smallest_best_primary_metric",
        "primary_metric": aggregate["primary_metric"],
        "constraints": dict(constraints),
        "best_k": int(best["k"]),
        "selected_k": int(selected["k"]),
        "one_se_threshold": threshold,
        "selected_candidate": selected,
    }


def progress_payload(
    *,
    status: str,
    candidate_ks: Sequence[int],
    baseline_k: int,
    split: str,
    completed_samples: int,
    expected_samples: int,
    sample_ids: Sequence[Mapping[str, Any]],
    records: Sequence[CandidateReplayRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "candidate_ks": list(candidate_ks),
        "baseline_k": baseline_k,
        "split": split,
        "completed_samples": completed_samples,
        "expected_samples": expected_samples,
        "sample_ids": [dict(sample) for sample in sample_ids],
        "records": [record.to_dict() if isinstance(record, CandidateReplayRecord) else dict(record) for record in records],
    }


def load_progress(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def completed_sample_count(progress: Mapping[str, Any] | None) -> int:
    if not progress:
        return 0
    return int(progress.get("completed_samples", 0))


def _incompatible_resume(message: str) -> ValueError:
    return ValueError(f"incompatible-resume: {message}")


def _sample_id(ref: ReplaySampleRef) -> dict[str, Any]:
    return {"sample_index": ref.sample_index, "exact_id": ref.exact_id, "token_hash": ref.token_hash}


def _expected_sample_ids(refs: Sequence[ReplaySampleRef]) -> list[dict[str, Any]]:
    return [_sample_id(ref) for ref in refs]


def _validate_resume_progress(
    progress: Mapping[str, Any],
    *,
    candidate_ks: Sequence[int],
    baseline_k: int,
    split: str,
    expected_sample_ids: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, bool]:
    if progress.get("schema_version") != SCHEMA_VERSION:
        raise _incompatible_resume("schema_version mismatch")
    if list(progress.get("candidate_ks", [])) != list(candidate_ks):
        raise _incompatible_resume("candidate_ks mismatch")
    if int(progress.get("baseline_k", -1)) != int(baseline_k):
        raise _incompatible_resume("baseline_k mismatch")
    if progress.get("split") != split:
        raise _incompatible_resume("split mismatch")
    if int(progress.get("expected_samples", -1)) != len(expected_sample_ids):
        raise _incompatible_resume("expected_samples mismatch")
    if [dict(item) for item in progress.get("sample_ids", [])] != [dict(item) for item in expected_sample_ids]:
        raise _incompatible_resume("sample identity/hash mismatch")
    status = str(progress.get("status", ""))
    if status not in {"in_progress", "complete"}:
        raise _incompatible_resume("status must be in_progress or complete")
    completed = int(progress.get("completed_samples", -1))
    if completed < 0 or completed > len(expected_sample_ids):
        raise _incompatible_resume("completed_samples out of range")
    records = [dict(record) for record in progress.get("records", [])]
    expected_record_count = completed * len(candidate_ks)
    if len(records) != expected_record_count:
        raise _incompatible_resume("record count does not match completed_samples and candidate_ks")
    for sample_index in range(completed):
        expected_sample = dict(expected_sample_ids[sample_index])
        for offset, k in enumerate(candidate_ks):
            record = records[sample_index * len(candidate_ks) + offset]
            if int(record.get("k", -1)) != int(k):
                raise _incompatible_resume("record k/order mismatch")
            sample = dict(record.get("sample", {}))
            actual_sample = {
                "sample_index": int(sample.get("sample_index", -1)),
                "exact_id": sample.get("exact_id"),
                "token_hash": sample.get("token_hash"),
            }
            if actual_sample != expected_sample or sample.get("split") != split:
                raise _incompatible_resume("record sample alignment mismatch")
    if status == "complete" and completed != len(expected_sample_ids):
        raise _incompatible_resume("complete artifact has incomplete completed_samples")
    return records, completed, status == "complete"


ReplayEvaluator = Callable[[int, Mapping[str, Any]], ReplayMetrics | Mapping[str, Any]]


def run_replay(
    samples: Sequence[Mapping[str, Any]],
    candidate_ks: Sequence[int],
    baseline_k: int,
    output_path: Path,
    evaluator: ReplayEvaluator,
    *,
    split: str = "selection_replay",
    constraints: Mapping[str, float] | None = None,
    uncertainty: str = "standard_error",
) -> dict[str, Any]:
    """Executable deterministic replay loop around an injected fitted-mapper evaluator.

    The evaluator receives ``(k, sample)`` and returns ``ReplayMetrics`` or a
    metrics dictionary. This keeps the runner compatible with existing pipeline,
    model, and cache helpers without requiring changes to them.
    """

    refs = [
        ReplaySampleRef(
            sample_index=index,
            split=split,
            exact_id=None if sample.get("exact_id") is None else str(sample.get("exact_id")),
            token_hash=str(sample.get("token_hash") or sample_hash(sample)),
        )
        for index, sample in enumerate(samples)
    ]
    validate_no_final_test_leakage(refs)
    expected_ids = _expected_sample_ids(refs)
    progress = load_progress(output_path)
    if progress:
        records, start_index, is_complete = _validate_resume_progress(
            progress,
            candidate_ks=candidate_ks,
            baseline_k=baseline_k,
            split=split,
            expected_sample_ids=expected_ids,
        )
        if is_complete:
            return dict(progress)
    else:
        records = []
        start_index = 0
    for sample_index in range(start_index, len(samples)):
        for k in candidate_ks:
            started = perf_counter()
            metrics_result = evaluator(int(k), samples[sample_index])
            metrics = metrics_result if isinstance(metrics_result, ReplayMetrics) else ReplayMetrics(**metrics_result)
            data = metrics.to_dict()
            data.setdefault("mapping_time_s", perf_counter() - started)
            records.append({"k": int(k), "sample": refs[sample_index].to_dict(), "metrics": data})
        write_artifact_json(
            output_path,
            progress_payload(
                status="in_progress",
                candidate_ks=candidate_ks,
                baseline_k=baseline_k,
                split=split,
                completed_samples=sample_index + 1,
                expected_samples=len(samples),
                sample_ids=expected_ids,
                records=records,
            ),
        )
    aggregate = aggregate_records(records, baseline_k=baseline_k, uncertainty=uncertainty)
    selection = select_k(aggregate, constraints=constraints)
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "candidate_ks": list(candidate_ks),
        "baseline_k": baseline_k,
        "split": split,
        "completed_samples": len(samples),
        "expected_samples": len(samples),
        "sample_ids": expected_ids,
        "aggregate": aggregate,
        "selection": selection,
        "records": records,
    }
    write_artifact_json(output_path, result)
    return result


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Existing replay records JSON to aggregate/select")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-k", type=int, required=True)
    parser.add_argument("--constraints-json", type=str, default="{}")
    parser.add_argument("--uncertainty", choices=["standard_error", "bootstrap"], default="standard_error")
    args = parser.parse_args(argv)
    if args.records is None:
        raise SystemExit("--records is required for the self-contained CLI")
    payload = _load_json(args.records)
    records = payload.get("records", payload if isinstance(payload, list) else None)
    if records is None:
        raise SystemExit("records JSON must be a list or contain a records field")
    aggregate = aggregate_records(records, baseline_k=args.baseline_k, uncertainty=args.uncertainty)
    selection = select_k(aggregate, constraints=json.loads(args.constraints_json))
    write_artifact_json(args.output, {"schema_version": SCHEMA_VERSION, "aggregate": aggregate, "selection": selection})


if __name__ == "__main__":
    main()
