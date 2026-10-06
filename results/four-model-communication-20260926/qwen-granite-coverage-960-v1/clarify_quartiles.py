from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = "qwen-granite-coverage-960-quartile-clarification/v1"
AUDIT_SCHEMA = "qwen-granite-coverage-960-data-availability-audit/v1"
AUDIT_SHA256 = "62ba87cb87d2c85f16347c5425ae26e63920dd7ed55121a67621ac2d5093a4d6"
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FLAGS = {
    "winner_selected": False,
    "quality_certified": False,
    "route_qualified": False,
    "qualification_allowed": False,
    "promotion_allowed": False,
}


class ClarificationError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_audit(path: Path, expected_sha256: str = AUDIT_SHA256) -> tuple[dict[str, Any], dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise ClarificationError("audit must be a regular non-symlink file")
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ClarificationError("audit changed while read")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ClarificationError("audit hash changed")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ClarificationError("audit JSON changed") from error
    if not isinstance(value, dict):
        raise ClarificationError("audit root changed")
    return value, {"path": str(path), "bytes": len(raw), "sha256": digest}


def assigned_stratum(row: Mapping[str, Any], cuts: Sequence[Sequence[Any]]) -> str:
    try:
        value = (
            int(row["render_checks"]["granite"]["prefix_tokens"]),
            str(row["article_sha256"]),
        )
        normalized = [tuple(cut) for cut in cuts]
    except (KeyError, TypeError, ValueError) as error:
        raise ClarificationError("row quartile evidence changed") from error
    if len(normalized) != 3 or any(
        len(cut) != 2 or type(cut[0]) is not int or not isinstance(cut[1], str)
        for cut in normalized
    ):
        raise ClarificationError("quartile cuts changed")
    return f"q{1 + sum(value > cut for cut in normalized)}"


def derive(audit: Mapping[str, Any], audit_binding: Mapping[str, Any]) -> dict[str, Any]:
    training = audit.get("candidate_training_cases")
    validation = audit.get("candidate_validation_cases")
    reference = audit.get("granite_prefix_quartile_matching")
    order = audit.get("training_order")
    if (
        audit.get("schema") != AUDIT_SCHEMA
        or not isinstance(training, list)
        or len(training) != 960
        or not isinstance(validation, list)
        or len(validation) != 64
        or not isinstance(reference, dict)
        or set(reference) != set(BUCKETS)
        or not isinstance(order, list)
        or len(order) != 960
        or canonical(order) != audit.get("training_order_sha256")
    ):
        raise ClarificationError("audit cohort contract changed")

    definitions: dict[str, dict[str, Any]] = {}
    expected_counts = {
        "training": {bucket: {label: 120 for label in STRATA} for bucket in BUCKETS},
        "validation": {bucket: {label: 8 for label in STRATA} for bucket in BUCKETS},
    }
    observed_counts: dict[str, dict[str, dict[str, int]]] = {}
    for split, rows in (("training", training), ("validation", validation)):
        counter: Counter[tuple[str, str]] = Counter()
        for row in rows:
            if not isinstance(row, dict):
                raise ClarificationError("cohort row changed")
            bucket = row.get("prefix_bucket")
            if bucket not in BUCKETS:
                raise ClarificationError("cohort bucket changed")
            proof = reference[bucket]
            if not isinstance(proof, dict):
                raise ClarificationError("reference helper changed")
            label = assigned_stratum(row, proof.get("cut_prefix_token_article_tuples", []))
            if row.get("granite_prefix_quantile_stratum") != label:
                raise ClarificationError("stored quartile label changed")
            counter[(bucket, label)] += 1
        observed_counts[split] = {
            bucket: {label: counter[(bucket, label)] for label in STRATA}
            for bucket in BUCKETS
        }
    if observed_counts != expected_counts:
        raise ClarificationError("selected cohort quartile counts changed")

    for bucket in BUCKETS:
        proof = reference[bucket]
        if not isinstance(proof, dict):
            raise ClarificationError("reference helper changed")
        definitions[bucket] = {
            "cut_prefix_token_article_tuples": proof.get("cut_prefix_token_article_tuples"),
            "reference_order_sha256": proof.get("reference_order_sha256"),
            "reference_train_cases": proof.get("reference_train_cases"),
        }
        if (
            len(definitions[bucket]["cut_prefix_token_article_tuples"]) != 3
            or not isinstance(definitions[bucket]["reference_order_sha256"], str)
            or len(definitions[bucket]["reference_order_sha256"]) != 64
            or definitions[bucket]["reference_train_cases"] != 64
        ):
            raise ClarificationError("reference quartile definition changed")

    ids = [row.get("id") for row in [*training, *validation]]
    if (
        any(not isinstance(case_id, str) for case_id in ids)
        or len(set(ids)) != 1024
        or [row.get("id") for row in training] != audit.get("training_candidate_ids")
        or [row.get("id") for row in validation] != audit.get("dev_candidate_ids")
    ):
        raise ClarificationError("cohort identity order changed")
    return {
        "schema": SCHEMA,
        "data_audit": dict(audit_binding),
        "historical_reference_helper_metadata": reference,
        "reference_quartile_definitions": definitions,
        "selected_counts": observed_counts,
        "case_ids_sha256": canonical(ids),
        "training_order_sha256": audit["training_order_sha256"],
        "historical_count_semantics": (
            "The inherited added_train_per_stratum and total_train_per_stratum "
            "describe historical helper metadata, not this cohort; selected_counts "
            "records the current cohort."
        ),
        "selection_reperformed": False,
        "cohort_changed": False,
        **FLAGS,
    }


def publish(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-audit", type=Path, required=True)
    parser.add_argument("--data-audit-sha256", default=AUDIT_SHA256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit, audit_binding = read_audit(args.data_audit, args.data_audit_sha256)
    publish(args.output, derive(audit, audit_binding))


if __name__ == "__main__":
    main()
