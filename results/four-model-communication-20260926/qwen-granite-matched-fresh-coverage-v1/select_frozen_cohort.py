"""Pure, outcome-blind selection from an independently accepted availability audit.

This module has no CLI or filesystem effects. The caller must validate the audit,
its independent acceptance, and the unchanged exposure closure before calling it.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence

SEED = 2026100307
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FLAGS = dict.fromkeys(
    ("quality_certified", "qualification_allowed", "route_qualified",
     "promotion_allowed", "winner_selected"), False
)


class SelectionError(ValueError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def order_hash(namespace: str, case_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{namespace}:{case_id}".encode()).hexdigest()


def _candidates(inventory: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    rows = inventory.get("eligible_candidates")
    study_split = "candidate_validation" if split == "dev" else "training"
    if (inventory.get("split") != split
            or inventory.get("study_split") != study_split
            or inventory.get("selection_performed") is not False
            or not isinstance(rows, list)
            or inventory.get("eligible_inventory_sha256") != canonical(rows)):
        raise SelectionError("accepted inventory contract changed")
    seen_cases: set[tuple[str, str]] = set()
    seen_articles: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise SelectionError("candidate object required")
        case_id, article, bucket = row.get("id"), row.get("article_sha256"), row.get("prefix_bucket")
        if (not isinstance(case_id, str) or not case_id
                or not isinstance(article, str) or len(article) != 64
                or any(c not in "0123456789abcdef" for c in article)
                or bucket not in BUCKETS or row.get("split") != split
                or row.get("study_split") != study_split
                or row.get("granite_prefix_quantile_stratum") not in STRATA
                or row.get("audit_only_eligible_candidate") is not True
                or row.get("prospective_candidate_order_sha256") != order_hash(split, case_id)
                or (split == "train" and row.get("prospective_training_order_sha256")
                    != order_hash("training-order", case_id))):
            raise SelectionError("candidate identity/split/hash contract changed")
        if (bucket, case_id) in seen_cases or (bucket, article) in seen_articles:
            raise SelectionError("duplicate within split/bucket")
        seen_cases.add((bucket, case_id))
        seen_articles.add((bucket, article))
    if inventory.get("eligible_case_ids_sha256") != canonical([row["id"] for row in rows]):
        raise SelectionError("inventory identity digest changed")
    return rows


def select(
    inventories: Mapping[str, Any], *,
    exposed_articles: set[str], exposed_cases: set[str],
) -> dict[str, Any]:
    """Select DEV first, then TRAIN, enforcing one global identity exclusion set."""
    dev = _candidates(inventories["dev"], "dev")
    train = _candidates(inventories["train"], "train")
    for key in ("id", "article_sha256"):
        if {row[key] for row in dev} & {row[key] for row in train}:
            raise SelectionError("DEV/TRAIN inventory identity overlap")
    if any(row["id"] in exposed_cases or row["article_sha256"] in exposed_articles
           for row in dev + train):
        raise SelectionError("accepted inventory contains a recorded exposure")
    used_cases, used_articles = set(exposed_cases), set(exposed_articles)

    def take(rows: Sequence[dict[str, Any]], count: int, namespace: str) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        ordered = sorted(rows, key=lambda row: (order_hash(namespace, row["id"]), row["id"]))
        for candidate in ordered:
            case_id, article = candidate["id"], candidate["article_sha256"]
            if case_id in used_cases or article in used_articles:
                continue
            row = deepcopy(candidate)
            for key in ("audit_only_eligible_candidate", "prospective_candidate_order_sha256",
                        "prospective_training_order_sha256"):
                row.pop(key, None)
            selected.append(row)
            used_cases.add(case_id)
            used_articles.add(article)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise SelectionError(f"insufficient globally disjoint {namespace} candidates: {len(selected)}/{count}")
        return selected

    validation: list[dict[str, Any]] = []
    training: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        for quartile in STRATA:
            validation.extend(take([
                row for row in dev if row["prefix_bucket"] == bucket
                and row["granite_prefix_quantile_stratum"] == quartile
            ], 8, "dev"))
    for bucket in BUCKETS:
        training.extend(take([row for row in train if row["prefix_bucket"] == bucket], 480, "train"))
    execution = sorted(training, key=lambda row: (order_hash("training-order", row["id"]), row["id"]))
    order = [{"case_id": row["id"], "epoch": 1, "step": step}
             for step, row in enumerate(execution, 1)]
    donor_ids: dict[str, str] = {}
    donor_evidence: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        rows = [row for row in validation if row["prefix_bucket"] == bucket]
        for index, row in enumerate(rows):
            donor = rows[(index + 1) % len(rows)]
            donor_ids[row["id"]] = donor["id"]
            donor_evidence.append({
                "case_id": row["id"], "case_article_sha256": row["article_sha256"],
                "donor_case_id": donor["id"], "donor_article_sha256": donor["article_sha256"],
                "prefix_bucket": bucket, "method": "cyclic_next_within_bucket",
            })
    return {
        "schema": "qwen-granite-matched-fresh-coverage-selected-cohort/v1",
        "selection_seed": SEED, "runtime_seed": 2026100222,
        "selection_outcome_blind": True, "all_cases_new": True,
        "validation_cases": validation, "validation_ids": [row["id"] for row in validation],
        "training_cases": training, "training_ids": [row["id"] for row in training],
        "operative_training_ids": [row["id"] for row in execution],
        "training_order": order, "training_order_sha256": canonical(order),
        "wrong_source_ids": donor_ids, "wrong_source_evidence": donor_evidence,
        "dev_source_value_access_before_training_acceptance": False,
        "training_quartile_counts": {
            bucket: {q: sum(row["prefix_bucket"] == bucket and row["granite_prefix_quantile_stratum"] == q
                            for row in training) for q in STRATA} for bucket in BUCKETS
        }, **FLAGS,
    }
