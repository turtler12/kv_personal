"""Pure, outcome-blind DEV64 selection from an accepted neutral inventory."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence

SEED = 2026100501
RUNTIME_SEED = 2026100222
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FORBIDDEN_FIELDS = {
    "selected",
    "selection_rank",
    "loss",
    "kl",
    "logits",
    "correctness",
    "tensor",
    "tensor_path",
}
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class SelectionError(ValueError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def order_hash(case_id: str) -> str:
    return hashlib.sha256(f"{SEED}:dev:{case_id}".encode()).hexdigest()


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_inventory(inventory: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = inventory.get("eligible_candidates")
    if (
        set(inventory)
        != {
            "split",
            "study_split",
            "eligible_candidates",
            "eligible_case_ids_sha256",
            "eligible_inventory_sha256",
            "selection_performed",
        }
        or inventory.get("split") != "dev"
        or inventory.get("study_split") != "candidate_validation"
        or inventory.get("selection_performed") is not False
        or not isinstance(rows, list)
        or inventory.get("eligible_inventory_sha256") != canonical(rows)
    ):
        raise SelectionError("accepted neutral DEV inventory contract changed")

    seen_by_bucket: dict[str, tuple[set[str], set[str]]] = {
        bucket: (set(), set()) for bucket in BUCKETS
    }
    identity_by_case: dict[str, tuple[str, str, str, str, str]] = {}
    case_by_article: dict[str, str] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            raise SelectionError("candidate object required")
        row = raw
        case_id = row.get("id")
        article = row.get("article_sha256")
        bucket = row.get("prefix_bucket")
        corpus_revision = row.get("corpus_revision")
        source_files = row.get("source_file_sha256")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not _sha256(article)
            or bucket not in BUCKETS
            or row.get("split") != "dev"
            or row.get("study_split") != "candidate_validation"
            or row.get("granite_prefix_quantile_stratum") not in STRATA
            or row.get("audit_only_eligible_candidate") is not True
            or not isinstance(corpus_revision, str)
            or not corpus_revision
            or not isinstance(source_files, Mapping)
            or not source_files
            or any(
                not isinstance(path, str) or not path or not _sha256(digest)
                for path, digest in source_files.items()
            )
            or any(field in row for field in FORBIDDEN_FIELDS)
        ):
            raise SelectionError("candidate identity or outcome-blind contract changed")
        bucket_cases, bucket_articles = seen_by_bucket[str(bucket)]
        article_id = str(article)
        if case_id in bucket_cases or article_id in bucket_articles:
            raise SelectionError("duplicate case/article within DEV bucket")
        bucket_cases.add(case_id)
        bucket_articles.add(article_id)
        identity = (
            article_id,
            corpus_revision,
            canonical(dict(source_files)),
            str(row["split"]),
            str(row["study_split"]),
        )
        prior_identity = identity_by_case.get(case_id)
        if prior_identity is not None and prior_identity != identity:
            raise SelectionError("cross-bucket case identity is incoherent")
        prior_case = case_by_article.get(article_id)
        if prior_case is not None and prior_case != case_id:
            raise SelectionError("article identity is attached to different case IDs")
        identity_by_case[case_id] = identity
        case_by_article[article_id] = case_id
    if inventory.get("eligible_case_ids_sha256") != canonical(
        [row["id"] for row in rows]
    ):
        raise SelectionError("neutral inventory identity digest changed")
    return rows


def _match_slots(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = [(bucket, stratum) for bucket in BUCKETS for stratum in STRATA]
    candidates = {
        group: sorted(
            (
                row
                for row in rows
                if (row["prefix_bucket"], row["granite_prefix_quantile_stratum"])
                == group
            ),
            key=lambda row: (order_hash(str(row["id"])), str(row["id"])),
        )
        for group in groups
    }
    slots = [group for group in groups for _ in range(8)]
    article_to_slot: dict[str, int] = {}
    selected_by_slot: dict[int, dict[str, Any]] = {}

    def assign(slot: int, seen_articles: set[str]) -> bool:
        for candidate in candidates[slots[slot]]:
            article = str(candidate["article_sha256"])
            if article in seen_articles:
                continue
            seen_articles.add(article)
            occupied = article_to_slot.get(article)
            if occupied is None or assign(occupied, seen_articles):
                article_to_slot[article] = slot
                selected_by_slot[slot] = candidate
                return True
        return False

    for slot in range(len(slots)):
        if not assign(slot, set()):
            bucket, stratum = slots[slot]
            raise SelectionError(
                f"insufficient globally article-disjoint DEV candidates: {bucket}/{stratum}"
            )

    selected: list[dict[str, Any]] = []
    for group in groups:
        group_rows = [
            selected_by_slot[slot]
            for slot, slot_group in enumerate(slots)
            if slot_group == group
        ]
        group_rows.sort(key=lambda row: (order_hash(str(row["id"])), str(row["id"])))
        selected.extend(deepcopy(row) for row in group_rows)
    return selected


def select(
    inventory: Mapping[str, Any],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
) -> dict[str, Any]:
    rows = validate_inventory(inventory)
    if any(
        row["id"] in exposed_cases or row["article_sha256"] in exposed_articles
        for row in rows
    ):
        raise SelectionError("accepted inventory contains a recorded exposure")
    validation = _match_slots(rows)
    for row in validation:
        row.pop("audit_only_eligible_candidate", None)
    validation_ids = [str(row["id"]) for row in validation]
    articles = [str(row["article_sha256"]) for row in validation]
    if (
        len(validation) != 64
        or len(set(validation_ids)) != 64
        or len(set(articles)) != 64
        or any(
            sum(
                row["prefix_bucket"] == bucket
                and row["granite_prefix_quantile_stratum"] == stratum
                for row in validation
            )
            != 8
            for bucket in BUCKETS
            for stratum in STRATA
        )
    ):
        raise SelectionError("selected DEV64 identity or quota contract changed")

    wrong_source_ids: dict[str, str] = {}
    wrong_source_evidence: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        bucket_rows = [row for row in validation if row["prefix_bucket"] == bucket]
        if len(bucket_rows) != 32:
            raise SelectionError("exact DEV32 per prefix bucket required")
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            if row["article_sha256"] == donor["article_sha256"]:
                raise SelectionError("wrong-source donor must use a different article")
            wrong_source_ids[str(row["id"])] = str(donor["id"])
            wrong_source_evidence.append(
                {
                    "case_id": row["id"],
                    "case_article_sha256": row["article_sha256"],
                    "donor_case_id": donor["id"],
                    "donor_article_sha256": donor["article_sha256"],
                    "prefix_bucket": bucket,
                    "method": "cyclic_next_within_bucket",
                }
            )
    return {
        "schema": "olmo-granite-primary-capacity-selected-cohort/v1",
        "selection_seed": SEED,
        "runtime_seed": RUNTIME_SEED,
        "selection_outcome_blind": True,
        "validation_cases": validation,
        "validation_ids": validation_ids,
        "validation_order_sha256": canonical(validation_ids),
        "wrong_source_ids": wrong_source_ids,
        "wrong_source_evidence": wrong_source_evidence,
        **FLAGS,
    }
