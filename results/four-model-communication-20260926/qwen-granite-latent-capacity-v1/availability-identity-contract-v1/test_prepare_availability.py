from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "latent_capacity_availability", HERE / "prepare_availability.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def candidate(
    bucket: str, stratum: str, index: int, *, article: str | None = None
) -> dict[str, Any]:
    article_id = article or audit.canonical([bucket, stratum, index])
    return {
        "id": f"wikitext-dev-{article_id[:24]}",
        "article_sha256": article_id,
        "corpus_revision": "0123456789abcdef",
        "source_file_sha256": {"train.parquet": "f" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {"granite_prefix_tokens": 64},
        "document": f"different prefix geometry {bucket}",
        "document_sha256": audit.canonical([bucket, article_id]),
        "continuation": " continuation",
        "continuation_sha256": audit.canonical(["continuation", bucket, article_id]),
    }


def candidates(
    *, shared_between_buckets: bool = False
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {bucket: [] for bucket in audit.BUCKETS}
    for bucket_index, bucket in enumerate(audit.BUCKETS):
        for stratum_index, stratum in enumerate(audit.STRATA):
            for index in range(8):
                article_bucket = audit.BUCKETS[0] if shared_between_buckets else bucket
                result[bucket].append(
                    candidate(
                        bucket,
                        stratum,
                        index,
                        article=audit.canonical([article_bucket, stratum_index, index]),
                    )
                )
    return result


def audit_envelope() -> dict[str, Any]:
    value = {
        "schema": audit.AUDIT_SCHEMA,
        "state": "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED",
        "input_bindings": {},
        "dependency_receipt": {},
        "exposure_closure": {},
        "inventory": {
            "split": "dev",
            "study_split": "candidate_validation",
            "eligible_candidates": [],
            "eligible_case_ids_sha256": audit.canonical([]),
            "eligible_inventory_sha256": audit.canonical([]),
            "selection_performed": False,
        },
        "counts": {},
        "feasibility": {
            "required_cases": 64,
            "required_per_bucket": 32,
            "required_per_bucket_quartile": 8,
            "globally_article_disjoint_assignment_exists": True,
            "assignment_case_ids_persisted": False,
            "assignment_article_ids_persisted": False,
            "selection_performed": False,
        },
        "inventory_policy": {
            "audit_only": True,
            "candidates_are_not_exposures": True,
            "split": "dev",
            "study_split": "candidate_validation",
            "required_per_bucket_quartile": 8,
            "selection_performed": False,
        },
        "data_selected": False,
        "selection_performed": False,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "outcome_values_used": False,
        **audit.FLAGS,
    }
    value["payload_sha256"] = audit.canonical(value)
    return value


def test_approved_proposal_and_reviewed_dependencies_are_exactly_bound() -> None:
    validated = audit.validate_inputs()
    lineage = validated["bindings"]["availability_identity_contract_lineage"]
    assert set(lineage) == set(audit.RETRY_LINEAGE)
    assert (
        lineage["identity_contract_amendment"]["sha256"]
        == (audit.RETRY_LINEAGE["identity_contract_amendment"][2])
    )
    assert validated["bindings"]["proposal"]["sha256"] == audit.PROPOSAL_SHA256
    assert (
        validated["bindings"]["proposal_review"]["sha256"]
        == audit.PROPOSAL_REVIEW_SHA256
    )
    assert (
        validated["bindings"]["reviewed_exposure_auditor"]["sha256"]
        == audit.BASE_SHA256
    )
    assert validated["bindings"]["accepted_matched_fresh_comparison"]["sha256"] == (
        audit.COMPARISON_SHA256
    )


def test_dev_inventory_proves_full_balanced_article_disjoint_feasibility_without_selection() -> (
    None
):
    inventory, counts, feasibility = audit.freeze_dev_inventory(
        candidates(), exposed_articles=set(), exposed_cases=set()
    )
    assert len(inventory["eligible_candidates"]) == 64
    assert inventory["selection_performed"] is False
    assert feasibility == {
        "required_cases": 64,
        "required_per_bucket": 32,
        "required_per_bucket_quartile": 8,
        "globally_article_disjoint_assignment_exists": True,
        "assignment_case_ids_persisted": False,
        "assignment_article_ids_persisted": False,
        "selection_performed": False,
    }
    assert all(
        counts[bucket]["by_quartile"] == {stratum: 8 for stratum in audit.STRATA}
        for bucket in audit.BUCKETS
    )
    assert all(
        row["audit_only_eligible_candidate"] is True
        for row in inventory["eligible_candidates"]
    )
    assert all(
        "order" not in key and "rank" not in key
        for row in inventory["eligible_candidates"]
        for key in row
    )


def test_inventory_is_neutral_and_independent_of_candidate_input_order() -> None:
    first = candidates()
    second = {bucket: list(reversed(rows)) for bucket, rows in first.items()}
    first_inventory, first_counts, first_feasibility = audit.freeze_dev_inventory(
        first, exposed_articles=set(), exposed_cases=set()
    )
    second_inventory, second_counts, second_feasibility = audit.freeze_dev_inventory(
        second, exposed_articles=set(), exposed_cases=set()
    )
    assert second_inventory == first_inventory
    assert second_counts == first_counts
    assert second_feasibility == first_feasibility
    assert "selection_seed" not in audit_envelope()


def test_raw_stratum_counts_do_not_substitute_for_global_article_matching() -> None:
    with pytest.raises(audit.AuditError, match="globally article-disjoint"):
        audit.freeze_dev_inventory(
            candidates(shared_between_buckets=True),
            exposed_articles=set(),
            exposed_cases=set(),
        )


def test_coherent_cross_bucket_alias_with_different_geometry_is_allowed() -> None:
    value = candidates()
    left = value[audit.BUCKETS[0]][0]
    right = value[audit.BUCKETS[1]][0]
    replacement = candidate(audit.BUCKETS[1], audit.STRATA[0], 100)
    value[audit.BUCKETS[1]].append(replacement)
    for field in (
        "id",
        "article_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
    ):
        right[field] = left[field]
    assert right["prefix_bucket"] != left["prefix_bucket"]
    assert right["document_sha256"] != left["document_sha256"]
    inventory, _counts, feasibility = audit.freeze_dev_inventory(
        value, exposed_articles=set(), exposed_cases=set()
    )
    assert sum(row["id"] == left["id"] for row in inventory["eligible_candidates"]) == 2
    assert feasibility["globally_article_disjoint_assignment_exists"] is True


def test_insufficient_stratum_fails_closed_without_fallback() -> None:
    value = candidates()
    value[audit.BUCKETS[0]].pop()
    with pytest.raises(audit.AuditError, match="globally article-disjoint"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_complete_exposure_union_excludes_case_and_article_before_feasibility() -> None:
    value = candidates()
    removed = value[audit.BUCKETS[0]][0]
    with pytest.raises(audit.AuditError, match="globally article-disjoint"):
        audit.freeze_dev_inventory(
            value,
            exposed_articles={removed["article_sha256"]},
            exposed_cases={removed["id"]},
        )


def test_exposure_of_coherent_alias_excludes_both_bucket_variants() -> None:
    value = candidates()
    left = value[audit.BUCKETS[0]][0]
    right = value[audit.BUCKETS[1]][0]
    value[audit.BUCKETS[1]].extend(
        [
            candidate(audit.BUCKETS[1], audit.STRATA[0], 100),
            candidate(audit.BUCKETS[1], audit.STRATA[0], 101),
        ]
    )
    for field in (
        "id",
        "article_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
    ):
        right[field] = left[field]
    with pytest.raises(audit.AuditError, match="globally article-disjoint"):
        audit.freeze_dev_inventory(
            value,
            exposed_articles={left["article_sha256"]},
            exposed_cases={left["id"]},
        )


@pytest.mark.parametrize(
    "outcome_field", ["loss", "kl", "logits", "correctness", "tensor_path"]
)
def test_outcome_or_tensor_fields_are_rejected_not_ranked(outcome_field: str) -> None:
    value = candidates()
    value[audit.BUCKETS[0]][0][outcome_field] = 0.0
    with pytest.raises(audit.AuditError, match="candidate schema changed"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_duplicate_case_or_article_within_bucket_is_fatal() -> None:
    value = candidates()
    value[audit.BUCKETS[0]][1]["id"] = value[audit.BUCKETS[0]][0]["id"]
    with pytest.raises(audit.AuditError, match="duplicate case/article"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_same_case_id_with_different_article_across_buckets_is_fatal() -> None:
    value = candidates()
    value[audit.BUCKETS[1]][0]["id"] = value[audit.BUCKETS[0]][0]["id"]
    assert (
        value[audit.BUCKETS[1]][0]["article_sha256"]
        != value[audit.BUCKETS[0]][0]["article_sha256"]
    )
    with pytest.raises(audit.AuditError, match="case identity is incoherent"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("corpus_revision", "different-revision"),
        ("source_file_sha256", {"train.parquet": "e" * 64}),
        ("split", "train"),
        ("study_split", "training"),
    ],
)
def test_cross_bucket_alias_with_conflicting_provenance_is_fatal(
    field: str, replacement: Any
) -> None:
    value = candidates()
    left = value[audit.BUCKETS[0]][0]
    right = value[audit.BUCKETS[1]][0]
    for identity_field in (
        "id",
        "article_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
    ):
        right[identity_field] = left[identity_field]
    right[field] = replacement
    with pytest.raises(audit.AuditError):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_same_article_attached_to_different_case_ids_across_buckets_is_fatal() -> None:
    value = candidates()
    left = value[audit.BUCKETS[0]][0]
    right = value[audit.BUCKETS[1]][0]
    right["article_sha256"] = left["article_sha256"]
    right["corpus_revision"] = left["corpus_revision"]
    right["source_file_sha256"] = left["source_file_sha256"]
    assert right["id"] != left["id"]
    with pytest.raises(audit.AuditError, match="different case IDs"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_split_or_bucket_mixing_is_fatal() -> None:
    value = candidates()
    value[audit.BUCKETS[0]][0]["split"] = "train"
    with pytest.raises(audit.AuditError, match="candidate schema changed"):
        audit.freeze_dev_inventory(value, exposed_articles=set(), exposed_cases=set())


def test_audit_snapshot_is_not_reclassified_as_exposure_but_selected_variant_is_fatal(
    tmp_path: Path,
) -> None:
    exposure = {
        "schema": "synthetic-recorded-exposure/v1",
        "case_ids": ["prior-case"],
        "article_sha256s": ["a" * 64],
    }
    (tmp_path / "prior.json").write_text(json.dumps(exposure))
    envelope = audit_envelope()
    (tmp_path / "audit.json").write_text(json.dumps(envelope))
    articles, cases, inputs, audit_only = audit.exposure_inventory(
        results_root=tmp_path
    )
    assert articles == {"a" * 64}
    assert cases == {"prior-case"}
    assert len(inputs) == 1
    assert len(audit_only) == 1

    envelope["data_selected"] = True
    body = {key: child for key, child in envelope.items() if key != "payload_sha256"}
    envelope["payload_sha256"] = audit.canonical(body)
    (tmp_path / "audit.json").write_text(json.dumps(envelope))
    with pytest.raises(audit.AuditError, match="malformed or selected"):
        audit.exposure_inventory(results_root=tmp_path)


def test_atomic_publication_is_exclusive_and_leaves_existing_bytes(
    tmp_path: Path,
) -> None:
    target = tmp_path / "audit.json"
    audit._exclusive_json(target, {"first": True})
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        audit._exclusive_json(target, {"second": True})
    assert target.read_bytes() == original
    assert not list(tmp_path.glob(".audit.json.tmp-*"))


def test_changed_dependency_is_rejected_before_its_code_executes(
    tmp_path: Path,
) -> None:
    sentinel = tmp_path / "executed"
    dependency = tmp_path / "dependency.py"
    dependency.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n"
    )
    with pytest.raises(audit.AuditError, match="changed before import"):
        audit._compile(
            dependency,
            "must_not_execute",
            {"bytes": dependency.stat().st_size, "sha256": "0" * 64},
        )
    assert not sentinel.exists()


def test_full_current_exposure_parser_preflight_does_not_enumerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        audit,
        "enumerate_dev_candidates",
        lambda _validated: pytest.fail(
            "DEV enumeration must not run during exposure preflight"
        ),
    )
    articles, cases, inputs, audit_only = audit.exposure_inventory()
    assert articles
    assert cases
    assert inputs
    assert isinstance(audit_only, list)


def test_run_failure_is_one_shot_and_does_not_claim_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output.json"
    failure = tmp_path / "failure.json"
    monkeypatch.setattr(
        audit,
        "validate_inputs",
        lambda: (_ for _ in ()).throw(audit.AuditError("stop")),
    )
    with pytest.raises(audit.AuditError, match="stop"):
        audit.run(output=output, failure=failure)
    receipt = json.loads(failure.read_text())
    assert not output.exists()
    assert receipt["selection_performed"] is False
    assert receipt["tensor_values_read"] is False
    assert receipt["outcome_values_used"] is False
    with pytest.raises(audit.AuditError, match="one-shot"):
        audit.run(output=output, failure=failure)
