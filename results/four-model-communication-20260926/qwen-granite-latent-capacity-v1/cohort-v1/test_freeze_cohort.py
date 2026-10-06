from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import threading
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


freeze = load("latent_capacity_freezer", "freeze_cohort.py")
selector = load("latent_capacity_selector_for_freezer_test", "select_frozen_cohort.py")


@pytest.fixture(autouse=True)
def restore_fixed_hashes() -> Any:
    original = dict(freeze.FIXED_SHA256)
    yield
    freeze.FIXED_SHA256.clear()
    freeze.FIXED_SHA256.update(original)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def binding(path: Path) -> dict[str, Any]:
    return freeze.read_regular(path)[1]


def candidate(bucket: str, stratum: str, index: int) -> dict[str, Any]:
    article = selector.canonical([bucket, stratum, index])
    return {
        "id": f"wikitext-dev-{article[:24]}",
        "article_sha256": article,
        "corpus_revision": "0123456789abcdef",
        "source_file_sha256": {"dev.parquet": "f" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {
            "qwen3": {"prefix_tokens": 250 + index},
            "granite": {"prefix_tokens": 240 + index},
        },
        "document": f"prefix {bucket} {stratum} {index}",
        "document_sha256": selector.canonical(["document", article]),
        "continuation": " continuation",
        "continuation_sha256": selector.canonical(["continuation", article]),
        "audit_only_eligible_candidate": True,
    }


def inventory() -> dict[str, Any]:
    rows = [
        candidate(bucket, stratum, index)
        for bucket in selector.BUCKETS
        for stratum in selector.STRATA
        for index in range(10)
    ]
    return {
        "split": "dev",
        "study_split": "candidate_validation",
        "eligible_candidates": rows,
        "eligible_case_ids_sha256": freeze.canonical([row["id"] for row in rows]),
        "eligible_inventory_sha256": freeze.canonical(rows),
        "selection_performed": False,
    }


def make_audit(
    audit_path: Path,
    exposure_inputs: list[dict[str, Any]],
    *,
    article_count: int,
    case_count: int,
) -> dict[str, Any]:
    neutral = inventory()
    counts = {
        bucket: {
            "eligible": 40,
            "by_quartile": {stratum: 10 for stratum in selector.STRATA},
        }
        for bucket in selector.BUCKETS
    }
    payload = {
        "schema": "qwen-granite-latent-capacity-availability-audit/v1",
        "state": "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED",
        "input_bindings": {"synthetic_test": {"sha256": "1" * 64}},
        "dependency_receipt": {"offline_tokenizers": True},
        "exposure_closure": {
            "article_count": article_count,
            "case_count": case_count,
            "inputs": exposure_inputs,
            "inputs_sha256": freeze.canonical(exposure_inputs),
            "audit_only_snapshots_ignored_as_exposure": [],
            "identity_extraction_only": True,
            "outcome_fields_used": False,
            "complete_matched_fresh_study_required": True,
            "future_selector_requires_exact_current_closure": True,
        },
        "inventory": neutral,
        "counts": counts,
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
        **freeze.FLAGS,
    }
    payload["payload_sha256"] = freeze.canonical(payload)
    write_json(audit_path, payload)
    return payload


def make_contract(tmp_path: Path) -> dict[str, Any]:
    exposure_articles = {"e" * 64}
    exposure_cases = {"old-case"}
    exposure_inputs = [
        {
            "path": str(tmp_path / "recorded.json"),
            "bytes": 10,
            "sha256": "2" * 64,
            "article_count": 1,
            "case_count": 1,
        }
    ]
    audit_path = tmp_path / "availability-audit-v1.json"
    acceptance_path = tmp_path / "availability-audit-independent-acceptance-v1.json"
    freezer_review_path = tmp_path / "freezer-code-review-v1.json"
    audit = make_audit(audit_path, exposure_inputs, article_count=1, case_count=1)
    overrides = {
        "availability-audit-v1.json": audit_path,
        "availability-audit-independent-acceptance-v1.json": acceptance_path,
        "freezer-code-review-v1.json": freezer_review_path,
    }
    paths = freeze.configured_paths(overrides)
    bindings = {
        name: binding(path)
        for name, path in paths.items()
        if name
        not in {
            "availability-audit-independent-acceptance-v1.json",
            "freezer-code-review-v1.json",
        }
    }
    eligible = audit["inventory"]["eligible_candidates"]
    acceptance = {
        "schema": "qwen-granite-latent-capacity-availability-audit-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_LATENT_CAPACITY_ELIGIBILITY_INVENTORY",
        "approved": True,
        "reviewed_by": "synthetic_independent_reviewer",
        "selection_implementation_approved": True,
        "data_selection_approved": False,
        "assignment_persisted": False,
        "adapter_implementation_approved": False,
        "gpu_execution_approved": False,
        "global_article_disjoint_64_matching_replayed": True,
        "proposal": bindings["PROPOSAL.md"],
        "proposal_review": bindings["proposal-independent-review-v1.json"],
        "original_failure": bindings["availability-audit-failure-v1.json"],
        "original_failure_evidence": bindings["original-failure-evidence-v1.json"],
        "amendment": bindings["IDENTITY-CONTRACT-AMENDMENT.md"],
        "amendment_review": bindings["amendment-independent-review-v1.json"],
        "auditor": bindings["prepare_availability_identity_contract.py"],
        "auditor_tests": bindings["test_prepare_availability_identity_contract.py"],
        "auditor_code_review": bindings["identity-contract-code-review-v1.json"],
        "audit": bindings["availability-audit-v1.json"],
        "audit_payload_sha256": audit["payload_sha256"],
        "audit_input_bindings_sha256": freeze.canonical(audit["input_bindings"]),
        "dependency_receipt_sha256": freeze.canonical(audit["dependency_receipt"]),
        "eligible_rows": len(eligible),
        "eligible_case_ids_sha256": audit["inventory"]["eligible_case_ids_sha256"],
        "eligible_inventory_sha256": audit["inventory"]["eligible_inventory_sha256"],
        "counts": audit["counts"],
        "exposure_articles": 1,
        "exposure_cases": 1,
        "exposure_input_files": 1,
        "exposure_inputs_sha256": audit["exposure_closure"]["inputs_sha256"],
        **freeze.FLAGS,
    }
    write_json(acceptance_path, acceptance)
    bindings["availability-audit-independent-acceptance-v1.json"] = binding(
        acceptance_path
    )
    review = {
        "schema": "qwen-granite-latent-capacity-cohort-freezer-code-review/v1",
        "verdict": "APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER",
        "approved": True,
        "reviewed_by": "synthetic_independent_reviewer",
        "files": {name: bindings[name] for name in freeze.REVIEWED_FILES},
        **freeze.FLAGS,
    }
    write_json(freezer_review_path, review)
    freeze.FIXED_SHA256["availability-audit-v1.json"] = binding(audit_path)["sha256"]
    freeze.FIXED_SHA256["availability-audit-independent-acceptance-v1.json"] = binding(
        acceptance_path
    )["sha256"]
    audit_only = [{**binding(audit_path), "parse_status": "audit_only_not_exposure"}]
    return {
        "paths": overrides,
        "exposure": (exposure_articles, exposure_cases, exposure_inputs, audit_only),
        "audit": audit,
        "audit_path": audit_path,
        "acceptance_path": acceptance_path,
        "freezer_review_path": freezer_review_path,
    }


def validate_contract(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    contract = make_contract(tmp_path)
    validated = freeze.validate_prerequisites(
        paths=contract["paths"], current_exposure=contract["exposure"]
    )
    return contract, validated


def test_configured_review_bindings_are_exact_and_side_effect_free() -> None:
    values = freeze.review_bindings()
    assert set(values) == freeze.REVIEWED_FILES
    assert (
        values["select_frozen_cohort.py"]["sha256"]
        == freeze.FIXED_SHA256["select_frozen_cohort.py"]
    )
    assert values["selector-code-review-v1.json"]["sha256"] == (
        "f62975c35188f4bb4d05b7cdaa7f769ec95531e940a73c610dc16c7184036c77"
    )


def test_synthetic_prerequisites_and_selector_produce_capture_compatible_dev64(
    tmp_path: Path,
) -> None:
    _, validated = validate_contract(tmp_path)
    payload = freeze.finalize(validated)
    assert payload["schema"] == "qwen-granite-latent-capacity-cases/v1"
    assert len(payload["validation_cases"]) == len(payload["validation_ids"]) == 64
    assert len(set(payload["validation_ids"])) == 64
    assert len({row["article_sha256"] for row in payload["validation_cases"]}) == 64
    assert payload["validation_order_sha256"] == freeze.canonical(
        payload["validation_ids"]
    )
    assert len(payload["wrong_source_ids"]) == 64
    assert len(payload["wrong_source_evidence"]) == 64
    assert payload["source_prefix_tokens_total"] == sum(
        row["render_checks"]["qwen3"]["prefix_tokens"]
        for row in payload["validation_cases"]
    )
    storage = payload["storage_projection"]
    assert storage["source_capture_raw_bytes"] == (
        payload["source_prefix_tokens_total"] * 36 * 2048 * 4
    )
    assert storage["source_capture_files"] == 64
    assert storage["training_cases"] == storage["training_source_capture_files"] == 0
    assert storage["training_recollection_performed"] is False
    assert payload["payload_sha256"] == freeze.canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    assert all(payload[key] is False for key in freeze.FLAGS)


def test_selected_row_or_donor_mutation_is_rejected(tmp_path: Path) -> None:
    _, validated = validate_contract(tmp_path)
    reviewed = validated["selector"]

    class MutatingSelector:
        BUCKETS = reviewed.BUCKETS

        @staticmethod
        def select(*args: Any, **kwargs: Any) -> dict[str, Any]:
            value = reviewed.select(*args, **kwargs)
            value["validation_cases"][0]["document"] = "changed"
            return value

    validated["selector"] = MutatingSelector
    with pytest.raises(freeze.FreezeError, match="accepted audit inventory"):
        freeze.finalize(validated)

    _, validated = validate_contract(tmp_path / "donor")
    reviewed = validated["selector"]

    class DonorSelector:
        BUCKETS = reviewed.BUCKETS

        @staticmethod
        def select(*args: Any, **kwargs: Any) -> dict[str, Any]:
            value = reviewed.select(*args, **kwargs)
            first = value["validation_ids"][0]
            value["wrong_source_ids"][first] = first
            return value

    validated["selector"] = DonorSelector
    with pytest.raises(freeze.FreezeError, match="donor contract"):
        freeze.finalize(validated)


def test_exposure_or_review_tamper_fails_before_selection(tmp_path: Path) -> None:
    contract = make_contract(tmp_path)
    articles, cases, inputs, audit_only = contract["exposure"]
    with pytest.raises(freeze.FreezeError, match="exposure closure"):
        freeze.validate_prerequisites(
            paths=contract["paths"],
            current_exposure=(articles | {"a" * 64}, cases, inputs, audit_only),
        )
    review = json.loads(contract["freezer_review_path"].read_text())
    review["files"]["select_frozen_cohort.py"]["sha256"] = "0" * 64
    write_json(contract["freezer_review_path"], review)
    with pytest.raises(freeze.FreezeError, match="code review"):
        freeze.validate_prerequisites(
            paths=contract["paths"], current_exposure=contract["exposure"]
        )


def test_read_regular_rejects_symlink_and_same_size_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target.json"
    target.write_bytes(b'{"a":1}')
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(freeze.FreezeError, match="nonsymlink"):
        freeze.read_regular(link)

    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"b":2}')
    real_read = os.read
    replaced = False

    def swapping_read(descriptor: int, count: int) -> bytes:
        nonlocal replaced
        chunk = real_read(descriptor, count)
        if chunk and not replaced:
            replaced = True
            os.replace(replacement, target)
        return chunk

    monkeypatch.setattr(freeze.os, "read", swapping_read)
    with pytest.raises(freeze.FreezeError, match="changed during read"):
        freeze.read_regular(target)


def test_exclusive_publication_preserves_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "cases-v1.json"
    freeze._publish(output, {"value": 1})
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        freeze._publish(output, {"value": 2})
    assert output.read_bytes() == original


def test_durable_claim_allows_exactly_one_concurrent_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "data-v1/cases-v1.json"
    failure = tmp_path / "data-v1/cohort-freeze-failure-v1.json"
    claim = tmp_path / "data-v1/cohort-freeze-v1.claim"
    local = threading.local()
    entered: list[str] = []
    start = threading.Barrier(2)

    class Auditor:
        @staticmethod
        def exposure_inventory() -> tuple[set[str], set[str], list[Any], list[Any]]:
            return set(), set(), [], []

    def prerequisites() -> dict[str, Any]:
        mode = local.mode
        entered.append(mode)
        return {"mode": mode, "auditor": Auditor(), "exposure": (set(), set(), [], [])}

    def finish(validated: dict[str, Any]) -> dict[str, Any]:
        if validated["mode"] == "failure":
            raise freeze.FreezeError("synthetic winner failure")
        return {"schema": "synthetic-success/v1"}

    monkeypatch.setattr(freeze, "validate_prerequisites", prerequisites)
    monkeypatch.setattr(freeze, "finalize", finish)

    def attempt(mode: str) -> tuple[str, str]:
        local.mode = mode
        start.wait()
        try:
            freeze.run(output=output, failure=failure, claim=claim)
            return mode, "success"
        except freeze.FreezeError as error:
            return mode, str(error)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(attempt, ("success", "failure")))

    assert len(entered) == 1
    assert sum(path.exists() for path in (output, failure)) == 1
    assert claim.is_file() and not claim.is_symlink()
    claim_payload = json.loads(claim.read_text())
    assert claim_payload["schema"] == (
        "qwen-granite-latent-capacity-cohort-freeze-claim/v1"
    )
    assert claim_payload["claim_acquired_before_phase_checks"] is True
    assert sum("claim already exists" in result for _, result in results) == 1
    with pytest.raises(freeze.FreezeError, match="claim already exists"):
        freeze.run(output=output, failure=failure, claim=claim)
    assert sum(path.exists() for path in (output, failure)) == 1


def test_actual_audit_acceptance_static_preflight_without_exposure_scan(
    tmp_path: Path,
) -> None:
    audit = json.loads(freeze.AUDIT.read_text())
    closure = audit["exposure_closure"]
    audit_binding = binding(freeze.AUDIT)
    articles = {f"article-{index}" for index in range(closure["article_count"])}
    cases = {f"case-{index}" for index in range(closure["case_count"])}
    exposure = (
        articles,
        cases,
        closure["inputs"],
        [{**audit_binding, "parse_status": "audit_only_not_exposure"}],
    )
    review_path = tmp_path / "freezer-code-review-v1.json"
    overrides = {"freezer-code-review-v1.json": review_path}
    bindings = freeze.review_bindings(overrides)
    write_json(
        review_path,
        {
            "schema": "qwen-granite-latent-capacity-cohort-freezer-code-review/v1",
            "verdict": "APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER",
            "approved": True,
            "reviewed_by": "synthetic_static_preflight",
            "files": bindings,
            **freeze.FLAGS,
        },
    )
    validated = freeze.validate_prerequisites(
        paths=overrides, current_exposure=exposure
    )
    assert validated["audit"]["payload_sha256"] == audit["payload_sha256"]
