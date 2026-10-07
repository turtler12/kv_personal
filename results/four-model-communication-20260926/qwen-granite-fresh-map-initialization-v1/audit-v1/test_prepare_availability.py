from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "prepare_availability.py"
RESULTS = HERE.parents[1]


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module() -> Any:
    return load(DRIVER, "fresh_map_audit_test")


def install_review(audit: Any, path: Path) -> None:
    files = {
        audit.SELF.name: audit.read_regular(audit.SELF)[1],
        audit.TEST.name: audit.read_regular(audit.TEST)[1],
    }
    path.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-fresh-map-initialization-audit-code-review/v1",
                "verdict": "APPROVE_ONE_CPU_OUTCOME_BLIND_AVAILABILITY_AUDIT",
                "approved": True,
                "files": files,
                **audit.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    )


def test_exact_old_auditor_and_new_study_pins() -> None:
    audit = module()
    raws, bindings, _ = audit.snapshot_pins()
    assert len(raws["old_driver"]) == 23227
    assert bindings["old_driver"]["sha256"] == audit.PINNED["old_driver"][2]
    assert (
        bindings["proposal"]["sha256"]
        == "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759"
    )
    assert (
        bindings["selection_contract_candidate"]["sha256"]
        == "cd724c51ddf2aa848dda705723f092bf9af11be4a166364d7ab793e528e45a82"
    )


def test_missing_independent_review_blocks_preparation(
    monkeypatch, tmp_path: Path
) -> None:
    audit = module()
    monkeypatch.setattr(audit, "CODE_REVIEW", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        audit.prepare_module()


def test_wrapper_changes_schema_and_bindings_only() -> None:
    audit = module()
    pinned = {
        name: {"path": f"/{name}", "bytes": 1, "sha256": "0" * 64}
        for name in audit.PINNED
    }
    identities = {name: (1, index, 1, 1) for index, name in enumerate(pinned)}
    code = {"wrapper": {"path": "/wrapper", "bytes": 1, "sha256": "1" * 64}}
    code_identities = {"wrapper": (1, 100, 1, 1)}

    def old_patch(original: Any, *_args: Any, **_kwargs: Any) -> None:
        original.build_payload = lambda *_a, **_k: {
            "schema": "old/v1",
            "input_bindings": {},
            "payload_sha256": "old",
        }
        original._revalidate_identities = lambda *_a, **_k: None

    container = SimpleNamespace(patch_original=old_patch)
    audit.patch_old(container, pinned, identities, code, code_identities)
    original = SimpleNamespace(canonical=lambda value: "new-canonical")
    container.patch_original(original)
    payload = original.build_payload()
    assert payload["schema"] == audit.SCHEMA
    study = payload["input_bindings"]["fresh_map_initialization_study"]
    assert study["exposure_parser_changed"] is False
    assert study["exposure_exemptions_added"] is False
    assert payload["payload_sha256"] == "new-canonical"


def test_accepted_parser_exposes_e64_deduplicates_d_and_exposes_norm_train64() -> None:
    identity_parser = load(
        RESULTS
        / "qwen-granite-latent-capacity-v1/availability-identity-contract-v1/prepare_availability.py",
        "fresh_map_identity_parser_test",
    )
    cohort_path = (
        RESULTS / "qwen-granite-direct-map-quality-v1/cohort-v1/data-v1/cases-v1.json"
    )
    decomposition_path = (
        RESULTS / "qwen-granite-cache-error-decomposition-v1/summary-v1.json"
    )
    normalization_path = (
        RESULTS
        / "qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1/selection-v1.json"
    )

    e_articles, e_cases, e_audit_only = identity_parser.identities_from_raw(
        cohort_path, cohort_path.read_bytes()
    )
    d_articles, d_cases, d_audit_only = identity_parser.identities_from_raw(
        decomposition_path, decomposition_path.read_bytes()
    )
    n_articles, n_cases, n_audit_only = identity_parser.identities_from_raw(
        normalization_path, normalization_path.read_bytes()
    )

    decomposition = json.loads(decomposition_path.read_bytes())
    assert len(e_articles) == len(e_cases) == 64
    assert decomposition["cases"] == 64
    assert d_articles == set() and d_cases == set()
    assert len(n_articles) == len(n_cases) == 64
    assert e_audit_only is d_audit_only is n_audit_only is False


def test_accepted_kernel_contract_has_neutral_3513_pool_and_35_dependencies() -> None:
    accepted = json.loads(
        (
            RESULTS
            / "qwen-granite-direct-map-quality-v1/audit-contract-v2/availability-audit-v2.json"
        ).read_bytes()
    )
    assert accepted["source_inventory"]["accepted_rows"] == 3513
    assert (
        len(
            accepted["dependency_receipt"]["current_runtime_dependency_closure"][
                "files"
            ]
        )
        == 35
    )
    assert accepted["feasibility"] == {
        "assignment_article_ids_persisted": False,
        "assignment_case_ids_persisted": False,
        "globally_article_disjoint_assignment_exists": True,
        "required_cases": 64,
        "required_per_bucket": 32,
        "required_per_bucket_quartile": 8,
        "selection_performed": False,
    }


def test_reviewed_module_load_uses_canonical_old_file(
    monkeypatch, tmp_path: Path
) -> None:
    audit = module()
    review = tmp_path / "review.json"
    install_review(audit, review)
    monkeypatch.setattr(audit, "CODE_REVIEW", review)
    loaded = audit.prepare_module()
    assert Path(loaded.__file__) == audit.OLD_DRIVER
