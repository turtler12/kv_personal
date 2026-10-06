from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "direct_map_quality_availability", HERE / "prepare_availability.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def install_review(tmp_path: Path) -> Path:
    review = tmp_path / "audit-code-review-v1.json"
    files = {}
    for path in (audit.SELF, audit.TEST):
        raw = path.read_bytes()
        files[path.name] = {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": audit.hashlib.sha256(raw).hexdigest(),
        }
    review.write_text(
        json.dumps(
            {
                "schema": audit.REVIEW_SCHEMA,
                "verdict": audit.REVIEW_VERDICT,
                "approved": True,
                "files": files,
                "scope": "One outcome-blind CPU-only availability audit; no selection.",
                **audit.FLAGS,
            },
            sort_keys=True,
        )
    )
    audit.__dict__["CODE_REVIEW"] = review
    return review


def candidate(bucket: str, stratum: str, index: int) -> dict[str, Any]:
    article = audit.canonical([bucket, stratum, index])
    return {
        "id": f"wikitext-dev-{article[:24]}",
        "article_sha256": article,
        "corpus_revision": "revision",
        "source_file_sha256": {"dev.parquet": "f" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {"granite_prefix_tokens": 64},
        "document": "document",
        "document_sha256": audit.canonical(["document", article]),
        "continuation": " continuation",
        "continuation_sha256": audit.canonical(["continuation", article]),
    }


def grouped() -> dict[str, list[dict[str, Any]]]:
    return {
        bucket: [
            candidate(bucket, stratum, index)
            for stratum in audit.STRATA
            for index in range(8)
        ]
        for bucket in audit.BUCKETS
    }


def test_actual_reviewed_lineage_and_four_tokenizers_are_bound() -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, _compatibility, _legacy, rows, accepted = (
        audit._validate_lineage(raws, bindings)
    )
    assert auditor.freeze_dev_inventory
    assert sum(len(value) for value in rows.values()) == 3513
    assert accepted["dependency_receipt"]["accepted_inventory_dependency_equivalence"][
        "four_tokenizers"
    ] == [
        "granite",
        "olmo2",
        "phi3",
        "qwen3",
    ]
    assert bindings["proposal"]["sha256"] == (
        "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797"
    )
    current = _validator.snapshot_runtime_dependencies(
        raws["runtime_dependency_manifest"]
    )
    assert (
        current == accepted["dependency_receipt"]["current_runtime_dependency_closure"]
    )
    assert {
        row["name"].split("/", 1)[0]
        for row in current["files"]
        if row["kind"] == "tokenizer"
    } == {"granite", "olmo2", "phi3", "qwen3"}


def test_unapproved_review_never_executes_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    review = json.loads(raws["proposal_review"])
    review["verdict"] = "REJECT"
    raws["proposal_review"] = json.dumps(review).encode()
    executed = False

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal executed
        executed = True
        raise AssertionError("unreviewed dependency executed")

    monkeypatch.setattr(audit, "_compile", forbidden)
    with pytest.raises(audit.AuditError, match="proposal review"):
        audit._validate_lineage(raws, bindings)
    assert executed is False


def test_fixed_pool_refilter_proves_balanced_global_feasibility_without_selection() -> (
    None
):
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, _compatibility, _legacy, _rows, accepted = (
        audit._validate_lineage(raws, bindings)
    )
    payload = audit.build_payload(
        bindings=bindings,
        accepted=accepted,
        auditor=auditor,
        grouped=grouped(),
        exposure=(set(), set(), [], []),
        runtime_dependency_closure=accepted["dependency_receipt"][
            "current_runtime_dependency_closure"
        ],
    )
    assert payload["selection_performed"] is False
    assert payload["data_selected"] is False
    assert payload["source_inventory"]["conservative_refilter_only"] is True
    assert payload["source_inventory"]["current_eligible_rows"] == 64
    assert payload["feasibility"]["globally_article_disjoint_assignment_exists"] is True
    assert all(
        payload["counts"][bucket]["by_quartile"]
        == {stratum: 8 for stratum in audit.STRATA}
        for bucket in audit.BUCKETS
    )


def test_current_exposure_is_excluded_before_feasibility() -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, _compatibility, _legacy, _rows, accepted = (
        audit._validate_lineage(raws, bindings)
    )
    value = grouped()
    exposed = value[audit.BUCKETS[0]][0]
    with pytest.raises(RuntimeError, match="globally article-disjoint"):
        audit.build_payload(
            bindings=bindings,
            accepted=accepted,
            auditor=auditor,
            grouped=value,
            exposure=(
                {exposed["article_sha256"]},
                {exposed["id"]},
                [],
                [],
            ),
            runtime_dependency_closure=accepted["dependency_receipt"][
                "current_runtime_dependency_closure"
            ],
        )


def test_accepted_inventory_is_narrowly_audit_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, compatibility, legacy, _rows, _accepted = (
        audit._validate_lineage(raws, bindings)
    )
    audit._configure_exposure_parser(
        auditor,
        compatibility,
        legacy,
        Path(bindings["accepted_inventory"]["path"]),
        bindings["accepted_inventory"]["sha256"],
    )
    assert auditor.identities_from_raw(
        Path(bindings["accepted_inventory"]["path"]), raws["accepted_inventory"]
    ) == (set(), set(), True)
    changed = bytearray(raws["accepted_inventory"])
    changed[-2] = ord(" ") if changed[-2] != ord(" ") else ord("\t")
    with pytest.raises(audit.AuditError, match="audit-only inventory changed"):
        auditor.identities_from_raw(
            Path(bindings["accepted_inventory"]["path"]), bytes(changed)
        )


def test_current_n_cohort_and_layer_diagnostic_identities_are_not_ignored() -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, compatibility, legacy, _rows, _accepted = (
        audit._validate_lineage(raws, bindings)
    )
    audit._configure_exposure_parser(
        auditor,
        compatibility,
        legacy,
        Path(bindings["accepted_inventory"]["path"]),
        bindings["accepted_inventory"]["sha256"],
    )
    n_cases = (
        audit.RESULTS
        / "qwen-granite-cache-supervision-v1/cohort-v1/data-v1/cases-v1.json"
    )
    l_cases = audit.RESULTS / "qwen-granite-layer-correspondence-v1/cases-v1.json"
    n_articles, n_ids, n_audit_only = auditor.identities_from_raw(
        n_cases, n_cases.read_bytes()
    )
    l_articles, l_ids, l_audit_only = auditor.identities_from_raw(
        l_cases, l_cases.read_bytes()
    )
    assert (len(n_articles), len(n_ids), n_audit_only) == (64, 64, False)
    assert (len(l_articles), len(l_ids), l_audit_only) == (128, 128, False)


def test_legacy_exact_count_receipt_is_narrow_and_unknown_scalar_still_fails(
    tmp_path: Path,
) -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, compatibility, legacy, _rows, _accepted = (
        audit._validate_lineage(raws, bindings)
    )
    audit._configure_exposure_parser(
        auditor,
        compatibility,
        legacy,
        Path(bindings["accepted_inventory"]["path"]),
        bindings["accepted_inventory"]["sha256"],
    )
    exact = (
        audit.RESULTS
        / "qwen-granite-latent-capacity-v1/capture-v1/capture-independent-acceptance-v1.json"
    )
    assert auditor.identities_from_raw(exact, exact.read_bytes()) == (
        set(),
        set(),
        False,
    )
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"unique_case_ids": 64, "unique_articles": 64}))
    with pytest.raises(RuntimeError, match="ambiguous case identity"):
        auditor.identities_from_raw(unknown, unknown.read_bytes())


def test_publish_json_handles_partial_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = os.write

    def partial(descriptor: int, raw: bytes) -> int:
        return original(descriptor, raw[: max(1, len(raw) // 3)])

    monkeypatch.setattr(audit.os, "write", partial)
    output = tmp_path / "output.json"
    audit.publish_json(output, {"schema": "test", "value": "x" * 1000})
    assert json.loads(output.read_bytes())["value"] == "x" * 1000


def test_publish_json_rejects_swap_after_link_and_preserves_competitor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "output.json"
    competitor = b'{"schema":"competitor"}\n'
    original_link = os.link

    def swap_after_link(source: Path, destination: Path) -> None:
        original_link(source, destination)
        replacement = tmp_path / "replacement.json"
        replacement.write_bytes(competitor)
        os.replace(replacement, destination)

    monkeypatch.setattr(audit.os, "link", swap_after_link)
    with pytest.raises(audit.AuditError, match="identity or content changed"):
        audit.publish_json(output, {"schema": "expected"})
    assert output.read_bytes() == competitor


def test_final_identity_check_rejects_same_size_replacement(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_bytes(b'{"a":1}\n')
    _raw, binding, identity = audit.read_regular(path)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"b":2}\n')
    os.replace(replacement, path)
    with pytest.raises(audit.AuditError, match="changed before publication"):
        audit._revalidate_identities({"input": binding}, {"input": identity})


def test_run_acquires_claim_before_any_exposure_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_review(tmp_path)
    output = tmp_path / "out.json"
    failure = tmp_path / "failure.json"
    claim = tmp_path / "claim"

    def stop_after_claim() -> tuple[Any, ...]:
        assert claim.exists()
        raise audit.AuditError("synthetic stop")

    monkeypatch.setattr(audit, "snapshot_inputs", stop_after_claim)
    with pytest.raises(audit.AuditError, match="synthetic stop"):
        audit.run(output=output, failure=failure, claim=claim)
    assert claim.exists()
    receipt = json.loads(failure.read_bytes())
    assert receipt["selection_performed"] is False
    assert receipt["gpu_used"] is False
    assert output.exists() is False


@pytest.mark.parametrize("replaced", ["self", "review"])
def test_code_lineage_replacement_stops_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, replaced: str
) -> None:
    producer = tmp_path / "prepare_availability.py"
    tests = tmp_path / "test_prepare_availability.py"
    producer.write_bytes(audit.SELF.read_bytes())
    tests.write_bytes(audit.TEST.read_bytes())
    monkeypatch.setattr(audit, "SELF", producer)
    monkeypatch.setattr(audit, "TEST", tests)
    review = install_review(tmp_path)
    output, failure, claim = (
        tmp_path / "out.json",
        tmp_path / "failure.json",
        tmp_path / "claim",
    )
    closure = {"files": []}
    accepted_path = tmp_path / "accepted"
    accepted_path.write_text("accepted")
    accepted_identity = audit._identity(accepted_path.stat())
    accepted = {"dependency_receipt": {"current_runtime_dependency_closure": closure}}

    class Validator:
        @staticmethod
        def snapshot_runtime_dependencies(_raw):
            return closure

    class Auditor:
        @staticmethod
        def exposure_inventory(*, results_root):
            assert results_root == audit.RESULTS
            return set(), set(), [], []

    monkeypatch.setattr(
        audit,
        "snapshot_inputs",
        lambda: (
            {"runtime_dependency_manifest": b"x"},
            {"accepted_inventory": {"path": str(accepted_path), "sha256": "a" * 64}},
            {"accepted_inventory": accepted_identity},
        ),
    )
    monkeypatch.setattr(
        audit,
        "_validate_lineage",
        lambda *_a: (Auditor(), Validator(), object(), object(), {}, accepted),
    )
    monkeypatch.setattr(audit, "_configure_exposure_parser", lambda *_a: None)

    def replace_then_build(**_kwargs):
        target = producer if replaced == "self" else review
        replacement = tmp_path / ("replacement-" + replaced)
        raw = target.read_bytes()
        replacement.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        os.replace(replacement, target)
        return {"schema": "never-published", **audit.FLAGS}

    monkeypatch.setattr(audit, "build_payload", replace_then_build)
    with pytest.raises(audit.AuditError, match="changed before publication"):
        audit.run(output=output, failure=failure, claim=claim)
    assert not output.exists()
    assert failure.exists()
