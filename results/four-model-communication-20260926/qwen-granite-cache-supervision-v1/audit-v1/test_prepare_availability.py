from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "cache_supervision_availability", HERE / "prepare_availability.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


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
    auditor, _validator, _compatibility, rows, accepted = audit._validate_lineage(
        raws, bindings
    )
    assert auditor.freeze_dev_inventory
    assert sum(len(value) for value in rows.values()) == 3632
    assert accepted["dependency_equivalence"]["four_tokenizers"] == [
        "granite",
        "olmo2",
        "phi3",
        "qwen3",
    ]
    assert bindings["proposal"]["sha256"] == (
        "95ed51b56cd9c33267a1c9fbfefff1e268e9fe35cea6f48739d20192944e5093"
    )
    current = _validator.snapshot_runtime_dependencies(
        raws["runtime_dependency_manifest"]
    )
    assert current == accepted["runtime_dependency_closure"]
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
    review["approved"] = False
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
    auditor, _validator, _compatibility, _rows, accepted = audit._validate_lineage(
        raws, bindings
    )
    payload = audit.build_payload(
        bindings=bindings,
        accepted=accepted,
        auditor=auditor,
        grouped=grouped(),
        exposure=(set(), set(), [], []),
        runtime_dependency_closure=accepted["runtime_dependency_closure"],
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
    auditor, _validator, _compatibility, _rows, accepted = audit._validate_lineage(
        raws, bindings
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
            runtime_dependency_closure=accepted["runtime_dependency_closure"],
        )


def test_accepted_inventory_is_narrowly_audit_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raws, bindings, _identities = audit.snapshot_inputs()
    auditor, _validator, compatibility, _rows, _accepted = audit._validate_lineage(
        raws, bindings
    )
    audit._configure_exposure_parser(
        auditor,
        compatibility,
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
