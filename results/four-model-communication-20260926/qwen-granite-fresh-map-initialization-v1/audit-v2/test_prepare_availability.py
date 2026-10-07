from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "prepare_availability.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location("fresh_map_audit_v2_test", DRIVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def document(
    schema: str, *, acceptance: bool = False, extra: dict[str, Any] | None = None
) -> bytes:
    value = {
        "schema": schema,
        "selection_performed": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
        **(extra or {}),
    }
    if acceptance:
        value["approved"] = True
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def test_exact_failed_v1_and_accepted_p_lineage_are_pinned() -> None:
    subject = load()
    raws, bindings, _ = subject.snapshot_pins()
    subject._validate_v1_failure(raws["v1_failure"])
    assert bindings["accepted_p_audit"]["sha256"] == (
        "4cf78975e49ce80c9547a9682f00b979d8e37eff27bb9d7c79bb17310144a582"
    )
    assert bindings["accepted_p_acceptance"]["sha256"] == (
        "6c1953db489acde58bea9205c25fc12c74e7900daa1f4d8b21bdb4211f8d7e56"
    )


def test_exact_p_audit_and_acceptance_are_audit_only(tmp_path: Path) -> None:
    subject = load()
    raws, bindings, _ = subject.snapshot_pins()

    def reject_unknown(_path: Path, _raw: bytes) -> tuple[set[str], set[str], bool]:
        raise RuntimeError("unknown eligible-inventory schema")

    auditor = SimpleNamespace(identities_from_raw=reject_unknown)
    subject.install_audit_only_parser(
        auditor,
        {
            "accepted_p_audit": (
                bindings["accepted_p_audit"],
                raws["accepted_p_audit"],
            ),
            "accepted_p_acceptance": (
                bindings["accepted_p_acceptance"],
                raws["accepted_p_acceptance"],
            ),
        },
    )
    assert auditor.identities_from_raw(subject.P_AUDIT, raws["accepted_p_audit"]) == (
        set(),
        set(),
        True,
    )
    assert auditor.identities_from_raw(
        subject.P_ACCEPTANCE, raws["accepted_p_acceptance"]
    ) == (set(), set(), True)
    with pytest.raises(RuntimeError, match="unknown eligible-inventory"):
        auditor.identities_from_raw(tmp_path / "other.json", b"{}")


def test_forthcoming_fresh_audit_pair_can_be_bound_exactly(tmp_path: Path) -> None:
    subject = load()
    audit_path = tmp_path / "availability-audit-v2.json"
    acceptance_path = tmp_path / "availability-independent-acceptance-v1.json"
    audit_raw = document("qwen-granite-fresh-map-initialization-availability-audit/v1")
    acceptance_raw = document(
        "qwen-granite-fresh-map-initialization-availability-independent-acceptance/v1",
        acceptance=True,
        extra={"audit": binding(audit_path, audit_raw)},
    )
    audit_path.write_bytes(audit_raw)
    acceptance_path.write_bytes(acceptance_raw)
    subject.OUTPUT = audit_path
    subject.ACCEPTANCE = acceptance_path
    documents = {
        "fresh_audit": (binding(audit_path, audit_raw), audit_raw),
        "fresh_acceptance": (binding(acceptance_path, acceptance_raw), acceptance_raw),
    }
    auditor = SimpleNamespace(
        identities_from_raw=lambda _path, _raw: ({"fallback"}, {"fallback"}, False)
    )
    subject.install_audit_only_parser(auditor, documents)
    assert auditor.identities_from_raw(audit_path, audit_raw) == (set(), set(), True)
    assert auditor.identities_from_raw(acceptance_path, acceptance_raw) == (
        set(),
        set(),
        True,
    )


@pytest.mark.parametrize("mutation", ["path", "bytes", "schema", "selection"])
def test_audit_only_binding_or_semantic_mutation_is_rejected(
    tmp_path: Path, mutation: str
) -> None:
    subject = load()
    path = tmp_path / "fresh-audit.json"
    raw = document("qwen-granite-fresh-map-initialization-availability-audit/v1")
    path.write_bytes(raw)
    record = binding(path, raw)
    changed = raw
    if mutation == "path":
        record["path"] = str((tmp_path / "rebound.json").resolve())
    elif mutation == "bytes":
        record["sha256"] = "0" * 64
    elif mutation == "schema":
        changed = document("unrelated/v1")
        record = binding(path, changed)
    else:
        changed = document(
            "qwen-granite-fresh-map-initialization-availability-audit/v1",
            extra={"selection_performed": True},
        )
        record = binding(path, changed)
    documents = {"fresh_audit": (record, changed)}
    subject.OUTPUT = path
    with pytest.raises(subject.AuditV2Error, match="audit-only"):
        subject.validate_audit_only_documents(documents)


def test_contract_patch_preserves_fallback_and_adds_exact_audit_only_scope() -> None:
    subject = load()
    path = Path("/accepted-p-audit.json")
    raw = document("qwen-granite-direct-map-quality-availability-audit/v1")
    bound = binding(path, raw)
    subject.P_AUDIT = path
    events: list[str] = []

    def old_patch(original: Any, *_args: Any, **_kwargs: Any) -> None:
        def configure(auditor: Any, *_a: Any, **_k: Any) -> None:
            events.append("frozen-configure")
            auditor.identities_from_raw = lambda _p, _r: ({"fallback"}, set(), False)

        original._configure_exposure_parser = configure
        original.build_payload = lambda *_a, **_k: {
            "input_bindings": {"fresh_map_initialization_study": {}},
            "payload_sha256": "old",
        }
        original.acquire_claim = lambda *_a, **_k: None
        original._revalidate_identities = lambda *_a, **_k: None
        original.canonical = lambda value: "new-canonical"

    contract = SimpleNamespace(patch_original=old_patch)
    subject.patch_contract(
        contract,
        documents={"accepted_p_audit": (bound, raw)},
        lineage_bindings={},
        lineage_identities={},
    )
    original = SimpleNamespace()
    contract.patch_original(original)
    auditor = SimpleNamespace()
    original._configure_exposure_parser(auditor)
    assert events == ["frozen-configure"]
    assert auditor.identities_from_raw(path, raw) == (set(), set(), True)
    payload = original.build_payload()
    compatibility = payload["input_bindings"]["fresh_map_initialization_study"][
        "audit_v2_compatibility"
    ]
    assert compatibility["cohort_exclusions_added"] is False
    assert compatibility["selection_decisions_changed"] is False
    assert payload["payload_sha256"] == "new-canonical"
