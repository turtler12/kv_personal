from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "prepare_availability.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "direct_map_audit_contract_v2", DRIVER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_primary_capacity_audit_is_the_only_new_exemption() -> None:
    module = load_module()
    raw = module.H_AUDIT.read_bytes()
    fallback_calls: list[Path] = []

    def fallback(path, _raw):
        fallback_calls.append(path)
        return {"article"}, {"case"}, False

    assert module.parse_primary_capacity_audit(
        module.H_AUDIT, raw, fallback, expected_raw=raw
    ) == (set(), set(), True)
    other = module.H_AUDIT.with_name("other.json")
    assert module.parse_primary_capacity_audit(
        other, raw, fallback, expected_raw=raw
    ) == ({"article"}, {"case"}, False)
    assert fallback_calls == [other]


def test_exact_audit_path_rejects_changed_bytes() -> None:
    module = load_module()
    raw = module.H_AUDIT.read_bytes()
    with pytest.raises(module.AuditContractError, match="changed during exposure scan"):
        module.parse_primary_capacity_audit(
            module.H_AUDIT,
            raw + b" ",
            lambda *_: (set(), set(), False),
            expected_raw=raw,
        )


def test_actual_h_audit_and_acceptance_validate() -> None:
    module = load_module()
    raws, bindings, _ = module._snapshot_exact(module.H_LINEAGE)
    module._validate_h_lineage(raws, bindings)
    audit = json.loads(raws["primary_capacity_audit"])
    assert len(audit["inventory"]["eligible_candidates"]) == 3632
    assert audit["selection_performed"] is False
    assert audit["inventory_policy"]["candidates_are_not_exposures"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    (("schema", "wrong/v1"), ("selection_performed", True), ("data_selected", True)),
)
def test_h_audit_contract_hostiles(field: str, value: object) -> None:
    module = load_module()
    raws, bindings, _ = module._snapshot_exact(module.H_LINEAGE)
    audit = json.loads(raws["primary_capacity_audit"])
    audit[field] = value
    body = {key: item for key, item in audit.items() if key != "payload_sha256"}
    audit["payload_sha256"] = module.canonical(body)
    changed = dict(raws)
    changed["primary_capacity_audit"] = json.dumps(audit).encode()
    with pytest.raises(module.AuditContractError, match="audit-only contract changed"):
        module._validate_h_lineage(changed, bindings)


def test_h_audit_payload_digest_is_recomputed() -> None:
    module = load_module()
    raws, bindings, _ = module._snapshot_exact(module.H_LINEAGE)
    audit = json.loads(raws["primary_capacity_audit"])
    audit["payload_sha256"] = "0" * 64
    changed = dict(raws)
    changed["primary_capacity_audit"] = json.dumps(audit).encode()
    with pytest.raises(module.AuditContractError, match="audit-only contract changed"):
        module._validate_h_lineage(changed, bindings)


def test_acceptance_must_bind_exact_audit() -> None:
    module = load_module()
    raws, bindings, _ = module._snapshot_exact(module.H_LINEAGE)
    acceptance = json.loads(raws["primary_capacity_audit_acceptance"])
    acceptance["audit"]["sha256"] = "0" * 64
    changed = dict(raws)
    changed["primary_capacity_audit_acceptance"] = json.dumps(acceptance).encode()
    with pytest.raises(module.AuditContractError, match="acceptance changed"):
        module._validate_h_lineage(changed, bindings)


def test_all_four_layer_source_documents_retain_exact_identities() -> None:
    module = load_module()
    expected_cases = None
    expected_articles = None
    for name in module.LAYER_SOURCE_DOCUMENTS:
        for path in module._layer_source_paths(name):
            articles, cases, audit_only = module.parse_layer_source_document(
                path,
                path.read_bytes(),
                lambda *_: pytest.fail("exact layer source document fell through"),
            )
            assert audit_only is False
            assert len(cases) == len(articles) == 128
            if expected_cases is None:
                expected_cases, expected_articles = cases, articles
            else:
                assert cases == expected_cases
                assert articles == expected_articles


def test_layer_source_document_rejects_wrong_path_hash_and_count(
    tmp_path: Path,
) -> None:
    module = load_module()
    path = module.LAYER_ROOT / "source-availability-v1.json"
    raw = path.read_bytes()
    assert module.parse_layer_source_document(
        tmp_path / path.name, raw, lambda *_: ({"fallback"}, {"fallback"}, False)
    ) == ({"fallback"}, {"fallback"}, False)
    with pytest.raises(module.AuditContractError, match="document changed"):
        module.parse_layer_source_document(
            path, raw + b" ", lambda *_: pytest.fail("fell through")
        )
    value = json.loads(raw)
    value["counts"]["unique_case_ids"] = 127
    changed = (json.dumps(value, sort_keys=True) + "\n").encode()
    with pytest.raises(module.AuditContractError, match="document changed"):
        module.parse_layer_source_document(
            path, changed, lambda *_: pytest.fail("fell through")
        )


def test_layer_source_acceptance_binds_canonical_and_upload_copies() -> None:
    module = load_module()
    raws, bindings, _ = module._snapshot_exact(module.LAYER_LINEAGE)
    module._validate_layer_lineage(raws, bindings)
    acceptance = json.loads(raws["layer_source_acceptance"])
    acceptance["records"] = 127
    changed = dict(raws)
    changed["layer_source_acceptance"] = json.dumps(acceptance).encode()
    with pytest.raises(module.AuditContractError, match="acceptance changed"):
        module._validate_layer_lineage(changed, bindings)


def test_patch_binds_claim_payload_and_final_revalidation(tmp_path: Path) -> None:
    module = load_module()
    audit_raw = b'{"audit":true}\n'
    h_path = tmp_path / "h.json"
    h_path.write_bytes(audit_raw)
    self_path = tmp_path / "self.py"
    self_path.write_text("pass\n")
    original_path = tmp_path / "original.py"
    original_path.write_text("pass\n")
    h_binding = {
        "path": str(h_path),
        "bytes": len(audit_raw),
        "sha256": hashlib.sha256(audit_raw).hexdigest(),
    }
    original_binding = {
        "path": str(original_path),
        "bytes": original_path.stat().st_size,
        "sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
    }
    additive_binding = {
        "path": str(self_path),
        "bytes": self_path.stat().st_size,
        "sha256": hashlib.sha256(self_path.read_bytes()).hexdigest(),
    }
    claims = []

    def configure(auditor, *_args):
        auditor.identities_from_raw = lambda *_: ({"old"}, {"old"}, False)

    def build_payload(*_args, **_kwargs):
        return {"input_bindings": {}, "payload_sha256": "old"}

    fake = SimpleNamespace(
        _configure_exposure_parser=configure,
        acquire_claim=lambda path, lineage: claims.append((path, lineage)),
        build_payload=build_payload,
        _revalidate_identities=lambda *_: None,
        canonical=lambda value: hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )
    original_bindings = {
        "driver": original_binding,
        "failure": original_binding,
        "root_failure": original_binding,
    }
    original_identity = module._identity(original_path.lstat())
    original_identities = {
        "driver": original_identity,
        "failure": original_identity,
        "root_failure": original_identity,
    }
    h_bindings = {"primary_capacity_audit": h_binding}
    h_identities = {"primary_capacity_audit": module._identity(h_path.lstat())}
    additive_bindings = {"wrapper": additive_binding}
    additive_identities = {"wrapper": module._identity(self_path.lstat())}
    setattr(module, "H_AUDIT", h_path)
    module.patch_original(
        fake,
        original_bindings,
        original_identities,
        {"primary_capacity_audit": audit_raw},
        h_bindings,
        h_identities,
        {},
        {},
        additive_bindings,
        additive_identities,
    )
    auditor = SimpleNamespace()
    fake._configure_exposure_parser(auditor, None, None, None)
    assert auditor.identities_from_raw(h_path, audit_raw) == (set(), set(), True)
    fake.acquire_claim(tmp_path / "claim", {"audit_code": {"sha256": "x"}})
    lineage = claims[0][1]
    assert lineage["audit_contract_v2"] == additive_bindings
    assert lineage["frozen_original"] == original_bindings
    assert lineage["accepted_primary_capacity_audit"] == h_bindings
    payload = fake.build_payload()
    assert (
        payload["input_bindings"]["audit_contract_v2"][
            "all_other_metadata_uses_frozen_fallback"
        ]
        is True
    )
    replacement = tmp_path / "replacement.py"
    replacement.write_text("fail\n")
    os.replace(replacement, self_path)
    with pytest.raises(module.AuditContractError, match="changed before publication"):
        fake._revalidate_identities({}, {})


def test_original_failure_lineage_is_exact() -> None:
    module = load_module()
    raws, _, _ = module._snapshot_exact(module.ORIGINAL_LINEAGE)
    module._validate_original(raws)
    assert (
        json.loads(raws["failure"])["error_message"]
        == "unknown eligible-inventory schema"
    )


def test_current_layer_and_direct_map_metadata_parse_without_full_scan() -> None:
    module = load_module()
    original_raws, _, _ = module._snapshot_exact(module.ORIGINAL_LINEAGE)
    h_raws, _, _ = module._snapshot_exact(module.H_LINEAGE)
    frozen = module._load_original(original_raws["driver"])
    raws, bindings, _ = frozen.snapshot_inputs()
    auditor, _validator, compatibility, legacy_count, _grouped, _accepted = (
        frozen._validate_lineage(raws, bindings)
    )
    frozen._configure_exposure_parser(
        auditor,
        compatibility,
        legacy_count,
        Path(bindings["accepted_inventory"]["path"]),
        bindings["accepted_inventory"]["sha256"],
    )
    fallback = auditor.identities_from_raw

    def layer_fallback(path: Path, raw: bytes):
        return module.parse_layer_source_document(path, raw, fallback)

    def parse(path: Path, raw: bytes):
        return module.parse_primary_capacity_audit(
            path,
            raw,
            layer_fallback,
            expected_raw=h_raws["primary_capacity_audit"],
        )

    roots = (module.LAYER_ROOT, module.STUDY)
    parsed = 0
    for root in roots:
        for path in sorted(root.rglob("*.json")):
            parse(path, path.read_bytes())
            parsed += 1
    assert parsed > 150
