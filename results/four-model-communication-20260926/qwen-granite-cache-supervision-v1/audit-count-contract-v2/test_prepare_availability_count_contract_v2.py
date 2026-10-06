from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
DRIVER = HERE / "prepare_availability_count_contract_v2.py"


def load_driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "count_contract_v2_under_test", DRIVER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def actual_receipts(module: Any) -> list[Path]:
    return [
        module.STUDY.parent / relative for relative in module.RECEIPT_RELATIVE_PATHS
    ]


def test_frozen_lineage_and_all_three_actual_receipts() -> None:
    module = load_driver()
    original, bindings, identities = module.load_original()
    assert original.SCHEMA == "qwen-granite-cache-supervision-availability-audit/v1"
    assert set(bindings) == set(module.ORIGINAL_LINEAGE)
    module._revalidate(bindings, identities)
    seen: list[dict[str, Any]] = []

    def fallback(_path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        value = json.loads(raw)
        seen.append(value)
        assert "unique_case_ids" not in value
        assert value["unique_articles"] == 64
        assert value["config_sha256"]
        return {"article"}, {"case"}, False

    for path in actual_receipts(module):
        assert module.parse_exact_count_receipt(
            path, path.read_bytes(), fallback, results_root=module.STUDY.parent
        ) == ({"article"}, {"case"}, False)
    assert len(seen) == 3
    assert seen[0] == seen[1] == seen[2]


def test_wrong_path_preserves_frozen_fallback() -> None:
    module = load_driver()
    raw = actual_receipts(module)[0].read_bytes()
    observed: dict[str, Any] = {}

    def fallback(_path: Path, candidate: bytes) -> tuple[set[str], set[str], bool]:
        observed.update(json.loads(candidate))
        return set(), set(), False

    unknown = module.STUDY.parent / "unknown/capture-independent-acceptance-v1.json"
    module.parse_exact_count_receipt(
        unknown, raw, fallback, results_root=module.STUDY.parent
    )
    assert observed["unique_case_ids"] == 64
    assert observed["unique_articles"] == 64


def test_exact_path_rejects_wrong_hash() -> None:
    module = load_driver()
    path = actual_receipts(module)[0]
    raw = bytearray(path.read_bytes())
    raw[-2] ^= 1
    with pytest.raises(module.CountContractError, match="receipt changed"):
        module.parse_exact_count_receipt(
            path,
            bytes(raw),
            lambda *_: (set(), set(), False),
            results_root=module.STUDY.parent,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "wrong/v1"),
        ("verdict", "WRONG"),
        ("approved", False),
        ("unique_case_ids", 63),
        ("unique_case_ids", True),
        ("unique_case_ids", "64"),
        ("unique_articles", 63),
        ("unique_articles", True),
        ("unique_articles", "64"),
    ],
)
def test_exact_receipt_semantic_hostiles(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    module = load_driver()
    path = actual_receipts(module)[0]
    payload = json.loads(path.read_bytes())
    payload[field] = value
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    monkeypatch.setattr(module, "RECEIPT_BYTES", len(raw))
    monkeypatch.setattr(module, "RECEIPT_SHA256", hashlib.sha256(raw).hexdigest())
    with pytest.raises(module.CountContractError, match="count contract changed"):
        module.parse_exact_count_receipt(
            path,
            raw,
            lambda *_: (set(), set(), False),
            results_root=module.STUDY.parent,
        )


def test_patch_layers_after_existing_compatibility() -> None:
    module = load_driver()
    receipt = actual_receipts(module)[0]
    observed: list[dict[str, Any]] = []

    def configure(auditor: Any, _compat: Any, _path: Path, _digest: str) -> None:
        def fallback(_candidate: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
            observed.append(json.loads(raw))
            return {"a"}, {"c"}, False

        auditor.identities_from_raw = fallback

    fake = SimpleNamespace(
        _configure_exposure_parser=configure,
        build_payload=lambda **_kwargs: {"input_bindings": {}, "payload_sha256": "old"},
        _revalidate_identities=lambda *_args: None,
        canonical=lambda value: hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        RESULTS=module.STUDY.parent,
    )
    module.patch_original(fake, {}, {}, {}, {})
    auditor = SimpleNamespace()
    fake._configure_exposure_parser(auditor, None, Path("unused"), "unused")
    assert auditor.identities_from_raw(receipt, receipt.read_bytes()) == (
        {"a"},
        {"c"},
        False,
    )
    assert "unique_case_ids" not in observed[0]


def test_payload_records_additive_lineage(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_driver()
    fake = SimpleNamespace(
        _configure_exposure_parser=lambda *_args: None,
        build_payload=lambda **_kwargs: {
            "input_bindings": {"existing": {"sha256": "x"}},
            "payload_sha256": "old",
        },
        _revalidate_identities=lambda *_args: None,
        canonical=lambda value: hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        RESULTS=module.STUDY.parent,
    )
    monkeypatch.setattr(module, "__file__", str(DRIVER))
    bindings = {"failure": {"sha256": "f"}, "failure_evidence": {"sha256": "e"}}
    additive = {
        "wrapper": {"sha256": "w"},
        "tests": {"sha256": "t"},
        "code_review": {"sha256": "r"},
    }
    module.patch_original(fake, bindings, {}, additive, {})
    payload = fake.build_payload()
    contract = payload["input_bindings"]["count_contract_v2"]
    assert contract["original_failure"] == {"sha256": "f"}
    assert contract["original_failure_evidence"] == {"sha256": "e"}
    assert contract["additive_lineage"] == additive
    assert contract["exact_receipt_paths"] == list(module.RECEIPT_RELATIVE_PATHS)
    assert contract["future_count_field_name"] == "unique_case_ids_count"
    digest = payload.pop("payload_sha256")
    assert digest == fake.canonical(payload)


def test_no_audit_was_run_and_original_failure_is_immutable() -> None:
    module = load_driver()
    actual = hashlib.sha256(module.ORIGINAL_FAILURE.read_bytes()).hexdigest()
    assert actual == module.ORIGINAL_LINEAGE["failure"][2]
    assert not module.OUTPUT.exists()
    assert not module.FAILURE.exists()
    assert not module.CLAIM.exists()


def test_additive_review_binds_exact_wrapper_and_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load_driver()
    wrapper = tmp_path / "prepare_availability_count_contract_v2.py"
    tests = tmp_path / "test_prepare_availability_count_contract_v2.py"
    review_path = tmp_path / "code-review-v1.json"
    wrapper.write_bytes(b"wrapper bytes\n")
    tests.write_bytes(b"test bytes\n")

    def binding(path: Path) -> dict[str, object]:
        raw = path.read_bytes()
        return {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    review = {
        "schema": module.REVIEW_SCHEMA,
        "verdict": module.REVIEW_VERDICT,
        "approved": True,
        "files": {
            wrapper.name: binding(wrapper),
            tests.name: binding(tests),
        },
        "original_failure": {
            "path": str(module.ORIGINAL_FAILURE.resolve()),
            "bytes": module.ORIGINAL_LINEAGE["failure"][1],
            "sha256": module.ORIGINAL_LINEAGE["failure"][2],
        },
        "scope": "Exact count-only compatibility repair; no selection or quality claim.",
        **module.FLAGS,
    }
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    monkeypatch.setattr(module, "__file__", str(wrapper))
    monkeypatch.setattr(module, "TESTS", tests)
    monkeypatch.setattr(module, "CODE_REVIEW", review_path)
    bindings, identities = module.snapshot_additive_lineage()
    assert set(bindings) == {"wrapper", "tests", "code_review"}
    module._revalidate(bindings, identities)


def test_same_size_additive_replacement_stops_before_publication(
    tmp_path: Path,
) -> None:
    module = load_driver()
    tracked = tmp_path / "test.py"
    tracked.write_bytes(b"reviewed-a\n")
    _raw, binding, identity = module.read_regular(tracked)
    original_checked = False
    published = False

    def original_revalidate(*_args: object) -> None:
        nonlocal original_checked
        original_checked = True

    fake = SimpleNamespace(
        _configure_exposure_parser=lambda *_args: None,
        build_payload=lambda **_kwargs: {"input_bindings": {}},
        _revalidate_identities=original_revalidate,
        canonical=lambda _value: "digest",
        RESULTS=module.STUDY.parent,
    )
    module.patch_original(
        fake,
        {},
        {},
        {"tests": binding},
        {"tests": identity},
    )
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"changed--b\n")
    assert replacement.stat().st_size == tracked.stat().st_size
    replacement.replace(tracked)
    with pytest.raises(module.CountContractError, match="changed before dispatch"):
        fake._revalidate_identities({}, {})
        published = True
    assert original_checked is True
    assert published is False
