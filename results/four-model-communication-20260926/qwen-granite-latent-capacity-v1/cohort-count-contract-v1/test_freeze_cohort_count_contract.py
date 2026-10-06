from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent


def load():
    name = "count_contract_under_test"
    spec = importlib.util.spec_from_file_location(
        name, HERE / "freeze_cohort_count_contract.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup():
    module = load()
    freezer = module.load_freezer()
    auditor = freezer._compile(
        module.snapshot(freezer.AUDITOR),
        freezer.AUDITOR,
        "count_contract_test_auditor",
        freezer.FIXED_SHA256["prepare_availability_identity_contract.py"],
    )
    return module, freezer, auditor


def test_actual_exact_receipt_only_changes_count_interpretation(setup):
    module, _, auditor = setup
    raw = module.RECEIPT.read_bytes()
    with pytest.raises(Exception, match="ambiguous case identity list"):
        auditor.identities_from_raw(module.RECEIPT, raw)
    assert module.parse_exact_count_receipt(
        module.RECEIPT, raw, auditor.identities_from_raw
    ) == (set(), set(), False)


def test_wrong_path_and_changed_sha_remain_fail_closed(setup):
    module, _, auditor = setup
    raw = module.RECEIPT.read_bytes()
    with pytest.raises(Exception, match="ambiguous case identity list"):
        module.parse_exact_count_receipt(
            Path("/private/tmp/different-receipt.json"),
            raw,
            auditor.identities_from_raw,
        )
    with pytest.raises(ValueError, match="receipt changed"):
        module.parse_exact_count_receipt(
            module.RECEIPT, raw + b" ", auditor.identities_from_raw
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "different"),
        ("verdict", "different"),
        ("approved", False),
        ("unique_underlying_case_ids", True),
        ("unique_underlying_case_ids", "2020"),
        ("unique_underlying_case_ids", 2021),
        ("unique_underlying_case_ids", [2020]),
        ("unique_articles", 2021),
        ("unique_articles", True),
    ],
)
def test_exact_semantic_count_contract_even_with_fixture_digest(
    setup, monkeypatch, field, value
):
    module, _, auditor = setup
    payload = json.loads(module.RECEIPT.read_bytes())
    payload[field] = value
    raw = json.dumps(payload).encode()
    monkeypatch.setattr(module, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="count contract changed"):
        module.parse_exact_count_receipt(
            module.RECEIPT, raw, auditor.identities_from_raw
        )


def test_missing_key_not_reinterpreted(setup, monkeypatch):
    module, _, auditor = setup
    payload = json.loads(module.RECEIPT.read_bytes())
    del payload["unique_underlying_case_ids"]
    raw = json.dumps(payload).encode()
    monkeypatch.setattr(module, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="count contract changed"):
        module.parse_exact_count_receipt(
            module.RECEIPT, raw, auditor.identities_from_raw
        )


@pytest.mark.parametrize(
    "addition",
    [
        {"nested": {"unique_underlying_case_ids": 2020}},
        {"other_case_ids": 2020},
        {"article_sha256": "malformed"},
    ],
)
def test_remaining_fields_are_strictly_parsed(setup, monkeypatch, addition):
    module, _, auditor = setup
    payload = json.loads(module.RECEIPT.read_bytes())
    payload.update(addition)
    raw = json.dumps(payload).encode()
    monkeypatch.setattr(module, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())
    with pytest.raises(Exception, match="ambiguous"):
        module.parse_exact_count_receipt(
            module.RECEIPT, raw, auditor.identities_from_raw
        )


def test_real_remaining_identities_are_preserved(setup, monkeypatch):
    module, _, auditor = setup
    payload = json.loads(module.RECEIPT.read_bytes())
    payload.update({"case_id": "fixture-case", "article_sha256": "a" * 64})
    raw = json.dumps(payload).encode()
    monkeypatch.setattr(module, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())
    assert module.parse_exact_count_receipt(
        module.RECEIPT, raw, auditor.identities_from_raw
    ) == ({"a" * 64}, {"fixture-case"}, False)


def test_every_other_document_is_delegated_unmodified(setup):
    module, _, auditor = setup
    raw = b'{"case_ids": ["fixture-case"], "article_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}'
    path = Path("/private/tmp/different.json")
    assert module.parse_exact_count_receipt(
        path, raw, auditor.identities_from_raw
    ) == auditor.identities_from_raw(path, raw)


def test_durable_claim_has_one_concurrent_owner(setup, tmp_path):
    module, freezer, _ = setup
    claim, output, failure = (
        tmp_path / name for name in ("once.claim", "output.json", "failure.json")
    )

    def acquire(_):
        try:
            module.acquire_claim(freezer, claim, output, failure)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert sum(executor.map(acquire, range(32))) == 1
    assert (
        json.loads(claim.read_text())["producer"]["sha256"]
        == module.snapshot(HERE / "freeze_cohort_count_contract.py")[1]["sha256"]
    )
    with pytest.raises(FileExistsError):
        module.run(output=output, failure=failure, claim=claim)


def test_failure_is_preserved_and_cannot_reenter(setup, tmp_path, monkeypatch):
    module, _, _ = setup
    calls = []

    def fail(_):
        calls.append(1)
        raise ValueError("fixture prerequisite failure")

    monkeypatch.setattr(module, "validate_repair", fail)
    claim, output, failure = (
        tmp_path / name for name in ("once.claim", "output.json", "failure.json")
    )
    with pytest.raises(ValueError, match="fixture prerequisite failure"):
        module.run(output=output, failure=failure, claim=claim)
    saved = failure.read_bytes()
    with pytest.raises(FileExistsError):
        module.run(output=output, failure=failure, claim=claim)
    assert calls == [1] and failure.read_bytes() == saved and not output.exists()


def test_snapshot_rejects_symlink(setup, tmp_path):
    module, _, _ = setup
    path = tmp_path / "link.json"
    path.symlink_to(module.RECEIPT)
    with pytest.raises(OSError):
        module.snapshot(path)
