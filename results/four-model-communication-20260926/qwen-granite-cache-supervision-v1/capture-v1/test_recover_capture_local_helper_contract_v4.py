from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE  # type: ignore[attr-defined]
operate.REMOTE = Path(  # type: ignore[attr-defined]
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/capture-v1"
)
operate.transport = lambda: pytest.fail("local recovery must never call transport")  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate
SPEC = importlib.util.spec_from_file_location(
    "capture_local_helper_recovery",
    HERE / "recover_capture_local_helper_contract_v4.py",
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def test_derived_validator_has_exact_single_inventory_change() -> None:
    original = subject.inspect.getsource(subject.BASE.validate_staged_config)
    assert original.count('for group in ("helpers", "code"):') == 1
    assert subject.DERIVED_VALIDATOR_SOURCE == original.replace(
        'for group in ("helpers", "code"):', 'for group in ("code",):'
    )
    assert subject.__file__ is not None
    assert "_remote_python" not in Path(subject.__file__).read_text()


def test_actual_cached_response_replays_full_decoder_without_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_raw, _manifest_identity = subject.BASE.read_regular_with_identity(
        subject.BASE.ROOT / "upload-manifest-v1.json"
    )
    installed = subject.BASE.validate_upload_manifest(manifest_raw)
    _stage_identities, payloads = subject.BASE.snapshot_local_stage(installed)
    config_raw = subject.CONFIG.read_bytes()
    response_raw = subject.PRIOR_RAW.read_bytes()
    assert not subject.BASE.DESTINATION.exists()
    assert not subject.BASE.PHYSICAL.exists()

    with pytest.raises(ValueError, match="trusted staged inventory"):
        subject.BASE.decode_response(response_raw, installed, config_raw, payloads)

    monkeypatch.setattr(
        subject.BASE,
        "validate_staged_config",
        subject.DERIVED_VALIDATE_STAGED_CONFIG,
    )
    decoded, closure = subject.BASE.decode_response(
        response_raw, installed, config_raw, payloads
    )
    assert len(decoded) == 21
    assert (
        closure["verdict"] == "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
    )
    assert closure["new_tensor_files_rehashed"] == 64
    assert closure["new_tensor_bytes_rehashed"] == 7_590_430_336
    assert closure["historical_files_rehashed"] == 0
    assert not subject.BASE.DESTINATION.exists()
    assert not subject.BASE.PHYSICAL.exists()


def _synthetic_review(wrapper: Path) -> dict[str, Any]:
    paths = {
        "prior_wrapper": subject.PRIOR_WRAPPER,
        "prior_test": subject.PRIOR_TEST,
        "prior_review": subject.PRIOR_REVIEW,
        "prior_claim": subject.PRIOR_CLAIM,
        "prior_raw_response": subject.PRIOR_RAW,
        "prior_local_error": subject.PRIOR_LOCAL_ERROR,
        "config": subject.CONFIG,
        "diagnostic": subject.DIAGNOSTIC,
    }
    helpers = {
        name: subject.binding(path, path.read_bytes())
        for name, (path, _size, _digest) in subject.HELPERS.items()
    }
    return {
        "schema": "qwen-granite-cache-supervision-source-capture-local-helper-contract-v4-independent-review/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_LOCAL_HELPER_CONTRACT_V4_RECOVERY",
        "approved": True,
        "reviewed_by": "synthetic-independent-review",
        "wrapper": subject.binding(wrapper, wrapper.read_bytes()),
        **{
            key: subject.binding(path, path.read_bytes()) for key, path in paths.items()
        },
        "helpers": helpers,
        "derived_validator": {
            "bytes": len(subject.DERIVED_VALIDATOR_SOURCE.encode()),
            "sha256": hashlib.sha256(
                subject.DERIVED_VALIDATOR_SOURCE.encode()
            ).hexdigest(),
        },
        **subject.BASE.FLAGS,
    }


def test_review_binds_cached_response_failure_helpers_and_diagnostic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert subject.__file__ is not None
    wrapper = Path(subject.__file__).resolve()
    review = _synthetic_review(wrapper)
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    monkeypatch.setattr(subject, "REVIEW", review_path)
    identities, config_raw, response_raw, helpers, wrapper_sha, review_raw = (
        subject.reviewed_inputs()
    )
    assert wrapper_sha == review["wrapper"]["sha256"]
    assert hashlib.sha256(config_raw).hexdigest() == subject.CONFIG_SHA256
    assert hashlib.sha256(response_raw).hexdigest() == subject.PRIOR_RAW_SHA256
    assert helpers == {
        name: digest for name, (_path, _size, digest) in subject.HELPERS.items()
    }
    assert identities[review_path][2] == len(review_raw)

    hostile = dict(review)
    hostile["prior_raw_response"] = dict(review["prior_raw_response"], sha256="0" * 64)
    review_path.write_text(json.dumps(hostile, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError, match="independent local recovery review"):
        subject.reviewed_inputs()


def test_helper_same_size_replacement_is_detected_before_publication(
    tmp_path: Path,
) -> None:
    helper = tmp_path / "helper.py"
    helper.write_bytes(subject.HELPERS["mesh_rendering"][0].read_bytes())
    _raw, identity = subject.read_regular(helper)
    replacement = tmp_path / "replacement.py"
    replacement.write_bytes(helper.read_bytes())
    replacement.write_bytes(b"#" + replacement.read_bytes()[1:])
    replacement.replace(helper)
    with pytest.raises(RuntimeError, match="identity changed"):
        subject.revalidate(helper, identity)


def test_claim_is_local_only_and_binds_prior_raw() -> None:
    raw = subject.claim_bytes("a" * 64, b"review\n")
    value = json.loads(raw)
    assert value["raw_response_sha256"] == subject.PRIOR_RAW_SHA256
    assert value["remote_calls"] == 0
    assert value["new_tensor_hashes"] == 0


def _configure_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path]:
    assert subject.__file__ is not None
    wrapper = Path(subject.__file__).resolve()
    review = _synthetic_review(wrapper)
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    destination = tmp_path / "retrieved-capture-v1"
    physical = tmp_path / "capture-physical-closure-v1.json"
    monkeypatch.setattr(subject, "REVIEW", review_path)
    monkeypatch.setattr(subject, "CLAIM", tmp_path / "local-recovery.claim")
    monkeypatch.setattr(subject, "ERROR", tmp_path / "local-recovery-error.json")
    monkeypatch.setattr(subject.BASE, "DESTINATION", destination)
    monkeypatch.setattr(subject.BASE, "PHYSICAL", physical)
    return destination, physical


def test_actual_cached_recovery_publishes_exact_owned_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination, physical = _configure_recovery(monkeypatch, tmp_path)
    closure = subject.recover()
    assert subject.__file__ is not None
    assert (
        closure["collector_sha256"]
        == hashlib.sha256(Path(subject.__file__).read_bytes()).hexdigest()
    )
    assert len(closure["files"]) == 21
    assert destination.is_dir()
    assert physical.is_file()
    subject.verify_publication(closure)


def test_physical_swap_preserves_competitor_and_rolls_back_owned_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination, physical = _configure_recovery(monkeypatch, tmp_path)
    competitor = b'{"competitor":true}\n'

    def swap() -> None:
        replacement = tmp_path / "competitor.json"
        replacement.write_bytes(competitor)
        replacement.replace(physical)

    with pytest.raises(RuntimeError, match="physical closure changed"):
        subject.recover(after_physical_link=swap)
    assert physical.read_bytes() == competitor
    assert not destination.exists()


def test_tree_swap_preserves_competitor_and_removes_owned_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination, physical = _configure_recovery(monkeypatch, tmp_path)
    owned_away = tmp_path / "owned-away"

    def swap() -> None:
        destination.replace(owned_away)
        destination.mkdir()
        (destination / "competitor.txt").write_text("competitor\n")

    with pytest.raises(RuntimeError, match="inventory changed"):
        subject.recover(after_finish=swap)
    assert (destination / "competitor.txt").read_text() == "competitor\n"
    assert not physical.exists()


def test_extra_symlink_rejects_and_rolls_back_owned_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    destination, physical = _configure_recovery(monkeypatch, tmp_path)

    def add_symlink() -> None:
        (destination / "unexpected-link").symlink_to(destination / "run-v1")

    with pytest.raises(RuntimeError, match="contains symlink"):
        subject.recover(after_finish=add_symlink)
    assert not destination.exists()
    assert not physical.exists()
