from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import operate_retry as subject


def test_retry_protocol_is_exact_one_field_diff_and_preserves_original_admission() -> None:
    closure = subject.local_closure()
    original = subject.read(subject.BASE / "protocol-gh200-v1.json")
    retry = subject.read(subject.HERE / "protocol-gh200-v1.json")
    assert {key for key in original if original[key] != retry[key]} == {"output"}
    assert closure["protocol_sha256"] == subject.sha(subject.HERE / "protocol-gh200-v1.json")
    assert retry["minimum_free_bytes"] == 50 * 1024**3
    assert retry["protected_pid"] == 25085
    assert retry["queue_timeout_seconds"] == 14400
    assert retry["runtime_timeout_seconds"] == 7200
    assert retry["quality_certified"] is False


def test_local_closure_rejects_science_or_threshold_change(
    tmp_path: Path, monkeypatch: Any
) -> None:
    retry = subject.read(subject.HERE / "protocol-gh200-v1.json")
    retry["minimum_free_bytes"] -= 1
    (tmp_path / "protocol-gh200-v1.json").write_text(json.dumps(retry))
    (tmp_path / "protocol-diff-v1.json").write_text(
        (subject.HERE / "protocol-diff-v1.json").read_text()
    )
    monkeypatch.setattr(subject, "HERE", tmp_path)
    with pytest.raises(ValueError, match="fields other than output"):
        subject.local_closure()


def _admission(**changes: Any) -> dict[str, Any]:
    value = {
        "admission_passed": True,
        "fresh_output": True,
        "free_bytes": 50 * 1024**3,
        "gpu_owners": [{"pid": 25085, "used_mib": 100}],
        "lock_device": 64769,
        "lock_inode": 19190451,
        "prior_processes": [],
    }
    value.update(changes)
    return value


def test_admission_requires_floor_protected_only_lock_and_no_prior_process() -> None:
    assert subject.validate_admission(_admission())["admission_passed"] is True
    hostile = (
        {"free_bytes": 50 * 1024**3 - 1},
        {"fresh_output": False},
        {"gpu_owners": [{"pid": 999, "used_mib": 1}]},
        {"gpu_owners": [
            {"pid": 25085, "used_mib": 100}, {"pid": 999, "used_mib": 1}
        ]},
        {"lock_inode": 1},
        {"prior_processes": ["427224 verify_remote_completion.py"]},
    )
    for mutation in hostile:
        with pytest.raises(ValueError, match="admission evidence"):
            subject.validate_admission(_admission(**mutation))


def test_operator_scope_has_no_busy_retry_or_threshold_reduction() -> None:
    source = Path(subject.__file__).read_text()
    assert "while True" not in source
    assert "time.sleep" not in source
    assert "minimum_free_bytes" in subject.ADMISSION
    assert "protected_pid" in subject.ADMISSION
    assert "LOCK_EX|fcntl.LOCK_NB" in subject.ADMISSION
    assert set(subject.main.__annotations__) == {"return"}
