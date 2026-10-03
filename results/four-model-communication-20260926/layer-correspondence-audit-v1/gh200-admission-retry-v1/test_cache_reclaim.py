from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from typing import Any

import pytest

import cache_reclaim as subject


def _inventory(tmp_path: Path, monkeypatch: Any) -> tuple[Path, list[Path]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    first, second = tmp_path / "coverage", tmp_path / "scale"
    first.mkdir()
    second.mkdir()
    paths = [first / "2.pt", first / "1.pt", second / "3.pt"]
    for index, path in enumerate(paths, 1):
        path.write_bytes((bytes([index]) * 8192))
    case_ids = [f"case-{index}" for index in range(3)]
    files = {
        case_id: {
            "path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for case_id, path in zip(case_ids, paths, strict=True)
    }
    inventory = tmp_path / "source-files-after.json"
    inventory.write_text(json.dumps({
        "case_ids": case_ids, "files": files, "source_files_unchanged": True,
    }))
    monkeypatch.setattr(subject, "INVENTORY_BYTES", inventory.stat().st_size)
    monkeypatch.setattr(subject, "INVENTORY_SHA256", subject.file_sha256(inventory))
    monkeypatch.setattr(subject, "ALLOWED_PARENTS", {first: 2, second: 1})
    return inventory, paths


def test_inventory_validates_all_paths_and_returns_bound_metadata(
    tmp_path: Path, monkeypatch: Any
) -> None:
    inventory, paths = _inventory(tmp_path, monkeypatch)
    records = subject.validate_inventory(inventory)
    assert [record.path for record in records] == paths
    assert all(record.size == 8192 for record in records)


def test_inventory_rejects_escape_symlink_size_and_inventory_hash(
    tmp_path: Path, monkeypatch: Any
) -> None:
    inventory, paths = _inventory(tmp_path, monkeypatch)
    value = json.loads(inventory.read_text())
    value["files"]["case-0"]["path"] = str(tmp_path / "foreign" / "1.pt")
    inventory.write_text(json.dumps(value))
    monkeypatch.setattr(subject, "INVENTORY_BYTES", inventory.stat().st_size)
    monkeypatch.setattr(subject, "INVENTORY_SHA256", subject.file_sha256(inventory))
    with pytest.raises(subject.CacheReclaimError, match="escaped"):
        subject.validate_inventory(inventory)

    inventory, paths = _inventory(tmp_path / "again", monkeypatch)
    target = paths[0]
    target.unlink()
    target.symlink_to(paths[1])
    with pytest.raises(subject.CacheReclaimError, match="type or size"):
        subject.validate_inventory(inventory)

    inventory, _ = _inventory(tmp_path / "third", monkeypatch)
    monkeypatch.setattr(subject, "INVENTORY_SHA256", "0" * 64)
    with pytest.raises(subject.CacheReclaimError, match="SHA-256"):
        subject.validate_inventory(inventory)


def test_advise_is_readonly_page_aligned_and_rechecks_identity(
    tmp_path: Path, monkeypatch: Any
) -> None:
    path = tmp_path / "7.pt"
    path.write_bytes(b"x" * 9000)
    observed = path.stat()
    record = subject.BoundFile("case", path, observed.st_size, "a" * 64,
                               observed.st_ino, observed.st_mtime_ns)
    calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(subject.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(
        subject.os, "posix_fadvise",
        lambda _fd, offset, length, advice: calls.append((offset, length, advice)),
        raising=False,
    )
    result = subject.advise(record, page_size=4096)
    assert calls == [(0, 8192, 4)]
    assert result["advised_bytes"] == 8192
    assert path.read_bytes() == b"x" * 9000
    assert stat.S_ISREG(path.stat().st_mode)


def test_actual_small_file_fadvise_when_supported(tmp_path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        pytest.skip("local platform lacks POSIX_FADV_DONTNEED")
    path = tmp_path / "8.pt"
    path.write_bytes(b"y" * 8192)
    observed = path.stat()
    result = subject.advise(
        subject.BoundFile("case", path, observed.st_size, "b" * 64,
                          observed.st_ino, observed.st_mtime_ns),
        page_size=4096,
    )
    assert result["advised_bytes"] == 8192
    assert path.read_bytes() == b"y" * 8192


def test_resource_admission_rejects_verifier_and_foreign_gpu(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(subject, "verifier_alive", lambda: False)
    subject.resource_admission({
        "compute_owners": [{"pid": subject.PROTECTED_PID, "used_bytes": 1}]
    })
    with pytest.raises(subject.CacheReclaimError, match="protected"):
        subject.resource_admission({"compute_owners": [
            {"pid": subject.PROTECTED_PID, "used_bytes": 1},
            {"pid": 9, "used_bytes": 1},
        ]})
    monkeypatch.setattr(subject, "verifier_alive", lambda: True)
    with pytest.raises(subject.CacheReclaimError, match="still alive"):
        subject.resource_admission({
            "compute_owners": [{"pid": subject.PROTECTED_PID, "used_bytes": 1}]
        })


def test_execute_uses_sorted_pilot_then_remainder_and_stops_at_floor(
    tmp_path: Path, monkeypatch: Any
) -> None:
    records = [
        subject.BoundFile(str(index), tmp_path / f"{index:04d}.pt", 4096, "a" * 64,
                          index + 1, index + 1)
        for index in reversed(range(600))
    ]
    free = iter([1, 1, subject.TARGET_FREE_BYTES, subject.TARGET_FREE_BYTES])
    monkeypatch.setattr(subject, "validate_inventory", lambda _path: records)
    monkeypatch.setattr(subject, "node_memory", lambda: {"Inactive(file)": 1})
    monkeypatch.setattr(subject, "nvidia_observation", lambda: {
        "uuid": subject.GPU_UUID, "free_bytes": next(free), "used_bytes": 1,
        "compute_owners": [{"pid": subject.PROTECTED_PID, "used_bytes": 1}],
    })
    monkeypatch.setattr(subject, "resource_admission", lambda _gpu: None)
    monkeypatch.setattr(subject, "acquire_lock", lambda: SimpleNamespace(
        fileno=lambda: 1, close=lambda: None
    ))
    monkeypatch.setattr(subject.fcntl, "flock", lambda *_args: None)
    seen: list[str] = []
    monkeypatch.setattr(subject, "advise", lambda row: seen.append(row.case_id) or {
        "case_id": row.case_id
    })
    result = subject.execute("all", None, 256, inventory=tmp_path / "unused")
    assert result["processed_records"] == 256
    assert result["target_free_floor_restored"] is True
    assert seen == [str(index) for index in range(256, 512)]
    assert len(result["batch_observations"]) == 1


def _records(tmp_path: Path, count: int = 256) -> list[subject.BoundFile]:
    return [
        subject.BoundFile(str(index), tmp_path / f"{index:04d}.pt", 4096, "a" * 64,
                          index + 1, index + 1)
        for index in range(count)
    ]


def _fake_lock(monkeypatch: Any) -> None:
    monkeypatch.setattr(subject, "acquire_lock", lambda: SimpleNamespace(
        fileno=lambda: 1, close=lambda: None
    ))
    monkeypatch.setattr(subject.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(subject, "node_memory", lambda: {"Inactive(file)": 1})


def test_owner_change_after_lock_causes_zero_advisory_effects(
    tmp_path: Path, monkeypatch: Any
) -> None:
    protected = {"free_bytes": 1, "compute_owners": [
        {"pid": subject.PROTECTED_PID, "used_bytes": 1}
    ]}
    foreign = {"free_bytes": 1, "compute_owners": [{"pid": 9, "used_bytes": 1}]}
    observations = iter([protected, foreign, protected])
    monkeypatch.setattr(subject, "validate_inventory", lambda _path: _records(tmp_path))
    monkeypatch.setattr(subject, "nvidia_observation", lambda: next(observations))
    monkeypatch.setattr(subject, "verifier_alive", lambda: False)
    _fake_lock(monkeypatch)
    effects: list[str] = []
    monkeypatch.setattr(subject, "advise", lambda row: effects.append(row.case_id))
    result = subject.execute("pilot", 256, None, inventory=tmp_path / "unused")
    assert effects == []
    assert result["advised_records"] == []
    assert result["errors"][0]["stage"] == "locked_pre_advice_admission"


def test_post_batch_owner_failure_preserves_all_completed_advice(
    tmp_path: Path, monkeypatch: Any
) -> None:
    protected = {"free_bytes": 1, "compute_owners": [
        {"pid": subject.PROTECTED_PID, "used_bytes": 1}
    ]}
    foreign = {"free_bytes": 1, "compute_owners": [{"pid": 9, "used_bytes": 1}]}
    observations = iter([protected, protected, foreign, protected])
    monkeypatch.setattr(subject, "validate_inventory", lambda _path: _records(tmp_path))
    monkeypatch.setattr(subject, "nvidia_observation", lambda: next(observations))
    monkeypatch.setattr(subject, "verifier_alive", lambda: False)
    _fake_lock(monkeypatch)
    monkeypatch.setattr(subject, "advise", lambda row: {"case_id": row.case_id})
    result = subject.execute("pilot", 256, None, inventory=tmp_path / "unused")
    assert len(result["advised_records"]) == 256
    assert result["processed_records"] == 256
    assert result["batch_observations"][0]["admission_passed"] is False
    assert any(row.get("stage") == "post_batch_admission" for row in result["errors"])


def test_interrupt_preserves_partial_history_and_unlocks(
    tmp_path: Path, monkeypatch: Any
) -> None:
    protected = {"free_bytes": 1, "compute_owners": [
        {"pid": subject.PROTECTED_PID, "used_bytes": 1}
    ]}
    monkeypatch.setattr(subject, "validate_inventory", lambda _path: _records(tmp_path))
    monkeypatch.setattr(subject, "nvidia_observation", lambda: protected)
    monkeypatch.setattr(subject, "verifier_alive", lambda: False)
    unlocked: list[int] = []
    lock = SimpleNamespace(fileno=lambda: 1, close=lambda: unlocked.append(1))
    monkeypatch.setattr(subject, "acquire_lock", lambda: lock)
    monkeypatch.setattr(subject.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(subject, "node_memory", lambda: {"Inactive(file)": 1})
    calls = 0

    def interrupt(row: subject.BoundFile) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("stop")
        return {"case_id": row.case_id}

    monkeypatch.setattr(subject, "advise", interrupt)
    with pytest.raises(subject.PartialReclaimError) as captured:
        subject.execute("pilot", 256, None, inventory=tmp_path / "unused")
    assert captured.value.result["advised_records"] == [{"case_id": "0"}]
    assert any(row.get("stage") == "interrupt" for row in captured.value.result["errors"])
    assert unlocked == [1]


def test_modes_are_explicit_and_fail_closed() -> None:
    with pytest.raises(SystemExit):
        subject.main([])
    with pytest.raises(SystemExit):
        subject.main(["--pilot", "--all", "--limit", "256"])


def test_cli_emits_partial_effects_instead_of_resetting_history(
    monkeypatch: Any, capsys: Any
) -> None:
    partial = {
        "schema": "layer-correspondence-audit-gh200-cache-reclaim/v1",
        "mode": "pilot", "inventory_sha256": subject.INVENTORY_SHA256,
        "advised_records": [{"case_id": "kept"}],
        "errors": [{"stage": "interrupt", "error": "stop"}],
        "advisory_only": True, "quality_claimed": False,
    }
    monkeypatch.setattr(
        subject, "execute",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(subject.PartialReclaimError(partial)),
    )
    assert subject.main(["--pilot", "--limit", "256"]) == 1
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["advised_records"] == [{"case_id": "kept"}]
