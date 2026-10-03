from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("preserve_compress", HERE / "preserve_compress.py")
assert SPEC and SPEC.loader
pc = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pc
SPEC.loader.exec_module(pc)


class MemoryJournal:
    def __init__(self, fail_event: str | None = None) -> None:
        self.rows: list[dict] = []
        self.fail_event = fail_event

    def write(self, value: dict) -> None:
        if value["event"] == self.fail_event:
            raise OSError("injected journal failure")
        self.rows.append(value)


def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "root"
    source = root / "allowed" / "artifact.json"
    source.parent.mkdir(parents=True)
    source.write_text("compressible fixture\n" * 200)
    plan_path = tmp_path / "plan.json"
    plan = {"schema": "lossless-task-log-storage-plan/v1", "allowed_roots": ["allowed"]}
    plan_path.write_text(json.dumps(plan))
    _, binding = pc.load_plan(plan_path)
    monkeypatch.setattr(pc, "ROOT", root)
    monkeypatch.setattr(pc, "HERE", root / "storage-preservation-v1")
    monkeypatch.setattr(pc, "closed", lambda _path: None)
    monkeypatch.setattr(pc, "fsync_file", lambda _path: None)
    monkeypatch.setattr(pc, "fsync_dir", lambda _path: None)
    monkeypatch.setattr(pc, "_validate_metadata", lambda *_args, **_kwargs: None)

    def run(command, **_kwargs):
        shutil.copy2(Path(command[-2]), Path(command[-1]))
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(pc.subprocess, "run", run)

    def verify(path: Path, before: dict, _item: dict) -> dict:
        state = pc.describe(path)
        assert pc.matches(before, state)
        state["allocated_bytes"] = max(0, before["allocated_bytes"] - 512)
        state["flags"] = 32
        return state

    monkeypatch.setattr(pc, "_verify_copy", verify)
    before = pc.describe(source)
    item = {**before, "path": str(source.relative_to(root)),
            "original_xattrs_sha256": {}, "acl_entries": []}
    return source, item, plan, binding


def test_precommit_failure_removes_only_owned_temporary(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    original = source.read_bytes()
    monkeypatch.setattr(pc, "_verify_copy", lambda *_args: (_ for _ in ()).throw(ValueError("bad")))
    journal = MemoryJournal()
    with pytest.raises(ValueError, match="bad"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=journal)
    assert source.read_bytes() == original
    assert not source.with_name(source.name + ".storage-copy-0").exists()
    assert not source.with_name(source.name + ".storage-original-0").exists()
    assert journal.rows[-1]["event"] == "precommit_failure"


def test_precommit_inode_guard_preserves_replacement(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    temporary = source.with_name(source.name + ".storage-copy-0")

    def replace_then_fail(path, *_args):
        path.unlink()
        path.write_text("unrelated replacement")
        raise ValueError("bad copy")

    monkeypatch.setattr(pc, "_verify_copy", replace_then_fail)
    with pytest.raises(RuntimeError, match="refusing to unlink"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    assert temporary.read_text() == "unrelated replacement"
    assert source.exists()


def test_precommit_cleanup_attempts_backup_after_temp_cleanup_failure(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    original_unlink_owned = pc._unlink_owned
    attempts: list[str] = []

    def fail_temp(path, expected):
        attempts.append(path.name)
        if ".storage-copy-" in path.name:
            raise OSError("temp cleanup failed")
        return original_unlink_owned(path, expected)

    monkeypatch.setattr(pc, "_unlink_owned", fail_temp)
    monkeypatch.setattr(pc, "_verify_copy", lambda *_args: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(RuntimeError, match="cleanup incomplete"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    assert any("storage-copy" in name for name in attempts)
    assert not source.with_name(source.name + ".storage-original-0").exists()
    assert source.stat().st_nlink == 1


def test_replace_failure_restores_single_link_original(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    original_replace = os.replace

    def fail_replace(src, dst):
        if Path(dst) == source:
            raise OSError("replace failed")
        return original_replace(src, dst)

    monkeypatch.setattr(pc.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    assert source.stat().st_nlink == 1
    assert not source.with_name(source.name + ".storage-copy-0").exists()
    assert not source.with_name(source.name + ".storage-original-0").exists()


def test_replace_exception_after_commit_is_not_rolled_back(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    old_inode = source.stat().st_ino
    original_replace = os.replace

    def replace_then_raise(src, dst):
        original_replace(src, dst)
        if Path(dst) == source:
            raise OSError("late replace error")

    monkeypatch.setattr(pc.os, "replace", replace_then_raise)
    with pytest.raises(pc.CommittedCleanupError) as caught:
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    backup = source.with_name(source.name + ".storage-original-0")
    assert caught.value.evidence["committed"] is True
    assert caught.value.evidence["retry"] is False
    assert source.stat().st_ino != old_inode
    assert backup.stat().st_ino == old_inode


def test_replace_failure_with_external_source_retains_old_backup(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    original_bytes = source.read_bytes()
    original_replace = os.replace

    def drift_then_fail(src, dst):
        if Path(dst) == source:
            external = source.with_name("external")
            external.write_text("external source")
            original_replace(external, source)
            raise OSError("replace failed after external drift")
        return original_replace(src, dst)

    monkeypatch.setattr(pc.os, "replace", drift_then_fail)
    journal = MemoryJournal()
    with pytest.raises(pc.IdentityConflictError, match="identity_conflict"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=journal)
    backup = source.with_name(source.name + ".storage-original-0")
    assert source.read_text() == "external source"
    assert backup.read_bytes() == original_bytes
    assert any(row["event"] == "identity_conflict" and row["retry"] is False
               for row in journal.rows)
    assert not source.with_name(source.name + ".storage-copy-0").exists()


def test_postreplace_integrity_failure_rolls_back(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    old_inode = source.stat().st_ino
    calls = 0
    normal = pc._verify_copy

    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("postreplace mismatch")
        return normal(*args)

    monkeypatch.setattr(pc, "_verify_copy", fail_second)
    with pytest.raises(RuntimeError, match="postreplace mismatch"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    assert source.stat().st_ino == old_inode
    assert source.stat().st_nlink == 1
    assert not source.with_name(source.name + ".storage-original-0").exists()


def test_postreplace_fsync_error_with_bad_new_source_rolls_back(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    old_inode = source.stat().st_ino
    calls = 0

    def fsync_after_replace(_path):
        nonlocal calls
        calls += 1
        if calls == 3:  # after temp creation, hardlink, then replacement
            raise OSError("directory fsync failed")

    normal = pc._verify_copy

    def fail_new(path, *args):
        if path == source and path.stat().st_ino != old_inode:
            raise RuntimeError("bad committed copy")
        return normal(path, *args)

    monkeypatch.setattr(pc, "fsync_dir", fsync_after_replace)
    monkeypatch.setattr(pc, "_verify_copy", fail_new)
    with pytest.raises(RuntimeError, match="exact original restored"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    assert source.stat().st_ino == old_inode
    assert source.stat().st_nlink == 1


def test_verified_commit_journal_failure_retains_source_and_backup(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    old_inode = source.stat().st_ino
    with pytest.raises(pc.CommittedCleanupError):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding,
                        journal=MemoryJournal("COMMITTED"))
    backup = source.with_name(source.name + ".storage-original-0")
    assert source.stat().st_ino != old_inode
    assert backup.stat().st_ino == old_inode


def test_verified_commit_unlink_failure_retains_source_and_backup(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    old_inode = source.stat().st_ino
    original_unlink = Path.unlink

    def fail_backup(path: Path, *args, **kwargs):
        if ".storage-original-" in path.name:
            raise OSError("unlink failed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_backup)
    with pytest.raises(pc.CommittedCleanupError):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=MemoryJournal())
    backup = source.with_name(source.name + ".storage-original-0")
    assert source.stat().st_ino != old_inode
    assert backup.stat().st_ino == old_inode


@pytest.mark.parametrize(
    ("attrs", "acl"),
    [({"com.apple.provenance": "wrong"}, []), ({}, ["0: group:everyone deny delete"])],
)
def test_metadata_mismatch_rejected(monkeypatch, tmp_path, attrs, acl):
    path = tmp_path / "file.json"
    path.write_text("x")
    monkeypatch.setattr(pc, "xattr_hashes", lambda _path: attrs)
    monkeypatch.setattr(pc, "acl_entries", lambda _path: acl)
    item = {"original_xattrs_sha256": {}, "acl_entries": []}
    with pytest.raises(RuntimeError):
        pc._validate_metadata(path, item, compressed=False)


def test_resource_fork_allowed_only_for_compressed_copy(monkeypatch, tmp_path):
    path = tmp_path / "file.json"
    path.write_text("x")
    attrs = {"com.apple.provenance": "kept", "com.apple.ResourceFork": "compression"}
    monkeypatch.setattr(pc, "xattr_hashes", lambda _path: attrs)
    monkeypatch.setattr(pc, "acl_entries", lambda _path: [])
    item = {"original_xattrs_sha256": {"com.apple.provenance": "kept"},
            "acl_entries": []}
    pc._validate_metadata(path, item, compressed=True)
    with pytest.raises(RuntimeError, match="already compressed"):
        pc._validate_metadata(path, item, compressed=False)


def test_hardlink_source_drift_is_rejected_before_prepared(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    original_link = os.link

    def link_then_drift(src, dst):
        original_link(src, dst)
        replacement = source.with_name("replacement")
        replacement.write_bytes(source.read_bytes())
        os.replace(replacement, source)

    monkeypatch.setattr(pc.os, "link", link_then_drift)
    journal = MemoryJournal()
    with pytest.raises(RuntimeError, match="drifted"):
        pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=journal)
    assert not any(row["event"] == "PREPARED" for row in journal.rows)


def test_prepared_record_contains_all_identities(tmp_path, monkeypatch):
    source, item, plan, binding = harness(tmp_path, monkeypatch)
    journal = MemoryJournal()
    pc.compress_one(item, 0, plan=plan, plan_binding=binding, journal=journal)
    prepared = next(row for row in journal.rows if row["event"] == "PREPARED")
    assert {"old", "new", "backup", "plan"} <= prepared.keys()
    assert prepared["old"]["inode"] == prepared["backup"]["inode"]
    assert prepared["new"]["inode"] != prepared["old"]["inode"]


def test_plan_binding_detects_mutation(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text('{"schema":"lossless-task-log-storage-plan/v1"}')
    _, binding = pc.load_plan(path)
    path.write_text(path.read_text() + " ")
    with pytest.raises(RuntimeError, match="changed"):
        pc.verify_plan(binding)


def test_storage_directory_is_explicitly_excluded(tmp_path, monkeypatch):
    root = tmp_path / "root"
    storage = root / "results" / "storage-preservation-v1"
    storage.mkdir(parents=True)
    source = storage / "journal.jsonl"
    source.write_text("x")
    monkeypatch.setattr(pc, "HERE", storage)
    with pytest.raises(ValueError, match="excluded"):
        pc._validate_source_path(source, (root.resolve(),))


def test_hard_guard_not_preferred_cushion_controls_success():
    assert not pc.meets_hard_guard(pc.HARD_MIN_FREE - 1)
    assert pc.meets_hard_guard(pc.HARD_MIN_FREE)
    assert pc.meets_hard_guard(pc.PREFERRED_FREE - 1)
