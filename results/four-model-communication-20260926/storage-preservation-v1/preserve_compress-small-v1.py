#!/usr/bin/env python3
"""Losslessly replace selected, quiescent text artifacts with APFS-compressed copies."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PLAN = HERE / "candidate-plan-small-v1.json"
LOCK = ROOT / "results/cache-alignment-optimization-20260928/.mps-benchmark.lock"
JOURNAL = HERE / "compression-journal-small-v1.jsonl"
HARD_MIN_FREE = 36_401_033_216
PREFERRED_FREE = HARD_MIN_FREE + 32 * 1024**2
LOCK_IDENTITY = (16_777_232, 175_999_365)
META = ("bytes", "mode", "uid", "gid", "mtime_ns", "sha256")
COMPRESSION_XATTRS = {"com.apple.decmpfs", "com.apple.ResourceFork"}


@dataclass(frozen=True)
class PlanBinding:
    path: str
    bytes: int
    sha256: str


class CommittedCleanupError(RuntimeError):
    """A valid replacement is committed, but durable cleanup did not finish."""

    def __init__(self, reason: str, *, source: Path, backup: Path,
                 source_state: dict[str, Any], backup_state: dict[str, Any] | None) -> None:
        super().__init__(reason)
        self.evidence = {
            "committed": True, "retry": False, "reason": reason,
            "source": str(source), "backup": str(backup),
            "source_state": source_state, "backup_state": backup_state,
        }


class IdentityConflictError(RuntimeError):
    """Another inode appeared at the source path; retain the exact old backup."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path: Path) -> dict[str, Any]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {path}")
    return {
        "bytes": info.st_size, "allocated_bytes": info.st_blocks * 512,
        "mode": info.st_mode, "uid": info.st_uid, "gid": info.st_gid,
        "mtime_ns": info.st_mtime_ns, "sha256": _sha256(path),
        "inode": info.st_ino, "device": info.st_dev,
        "flags": getattr(info, "st_flags", 0), "nlink": info.st_nlink,
    }


def identity(state: dict[str, Any]) -> tuple[int, int]:
    return int(state["device"]), int(state["inode"])


def same_identity(path: Path, expected: tuple[int, int]) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (info.st_dev, info.st_ino) == expected


def matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left[key] == right[key] for key in META)


def fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Journal:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, value: dict[str, Any]) -> None:
        existed = self.path.exists()
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"unix": time.time(), **value}, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if not existed:
            fsync_dir(self.path.parent)


def closed(path: Path) -> None:
    result = subprocess.run(["/usr/sbin/lsof", "-n", "-P", "--", str(path)],
                            capture_output=True, text=True, check=False)
    if result.returncode != 1 or result.stdout.strip() or result.stderr.strip():
        raise RuntimeError(f"cannot prove file is closed: {path}")


def xattr_hashes(path: Path) -> dict[str, str]:
    keys = subprocess.run(["/usr/bin/xattr", str(path)], check=True,
                          capture_output=True, text=True).stdout.splitlines()
    result: dict[str, str] = {}
    for key in keys:
        raw = subprocess.run(["/usr/bin/xattr", "-p", "-x", key, str(path)], check=True,
                             capture_output=True, text=True).stdout
        result[key] = hashlib.sha256(bytes.fromhex("".join(raw.split()))).hexdigest()
    return result


def noncompression_xattrs(path: Path) -> dict[str, str]:
    return {key: value for key, value in xattr_hashes(path).items()
            if key not in COMPRESSION_XATTRS}


def acl_entries(path: Path) -> list[str]:
    output = subprocess.run(["/bin/ls", "-lde", str(path)], check=True,
                            capture_output=True, text=True).stdout.splitlines()
    return [line.strip() for line in output[1:] if line.strip()]


def load_plan(path: Path = PLAN) -> tuple[dict[str, Any], PlanBinding]:
    raw = path.read_bytes()
    binding = PlanBinding(str(path), len(raw), hashlib.sha256(raw).hexdigest())
    plan = json.loads(raw)
    if plan.get("schema") != "lossless-task-log-storage-plan/v1":
        raise ValueError("unexpected storage plan schema")
    return plan, binding


def verify_plan(binding: PlanBinding) -> None:
    raw = Path(binding.path).read_bytes()
    if len(raw) != binding.bytes or hashlib.sha256(raw).hexdigest() != binding.sha256:
        raise RuntimeError("storage plan changed during execution")


def _planned_state(item: dict[str, Any]) -> dict[str, Any]:
    keys = (*META, "allocated_bytes", "inode", "device", "flags", "nlink")
    return {key: item[key] for key in keys}


def _validate_source_path(source: Path, allowed_roots: tuple[Path, ...]) -> None:
    resolved = source.resolve()
    storage = HERE.resolve()
    if resolved == storage or storage in resolved.parents:
        raise ValueError("storage preservation directory is excluded")
    if source.is_symlink() or not any(resolved != root and root in resolved.parents
                                      for root in allowed_roots):
        raise ValueError("source is outside allowed task roots")
    if source.suffix not in {".json", ".jsonl", ".log", ".txt", ".csv"}:
        raise ValueError("binary source rejected")
    if any(part.startswith(".") or "capture" in part.lower()
           or "long-context-diversity" in part.lower()
           for part in source.relative_to(ROOT).parts):
        raise ValueError("excluded source rejected")


def _validate_metadata(path: Path, item: dict[str, Any], *, compressed: bool) -> None:
    all_attrs = xattr_hashes(path)
    actual = {key: value for key, value in all_attrs.items() if key not in COMPRESSION_XATTRS}
    if actual != item["original_xattrs_sha256"]:
        raise RuntimeError("extended attributes do not exactly match the plan")
    if acl_entries(path) != item["acl_entries"]:
        raise RuntimeError("ACL entries do not exactly match the plan")
    if not compressed and any(key in all_attrs for key in COMPRESSION_XATTRS):
        raise RuntimeError("source was already compressed")


def _verify_copy(path: Path, before: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    copy = describe(path)
    if (not matches(before, copy) or copy["nlink"] != 1 or copy["flags"] != 32
            or copy["allocated_bytes"] >= before["allocated_bytes"]):
        raise RuntimeError("compressed copy content or storage verification failed")
    _validate_metadata(path, item, compressed=True)
    return copy


def _unlink_owned(path: Path, expected: tuple[int, int]) -> None:
    if not path.exists():
        return
    if not same_identity(path, expected):
        raise RuntimeError(f"refusing to unlink replaced staging path: {path}")
    path.unlink()
    fsync_dir(path.parent)


def _cleanup_precommit(temporary: Path, temp_id: tuple[int, int] | None,
                       backup: Path, old_id: tuple[int, int]) -> None:
    failures: list[str] = []
    if temp_id is not None:
        try:
            _unlink_owned(temporary, temp_id)
        except BaseException as error:
            failures.append(f"temporary: {error!r}")
    if backup.exists():
        try:
            _unlink_owned(backup, old_id)
        except BaseException as error:
            failures.append(f"backup: {error!r}")
    if failures:
        raise RuntimeError("precommit cleanup incomplete: " + "; ".join(failures))


def _rollback(source: Path, backup: Path, old: dict[str, Any], item: dict[str, Any],
              new_id: tuple[int, int], old_id: tuple[int, int], journal: Journal) -> None:
    if not same_identity(source, new_id) or not same_identity(backup, old_id):
        raise RuntimeError("cannot safely roll back unexpected path identities")
    os.replace(backup, source)
    fsync_dir(source.parent)
    restored = describe(source)
    _validate_metadata(source, item, compressed=False)
    if not matches(old, restored) or restored["nlink"] != 1 or restored["flags"] != 0:
        raise RuntimeError("rollback did not restore exact original")
    journal.write({"event": "rollback", "path": item["path"], "restored": restored})


def _committed_error(reason: str, source: Path, backup: Path,
                     new_id: tuple[int, int], old_id: tuple[int, int]) -> CommittedCleanupError:
    source_state = describe(source) if same_identity(source, new_id) else {"identity_mismatch": True}
    backup_state = describe(backup) if same_identity(backup, old_id) else None
    return CommittedCleanupError(reason, source=source, backup=backup,
                                 source_state=source_state, backup_state=backup_state)


def compress_one(item: dict[str, Any], index: int, *, plan: dict[str, Any],
                 plan_binding: PlanBinding, journal: Journal) -> dict[str, Any]:
    verify_plan(plan_binding)
    source = ROOT / item["path"]
    allowed = tuple((ROOT / value).resolve() for value in plan["allowed_roots"])
    _validate_source_path(source, allowed)
    before = describe(source)
    if before != _planned_state(item) or before["nlink"] != 1 or before["flags"] != 0:
        raise ValueError("source changed since the storage plan")
    _validate_metadata(source, item, compressed=False)
    closed(source)
    temporary = source.with_name(source.name + f".storage-copy-{index}")
    backup = source.with_name(source.name + f".storage-original-{index}")
    if temporary.exists() or backup.exists():
        raise ValueError("exclusive storage staging name already exists")
    old_id = identity(before)
    temp_id: tuple[int, int] | None = None
    journal.write({"event": "begin", "path": item["path"], "before": before,
                   "plan": plan_binding.__dict__})
    try:
        command = subprocess.run(["/usr/bin/ditto", "--hfsCompression", "--nocache",
                                  str(source), str(temporary)],
                                 capture_output=True, text=True, check=False)
        if temporary.exists():
            temp_id = identity(describe(temporary))
        if command.returncode != 0 or command.stderr:
            raise RuntimeError(f"ditto failed: {command.stderr}")
        if temp_id is None:
            raise RuntimeError("ditto did not create a copy")
        copy = _verify_copy(temporary, before, item)
        fsync_file(temporary)
        fsync_dir(source.parent)
        if describe(source) != before:
            raise RuntimeError("source changed during copy")
        _validate_metadata(source, item, compressed=False)
        closed(source)
        verify_plan(plan_binding)
        os.link(source, backup)
        fsync_dir(source.parent)
        linked_source = describe(source)
        linked_backup = describe(backup)
        if (identity(linked_source) != old_id or identity(linked_backup) != old_id
                or linked_source["nlink"] != 2 or linked_backup["nlink"] != 2
                or not matches(before, linked_source) or not matches(before, linked_backup)):
            raise RuntimeError("source/backup identity or content drifted after hardlink")
        _validate_metadata(source, item, compressed=False)
        _validate_metadata(backup, item, compressed=False)
        closed(source)
        journal.write({"event": "PREPARED", "path": item["path"],
                       "plan": plan_binding.__dict__, "old": before,
                       "new": copy, "backup": linked_backup})
    except BaseException:
        _cleanup_precommit(temporary, temp_id, backup, old_id)
        try:
            journal.write({"event": "precommit_failure", "path": item["path"]})
        except BaseException:
            pass
        raise

    new_id = temp_id
    assert new_id is not None
    try:
        os.replace(temporary, source)
        fsync_dir(source.parent)
    except BaseException as error:
        if same_identity(source, new_id) and same_identity(backup, old_id):
            try:
                _verify_copy(source, before, item)
            except BaseException:
                _rollback(source, backup, before, item, new_id, old_id, journal)
                raise RuntimeError("replace raised after invalid commit; exact original restored") from error
            raise _committed_error(f"replace raised after committing: {error!r}",
                                   source, backup, new_id, old_id) from error
        if same_identity(source, old_id) and same_identity(backup, old_id):
            _cleanup_precommit(temporary, new_id, backup, old_id)
            restored = describe(source)
            if not matches(before, restored) or restored["nlink"] != 1:
                raise RuntimeError("replace failure did not preserve exact original") from error
            raise
        cleanup_error: str | None = None
        try:
            _unlink_owned(temporary, new_id)
        except BaseException as cleanup:
            cleanup_error = repr(cleanup)
        conflict = {
            "event": "identity_conflict", "path": item["path"], "retry": False,
            "reason": repr(error), "cleanup_error": cleanup_error,
            "source": describe(source) if source.exists() else None,
            "backup": describe(backup) if same_identity(backup, old_id) else None,
        }
        try:
            journal.write(conflict)
        except BaseException as journal_error:
            conflict["journal_error"] = repr(journal_error)
        raise IdentityConflictError(json.dumps(conflict, sort_keys=True)) from error

    try:
        after = _verify_copy(source, before, item)
    except BaseException:
        _rollback(source, backup, before, item, new_id, old_id, journal)
        raise

    try:
        fsync_file(source)
        verify_plan(plan_binding)
        result = {"event": "complete", "path": item["path"], "before": before,
                  "after": describe(source),
                  "allocated_bytes_reclaimed": before["allocated_bytes"] - after["allocated_bytes"],
                  "current_free_disk_bytes": shutil.disk_usage(ROOT).free}
        journal.write({"event": "COMMITTED", "path": item["path"], "after": after,
                       "result": result})
        if not same_identity(backup, old_id):
            raise RuntimeError("backup identity changed before cleanup")
        backup.unlink()
        fsync_dir(source.parent)
        return result
    except BaseException as error:
        raise _committed_error(f"verified commit cleanup failed: {error!r}",
                               source, backup, new_id, old_id) from error


def main() -> int:
    if JOURNAL.exists():
        raise ValueError("storage pass cannot be rerun blindly")
    plan, binding = load_plan()
    journal = Journal(JOURNAL)
    results: list[dict[str, Any]] = []
    with LOCK.open("r+") as lock:
        info = os.fstat(lock.fileno())
        if (info.st_dev, info.st_ino) != LOCK_IDENTITY:
            raise ValueError("canonical lock identity changed")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, item in enumerate(plan["candidates"]):
            if shutil.disk_usage(ROOT).free >= PREFERRED_FREE:
                break
            try:
                results.append(compress_one(item, index, plan=plan,
                                            plan_binding=binding, journal=journal))
            except CommittedCleanupError as error:
                try:
                    journal.write({"event": "committed_cleanup_error", **error.evidence})
                finally:
                    raise
        verify_plan(binding)
        free = shutil.disk_usage(ROOT).free
        target_met = meets_hard_guard(free)
        journal.write({"event": "pass_complete", "files": len(results),
                       "allocated_bytes_reclaimed": sum(row["allocated_bytes_reclaimed"]
                                                         for row in results),
                       "free_disk_bytes": free, "hard_min_free_bytes": HARD_MIN_FREE,
                       "preferred_free_bytes": PREFERRED_FREE, "target_met": target_met,
                       "original_paths_and_bytes_retained": True,
                       "plan": binding.__dict__})
    print(json.dumps({"files": len(results), "free_disk_bytes": free,
                      "allocated_bytes_reclaimed": sum(row["allocated_bytes_reclaimed"]
                                                        for row in results),
                      "target_met": target_met}, sort_keys=True))
    return 0 if target_met else 1


def meets_hard_guard(free_bytes: int) -> bool:
    return free_bytes >= HARD_MIN_FREE


if __name__ == "__main__":
    raise SystemExit(main())
