"""Collect one completed endpoint evaluation without touching the active GPU lane."""

from __future__ import annotations

import argparse
import codecs
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Callable, Mapping

ARMS = ("broad", "repetition")
EVALUATION_FILES = (
    "RUN.json",
    "evaluation-plan.json",
    "result.json",
    "raw-rows.jsonl",
    "score.json",
    "cuda-memory.jsonl",
    "cuda-runtime-evidence.jsonl",
    "DONE.json",
)
REQUIRED_SIBLING_SUFFIXES = (".launch.json", ".exit.json", ".log")
OPTIONAL_SIBLING_SUFFIXES = (".dispatch.json", ".monitor.log")
DENIED_SUFFIXES = (".pt", ".bin", ".safetensors")
QUEUE_CONFIG_SHA256 = "aafc40b2af96559c1d702ce701654732b512b92854b7e8a6715247dd825c7a27"
MAX_FILE_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 1 << 30


class CollectionError(ValueError):
    """The completed evaluation evidence is absent, mutable, or unsafe to copy."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CollectionError(f"invalid JSON evidence: {path}: {error}") from error
    if not isinstance(value, dict):
        raise CollectionError(f"JSON evidence is not an object: {path}")
    return value


def _regular_text(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise CollectionError(f"missing evidence: {path}") from error
    if path.is_symlink() or not stat.S_ISREG(mode):
        raise CollectionError(f"evidence is not a regular file: {path}")
    lowered = path.name.lower()
    if lowered == "failed.json" or "spool" in lowered or path.suffix in DENIED_SUFFIXES:
        raise CollectionError(f"unsafe evidence path: {path}")
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            if b"\0" in block:
                raise CollectionError(f"binary evidence denied: {path}")
            try:
                decoder.decode(block)
            except UnicodeDecodeError as error:
                raise CollectionError(f"non-UTF8 evidence denied: {path}") from error
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as error:
        raise CollectionError(f"non-UTF8 evidence denied: {path}") from error
    if path.suffix == ".json":
        _json(path)
    elif path.suffix == ".jsonl":
        try:
            with path.open() as stream:
                for number, line in enumerate(stream, 1):
                    if line.strip() and not isinstance(json.loads(line), dict):
                        raise CollectionError(
                            f"JSONL row is not an object: {path}:{number}"
                        )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CollectionError(f"invalid JSONL evidence: {path}: {error}") from error


def _dead(pid: Any, probe: Callable[[int, int], None]) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 2:
        raise CollectionError("invalid owned process PID")
    try:
        probe(pid, 0)
    except ProcessLookupError:
        return
    raise CollectionError(f"owned process remains active: {pid}")


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def _identity(path: Path) -> dict[str, Any]:
    observed = path.stat()
    return {
        **_binding(path),
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
        "ctime_ns": observed.st_ctime_ns,
    }


def _copy_one(source: Path, destination: Path, expected: Mapping[str, Any]) -> None:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as src, destination.open("xb") as dst:
        while block := src.read(1 << 20):
            total += len(block)
            if total > MAX_FILE_BYTES:
                raise CollectionError(
                    "evidence file grew beyond the archive size limit"
                )
            digest.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    if (
        total != expected.get("bytes")
        or digest.hexdigest() != expected.get("sha256")
        or _binding(destination).get("sha256") != expected.get("sha256")
        or destination.stat().st_size != expected.get("bytes")
        or _identity(source) != expected
    ):
        raise CollectionError(f"evidence changed while copying: {source}")


def _commit_payload(output: Path, staging: Path, owned: tuple[int, int]) -> None:
    if (output.stat().st_dev, output.stat().st_ino) != owned:
        raise CollectionError("archive destination identity changed before commit")
    staging.rename(output / "payload")


def _same_payload(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("sha256", "bytes"))
    )


def _admit_sizes(paths: list[Path]) -> None:
    total = 0
    for path in paths:
        try:
            size = path.lstat().st_size
        except OSError as error:
            raise CollectionError(f"missing evidence: {path}") from error
        if size > MAX_FILE_BYTES:
            raise CollectionError("evidence file exceeds the archive size limit")
        total += size
        if total > MAX_ARCHIVE_BYTES:
            raise CollectionError("evidence aggregate exceeds the archive size limit")


def collect_completed_arm(
    *,
    arm: str,
    protocol_path: Path,
    protocol_sha256: str,
    protocol_bytes: int,
    queue_record_path: Path,
    output: Path,
    process_probe: Callable[[int, int], None] = os.kill,
) -> dict[str, Any]:
    """Validate and atomically copy the allowlisted metadata for one completed arm."""
    if arm not in ARMS or output.exists():
        raise CollectionError("invalid arm or nonexclusive archive destination")
    _admit_sizes([protocol_path])
    _regular_text(protocol_path)
    if (
        sha256(protocol_path) != protocol_sha256
        or protocol_path.stat().st_size != protocol_bytes
    ):
        raise CollectionError("frozen protocol binding changed")
    protocol = _json(protocol_path)
    source = Path(str(protocol.get("output", "")))
    if (
        protocol.get("schema") != "paired-source-coverage-evaluation-protocol/v1"
        or protocol.get("arm") != arm
        or protocol.get("expected_rows") != 384
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("training_allowed") is not False
        or source.name != f"evaluate-{arm}-v1"
    ):
        raise CollectionError("evaluation protocol scope changed")
    if source.is_symlink() or not source.is_dir() or (source / "FAILED.json").exists():
        raise CollectionError("evaluation is failed, missing, or symlinked")
    observed_names = {path.name for path in source.iterdir()}
    if observed_names != {*EVALUATION_FILES, "case-evidence", "temporary-case-spool"}:
        raise CollectionError("evaluation file inventory changed")
    spool = source / "temporary-case-spool"
    if spool.is_symlink() or not spool.is_dir() or any(spool.iterdir()):
        raise CollectionError("temporary case spool is not an empty regular directory")
    case_directory = source / "case-evidence"
    if case_directory.is_symlink() or not case_directory.is_dir():
        raise CollectionError("case evidence directory changed")
    case_files = sorted(case_directory.iterdir())
    if len(case_files) != 32 or any(
        path.suffix != ".json" or path.name == "FAILED.json" for path in case_files
    ):
        raise CollectionError("case evidence inventory changed")
    siblings = [source.with_suffix(suffix) for suffix in REQUIRED_SIBLING_SUFFIXES]
    optional_siblings = [
        source.with_suffix(suffix) for suffix in OPTIONAL_SIBLING_SUFFIXES
    ]
    if any(path.exists() for path in optional_siblings):
        if not all(path.exists() for path in optional_siblings):
            raise CollectionError("optional dispatch/monitor evidence is incomplete")
        siblings.extend(optional_siblings)
    release_path = source.with_name(source.name + "-release.json")
    queue_run_path = queue_record_path.parent / "RUN.json"
    files = [
        protocol_path,
        *[source / name for name in EVALUATION_FILES],
        *case_files,
        *siblings,
        release_path,
        queue_record_path,
        queue_run_path,
    ]
    if any(path.name == "FAILED.json" for path in queue_record_path.parent.iterdir()):
        raise CollectionError("queue failure evidence coexists with completion")
    _admit_sizes(files)
    for path in files:
        _regular_text(path)
    for path in case_files:
        case = _json(path)
        if (
            case.get("physical_rows") != 12
            or case.get("quality_certified") is not False
        ):
            raise CollectionError("case evidence completion changed")

    done = _json(source / "DONE.json")
    plan = _json(source / "evaluation-plan.json")
    result = _json(source / "result.json")
    exited = _json(source.with_suffix(".exit.json"))
    launched = _json(source.with_suffix(".launch.json"))
    release = _json(release_path)
    queue_record = _json(queue_record_path)
    queue_run = _json(queue_run_path)
    raw = source / "raw-rows.jsonl"
    score = source / "score.json"
    cleanup = result.get("final_cleanup")
    checkpoint = result.get("evaluated_checkpoint")
    lock = release.get("persistent_lock")
    raw_rows = [
        json.loads(line) for line in raw.read_text().splitlines() if line.strip()
    ]
    case_counts = Counter(row.get("case_id") for row in raw_rows)
    plan_protocol = plan.get("bindings", {}).get("protocol")
    if (
        done.get("arm") != arm
        or done.get("pid") != exited.get("pid")
        or launched.get("pid") != done.get("pid")
        or launched.get("monitor_pid") != exited.get("monitor_pid")
        or exited.get("returncode") != 0
        or exited.get("error") is not None
        or exited.get("driver_running") is not False
        or done.get("protocol_sha256") != protocol_sha256
        or exited.get("protocol_sha256") != protocol_sha256
        or done.get("result_sha256") != sha256(source / "result.json")
        or result.get("schema") != "paired-source-endpoint-evaluation-result/v1"
        or result.get("physical_rows") != 384
        or result.get("runtime_validations") != 384
        or len(raw_rows) != 384
        or len(case_counts) != 32
        or set(case_counts.values()) != {12}
        or {path.stem for path in case_files} != set(case_counts)
        or not _same_payload(
            plan_protocol,
            {
                "sha256": protocol_sha256,
                "bytes": protocol_bytes,
            },
        )
        or result.get("raw_rows_sha256") != sha256(raw)
        or result.get("score_sha256") != sha256(score)
        or not isinstance(checkpoint, Mapping)
        or not isinstance(cleanup, Mapping)
        or cleanup.get("strict_zero_required") is not True
        or cleanup.get("allocated_after_cublas_clear") != 0
        or cleanup.get("reserved_after_cleanup") != 0
        or done.get("quality_certified") is not False
        or done.get("promotion_allowed") is not False
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or release.get("schema") != "paired-source-coverage-evaluation-release/v1"
        or release.get("arm") != arm
        or release.get("pid") != done.get("pid")
        or release.get("protocol_sha256") != protocol_sha256
        or release.get("result_sha256") != done.get("result_sha256")
        or release.get("gpu_lane_released") is not True
        or release.get("owned_pid_absent") is not True
        or release.get("quality_certified") is not False
        or release.get("promotion_allowed") is not False
        or not isinstance(lock, Mapping)
        or lock.get("acquired_after_evaluation") is not True
        or lock.get("unlinked") is not False
        or queue_record.get("arm") != arm
        or queue_record.get("pid") != done.get("pid")
        or queue_record_path.name != f"{ARMS.index(arm):02d}-{arm}.json"
        or queue_record.get("index") != ARMS.index(arm)
        or queue_record.get("protocol_sha256") != protocol_sha256
        or queue_record.get("result_sha256") != done.get("result_sha256")
        or queue_record.get("checkpoint_sha256") != checkpoint.get("sha256")
        or queue_record.get("raw_rows_sha256") != result.get("raw_rows_sha256")
        or queue_record.get("score_sha256") != result.get("score_sha256")
        or not _same_payload(queue_record.get("release"), _binding(release_path))
        or queue_record.get("physical_rows") != 384
        or queue_record.get("runtime_validations") != 384
        or queue_record.get("strict_zero_cleanup") is not True
        or queue_run.get("schema") != "paired-source-coverage-evaluation-queue-run/v1"
        or queue_run.get("config_sha256") != QUEUE_CONFIG_SHA256
        or queue_run.get("arms") != list(ARMS)
        or queue_run.get("quality_certified") is not False
        or queue_run.get("promotion_allowed") is not False
    ):
        raise CollectionError("completed evaluation provenance changed")
    lock_path = Path(str(lock.get("path", "")))
    lock_stat = lock_path.stat()
    if lock_path.is_symlink() or (lock_stat.st_dev, lock_stat.st_ino) != (
        lock.get("device"),
        lock.get("inode"),
    ):
        raise CollectionError("persistent lock identity changed")
    _dead(done.get("pid"), process_probe)
    _dead(exited.get("monitor_pid"), process_probe)
    initial = {path: _identity(path) for path in files}

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as error:
        raise CollectionError("archive destination was concurrently created") from error
    owned = (output.stat().st_dev, output.stat().st_ino)
    staging = output / ".payload.tmp"
    staging.mkdir()
    copied: list[dict[str, Any]] = []
    copied_bytes = 0
    try:
        categories = {
            "protocol": [protocol_path],
            "evaluation": [source / name for name in EVALUATION_FILES],
            "case-evidence": case_files,
            "siblings": [*siblings, release_path],
            "queue": [queue_record_path, queue_run_path],
        }
        for category, paths in categories.items():
            directory = staging / category
            directory.mkdir()
            for path in paths:
                destination = directory / path.name
                _copy_one(path, destination, initial[path])
                copied_bytes += initial[path]["bytes"]
                if copied_bytes > MAX_ARCHIVE_BYTES:
                    raise CollectionError(
                        "archive grew beyond its aggregate size limit"
                    )
                copied.append(
                    {
                        "category": category,
                        "name": path.name,
                        "sha256": initial[path]["sha256"],
                        "bytes": initial[path]["bytes"],
                    }
                )
        receipt = {
            "schema": "paired-source-coverage-evaluation-evidence-archive/v1",
            "arm": arm,
            "protocol_sha256": protocol_sha256,
            "result_sha256": done["result_sha256"],
            "driver_pid": done["pid"],
            "monitor_pid": exited["monitor_pid"],
            "owned_processes_absent": True,
            "persistent_lock": dict(lock),
            "files": copied,
            "file_count": len(copied),
            "quality_certified": False,
            "promotion_allowed": False,
        }
        receipt_path = staging / "RECEIPT.json"
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _commit_payload(output, staging, owned)
        return receipt
    except BaseException:
        try:
            if (
                output.exists()
                and (output.stat().st_dev, output.stat().st_ino) == owned
            ):
                shutil.rmtree(output)
        except OSError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--protocol-bytes", type=int, required=True)
    parser.add_argument("--queue-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = collect_completed_arm(
        arm=args.arm,
        protocol_path=args.protocol,
        protocol_sha256=args.protocol_sha256,
        protocol_bytes=args.protocol_bytes,
        queue_record_path=args.queue_record,
        output=args.output,
    )
    print(
        json.dumps(
            {"archive": str(args.output), "files": receipt["file_count"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

__all__ = ["CollectionError", "collect_completed_arm"]
