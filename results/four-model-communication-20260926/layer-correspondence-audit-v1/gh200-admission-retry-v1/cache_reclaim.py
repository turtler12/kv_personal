"""Advisory eviction of clean page-cache pages for one frozen source inventory."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time
from typing import Any, Sequence

INVENTORY = Path(
    "/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2/"
    "attempt-v1/gh200/run-v1/recipient/source-files-after.json"
)
INVENTORY_BYTES = 2_829_842
INVENTORY_SHA256 = "83a38f35bc46526b23ed973796db5f537355b20b4f8440e13b52de4eddc54d2a"
ALLOWED_PARENTS = {
    Path(
        "/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2/"
        "attempt-v1/gh200/run-v1/source"
    ): 6208,
    Path(
        "/home/ubuntu/model-mesh-20260926/natural-scale-pilot-v1/attempt-v1/gh200/"
        "run-v1/source"
    ): 2048,
}
LOCK = Path("/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock")
LOCK_DEVICE = 64769
LOCK_INODE = 19190451
GPU_UUID = "GPU-6921986c-762e-7cca-b03f-abc354e13109"
PROTECTED_PID = 25085
VERIFIER_PID = 427224
TARGET_FREE_BYTES = 50 * 1024**3
NODE_MEMORY = Path("/sys/devices/system/node/node1/meminfo")
DIGIT_PT = re.compile(r"^[0-9]+\.pt$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class BoundFile:
    case_id: str
    path: Path
    size: int
    sha256: str
    inode: int
    mtime_ns: int


class CacheReclaimError(RuntimeError):
    """The frozen inventory, resource admission, or readonly file identity changed."""


class PartialReclaimError(RuntimeError):
    """An interrupt stopped advisory work after some effects were recorded."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("cache advisory interrupted after partial effects")
        self.result = result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise CacheReclaimError("inventory is not a regular nonsymlink file")
    if path.stat().st_size != INVENTORY_BYTES or file_sha256(path) != INVENTORY_SHA256:
        raise CacheReclaimError("inventory bytes or SHA-256 changed")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise CacheReclaimError("inventory JSON changed")
    return value


def validate_inventory(path: Path = INVENTORY) -> list[BoundFile]:
    """Validate all 8,256 metadata bindings and file stats without reading tensor payloads."""

    value = _json(path)
    if set(value) != {"case_ids", "files", "source_files_unchanged"}:
        raise CacheReclaimError("inventory schema changed")
    case_ids, files = value["case_ids"], value["files"]
    if (
        value["source_files_unchanged"] is not True
        or not isinstance(case_ids, list)
        or len(case_ids) != sum(ALLOWED_PARENTS.values())
        or len(set(case_ids)) != sum(ALLOWED_PARENTS.values())
        or not isinstance(files, dict)
        or set(files) != set(case_ids)
    ):
        raise CacheReclaimError("inventory identity changed")
    result: list[BoundFile] = []
    parents: Counter[Path] = Counter()
    for case_id in case_ids:
        binding = files.get(case_id)
        if (
            not isinstance(case_id, str)
            or not case_id
            or not isinstance(binding, dict)
            or set(binding) != {"path", "bytes", "sha256"}
            or isinstance(binding.get("bytes"), bool)
            or not isinstance(binding.get("bytes"), int)
            or binding["bytes"] <= 0
            or not isinstance(binding.get("sha256"), str)
            or DIGIT_PT.fullmatch(Path(str(binding.get("path", ""))).name) is None
            or HEX64.fullmatch(binding["sha256"]) is None
        ):
            raise CacheReclaimError("source binding schema changed")
        candidate = Path(binding["path"])
        if not candidate.is_absolute() or candidate.parent not in ALLOWED_PARENTS:
            raise CacheReclaimError("source path escaped the two allowed parents")
        observed = candidate.lstat()
        if (
            not stat.S_ISREG(observed.st_mode)
            or candidate.is_symlink()
            or observed.st_size != binding["bytes"]
        ):
            raise CacheReclaimError("bound source file type or size changed")
        parents[candidate.parent] += 1
        result.append(
            BoundFile(
                case_id=case_id,
                path=candidate,
                size=observed.st_size,
                sha256=binding["sha256"],
                inode=observed.st_ino,
                mtime_ns=observed.st_mtime_ns,
            )
        )
    if parents != Counter(ALLOWED_PARENTS):
        raise CacheReclaimError("allowed-parent source counts changed")
    return result


def node_memory(path: Path = NODE_MEMORY) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in path.read_text().splitlines():
        fields = line.replace(":", "").split()
        if len(fields) >= 4 and fields[0] == "Node" and fields[1] == "1":
            number = int(fields[3])
            values[fields[2]] = number * 1024 if fields[-1] == "kB" else number
    if not values:
        raise CacheReclaimError("node1 memory evidence unavailable")
    return values


def nvidia_observation() -> dict[str, Any]:
    gpu_lines = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free,memory.used",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.splitlines()
    gpu = None
    for line in gpu_lines:
        uuid, free, used = [part.strip() for part in line.split(",")]
        if uuid == GPU_UUID:
            gpu = {"uuid": uuid, "free_bytes": int(free) * 1024**2,
                   "used_bytes": int(used) * 1024**2}
    if gpu is None:
        raise CacheReclaimError("GH200 GPU UUID is absent")
    app_lines = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.splitlines()
    owners = []
    for line in app_lines:
        pid, uuid, used = [part.strip() for part in line.split(",")]
        if uuid == GPU_UUID:
            owners.append({"pid": int(pid), "used_bytes": int(used) * 1024**2})
    gpu["compute_owners"] = owners
    return gpu


def resource_admission(gpu: dict[str, Any]) -> None:
    if verifier_alive():
        raise CacheReclaimError("physical verifier 427224 is still alive")
    owners = gpu.get("compute_owners")
    if (
        not isinstance(owners, list)
        or len(owners) != 1
        or not isinstance(owners[0], dict)
        or owners[0].get("pid") != PROTECTED_PID
        or isinstance(owners[0].get("used_bytes"), bool)
        or not isinstance(owners[0].get("used_bytes"), int)
        or owners[0]["used_bytes"] < 0
    ):
        raise CacheReclaimError("GH200 compute owners differ from protected PID 25085 only")


def verifier_alive() -> bool:
    return Path(f"/proc/{VERIFIER_PID}").exists()


def acquire_lock() -> Any:
    stream = LOCK.open("r+")
    observed = os.fstat(stream.fileno())
    if (observed.st_dev, observed.st_ino) != (LOCK_DEVICE, LOCK_INODE):
        stream.close()
        raise CacheReclaimError("original GH200 lock identity changed")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def advise(record: BoundFile, *, page_size: int | None = None) -> dict[str, Any]:
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if not callable(fadvise) or not isinstance(dontneed, int):
        raise CacheReclaimError("POSIX_FADV_DONTNEED is unavailable")
    page = page_size or os.sysconf("SC_PAGE_SIZE")
    length = (record.size // page) * page
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(record.path, flags)
    try:
        before = os.fstat(descriptor)
        if (
            before.st_ino != record.inode
            or before.st_size != record.size
            or before.st_mtime_ns != record.mtime_ns
            or not stat.S_ISREG(before.st_mode)
        ):
            raise CacheReclaimError("source changed between inventory validation and open")
        fadvise(descriptor, 0, length, dontneed)
        after = os.fstat(descriptor)
        if (
            after.st_ino != record.inode
            or after.st_size != record.size
            or after.st_mtime_ns != record.mtime_ns
        ):
            raise CacheReclaimError("readonly advisory operation changed source metadata")
    finally:
        os.close(descriptor)
    return {
        "case_id": record.case_id,
        "path": str(record.path),
        "bytes": record.size,
        "advised_bytes": length,
        "inode": record.inode,
        "mtime_ns": record.mtime_ns,
        "advisory_only": True,
    }


def execute(
    mode: str, limit: int | None, start_index: int | None, *, inventory: Path = INVENTORY
) -> dict[str, Any]:
    started = time.time()
    before = {"nvidia": nvidia_observation(), "node1_memory": node_memory()}
    resource_admission(before["nvidia"])
    records = sorted(validate_inventory(inventory), key=lambda row: (str(row.path), row.case_id))
    if mode == "pilot":
        if limit != 256 or start_index is not None:
            raise CacheReclaimError("pilot mode requires exact --limit 256 and no start index")
        selected = records[:256]
    elif mode == "all":
        if limit is not None or start_index != 256:
            raise CacheReclaimError("all mode requires exact --start-index 256 and no limit")
        selected = records[start_index:]
    else:
        raise CacheReclaimError("mode changed")
    advised: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    batches: list[dict[str, Any]] = []
    floor_restored = False
    interrupted: BaseException | None = None
    lock = acquire_lock()
    try:
        locked_gpu: dict[str, Any] | None = None
        try:
            locked_gpu = nvidia_observation()
            resource_admission(locked_gpu)
            floor_restored = locked_gpu["free_bytes"] >= TARGET_FREE_BYTES
        except Exception as error:
            errors.append({"stage": "locked_pre_advice_admission",
                           "error_type": type(error).__name__, "error": str(error)})
        if not errors and not floor_restored:
            for start in range(0, len(selected), 256):
                batch = selected[start:start + 256]
                for record in batch:
                    try:
                        advised.append(advise(record))
                    except Exception as error:
                        errors.append({"case_id": record.case_id, "path": str(record.path),
                                       "error_type": type(error).__name__, "error": str(error)})
                observed = None
                admission_error = None
                try:
                    observed = nvidia_observation()
                    resource_admission(observed)
                except Exception as error:
                    admission_error = {
                        "stage": "post_batch_admission", "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    errors.append(admission_error)
                batches.append({
                    "start_index": (0 if mode == "pilot" else 256) + start,
                    "records": len(batch), "nvidia": observed,
                    "admission_passed": admission_error is None,
                    **({"error": admission_error} if admission_error is not None else {}),
                })
                if admission_error is not None:
                    break
                assert observed is not None
                if observed["free_bytes"] >= TARGET_FREE_BYTES:
                    floor_restored = True
                    break
    except BaseException as error:
        interrupted = error
        errors.append({"stage": "interrupt", "error_type": type(error).__name__,
                       "error": str(error)})
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    after: dict[str, Any] = {"nvidia": None, "node1_memory": None}
    try:
        after["nvidia"] = nvidia_observation()
        resource_admission(after["nvidia"])
    except Exception as error:
        errors.append({"stage": "final_nvidia_observation",
                       "error_type": type(error).__name__, "error": str(error)})
    try:
        after["node1_memory"] = node_memory()
    except Exception as error:
        errors.append({"stage": "final_node1_observation",
                       "error_type": type(error).__name__, "error": str(error)})
    result = {
        "schema": "layer-correspondence-audit-gh200-cache-reclaim/v1",
        "mode": mode,
        "inventory_sha256": INVENTORY_SHA256,
        "selected_records": len(selected),
        "processed_records": len(advised) + sum("case_id" in row for row in errors),
        "advised_records": advised,
        "errors": errors,
        "batch_observations": batches,
        "target_free_bytes": TARGET_FREE_BYTES,
        "target_free_floor_restored": floor_restored,
        "before": before,
        "after": after,
        "advisory_only": True,
        "quality_claimed": False,
        "started_unix": started,
        "finished_unix": time.time(),
    }
    if interrupted is not None:
        raise PartialReclaimError(result) from interrupted
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int)
    args = parser.parse_args(argv)
    mode = "pilot" if args.pilot else "all"
    try:
        result = execute(mode, args.limit, args.start_index)
    except PartialReclaimError as error:
        result = error.result
    except Exception as error:
        result = {
            "schema": "layer-correspondence-audit-gh200-cache-reclaim/v1",
            "mode": mode,
            "inventory_sha256": INVENTORY_SHA256,
            "advised_records": [],
            "errors": [{"error_type": type(error).__name__, "error": str(error)}],
            "advisory_only": True,
            "quality_claimed": False,
            "finished_unix": time.time(),
        }
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
