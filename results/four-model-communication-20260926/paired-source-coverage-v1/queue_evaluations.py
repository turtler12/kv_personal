"""Run the two reviewed coverage endpoint evaluations sequentially."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable


SCHEMA = "paired-source-coverage-evaluation-queue/v1"
ARMS = ("broad", "repetition")
ROOT = Path("/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1")
OUTPUT = ROOT / "queue-v1"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
RESOURCE_LIMITS = {
    "minimum_free_bytes": 64 << 30,
    "allocator_limit_bytes": 52 << 30,
    "observed_process_ceiling_bytes": 60 << 30,
    "disk_bytes": 30 << 30,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_new(path: Path, value: dict[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def check(record: Any, label: str) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes"}:
        raise ValueError(f"invalid binding: {label}")
    path = Path(record["path"])
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.stat().st_size != record["bytes"]
        or sha256(path) != record["sha256"]
    ):
        raise ValueError(f"bound input changed: {label}")
    return path


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate(config_path: Path) -> dict[str, Any]:
    config = read(config_path)
    if (
        set(config)
        != {
            "schema",
            "output",
            "python",
            "queue",
            "launch",
            "lock",
            "evaluations",
            "quality_certified",
            "promotion_allowed",
        }
        or config.get("schema") != SCHEMA
        or config.get("output") != str(OUTPUT)
        or config.get("python") != PYTHON
        or config.get("quality_certified") is not False
        or config.get("promotion_allowed") is not False
    ):
        raise ValueError("queue scope changed")
    queue_path = check(config.get("queue"), "queue")
    if queue_path.resolve() != Path(__file__).resolve():
        raise ValueError("active queue executable is not bound")
    launch = check(config.get("launch"), "launcher")
    lock = config.get("lock")
    if (
        not isinstance(lock, dict)
        or set(lock) != {"path", "device", "inode"}
        or not Path(str(lock.get("path", ""))).is_absolute()
        or isinstance(lock.get("device"), bool)
        or not isinstance(lock.get("device"), int)
        or isinstance(lock.get("inode"), bool)
        or not isinstance(lock.get("inode"), int)
    ):
        raise ValueError("invalid persistent lock identity")
    lock_stat = Path(lock["path"]).stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (lock["device"], lock["inode"]):
        raise ValueError("persistent lock identity changed")
    entries = config.get("evaluations")
    if (
        not isinstance(entries, list)
        or tuple(item.get("arm") for item in entries) != ARMS
    ):
        raise ValueError("evaluation order changed")
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"arm", "protocol", "review"}:
            raise ValueError("invalid evaluation queue entry")
        protocol_path = check(item["protocol"], f"{item['arm']} protocol")
        review_path = check(item["review"], f"{item['arm']} review")
        protocol = read(protocol_path)
        review = read(review_path)
        if (
            protocol.get("schema") != "paired-source-coverage-evaluation-protocol/v1"
            or protocol.get("arm") != item["arm"]
            or protocol.get("timeout_seconds") != 8100
            or protocol.get("expected_rows") != 384
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False
            or protocol.get("resource_limits") != RESOURCE_LIMITS
            or protocol.get("code", {}).get("launch") != config["launch"]
            or review.get("verdict") != "APPROVE_EVALUATION_EXECUTION"
            or review.get("protocol_sha256") != item["protocol"]["sha256"]
            or review.get("quality_certified") is not False
        ):
            raise ValueError(f"{item['arm']} protocol or review changed")
    if launch != Path(config["launch"]["path"]):
        raise ValueError("launcher path changed")
    return config


def _prefix(protocol: dict[str, Any]) -> Path:
    return Path(protocol["output"])


def require_fresh_destination(prefix: Path) -> None:
    candidates = (
        prefix,
        prefix.with_suffix(".dispatch.json"),
        prefix.with_suffix(".launch.json"),
        prefix.with_suffix(".exit.json"),
        prefix.with_suffix(".log"),
        prefix.with_suffix(".monitor.log"),
        prefix.with_name(prefix.name + "-release.json"),
    )
    existing = [str(path) for path in candidates if path.exists()]
    if existing:
        raise FileExistsError(
            "evaluation destination is not fresh: " + ", ".join(existing)
        )


def validate_completion(item: dict[str, Any]) -> dict[str, Any]:
    protocol = read(Path(item["protocol"]["path"]))
    prefix = _prefix(protocol)
    exit_record = read(prefix.with_suffix(".exit.json"))
    done = read(prefix / "DONE.json")
    result_path = prefix / "result.json"
    result = read(result_path)
    raw_rows_path = prefix / "raw-rows.jsonl"
    score_path = prefix / "score.json"
    cleanup = result.get("final_cleanup")
    checkpoint = result.get("evaluated_checkpoint")
    checkpoint_evidence = result.get("checkpoint_evidence")
    adapter_frozen = result.get("adapter_frozen")
    expected_step = 116
    if (
        (prefix / "FAILED.json").exists()
        or exit_record.get("pid") != done.get("pid")
        or exit_record.get("returncode") != 0
        or exit_record.get("error") is not None
        or exit_record.get("driver_running") is not False
        or exit_record.get("protocol_sha256") != item["protocol"]["sha256"]
        or done.get("protocol_sha256") != item["protocol"]["sha256"]
        or done.get("arm") != item["arm"]
        or done.get("result_sha256") != sha256(result_path)
        or done.get("quality_certified") is not False
        or done.get("promotion_allowed") is not False
        or result.get("schema") != "paired-source-endpoint-evaluation-result/v1"
        or result.get("physical_rows") != 384
        or result.get("runtime_validations") != 384
        or result.get("checkpoint_arm") != item["arm"]
        or result.get("checkpoint_sha256") != protocol["inputs"]["checkpoint"]["sha256"]
        or not isinstance(checkpoint, dict)
        or checkpoint.get("arm") != item["arm"]
        or checkpoint.get("step") != expected_step
        or checkpoint.get("sha256") != protocol["inputs"]["checkpoint"]["sha256"]
        or not isinstance(checkpoint_evidence, dict)
        or checkpoint_evidence.get("arm") != item["arm"]
        or checkpoint_evidence.get("step") != expected_step
        or checkpoint_evidence.get("sha256")
        != protocol["inputs"]["checkpoint"]["sha256"]
        or not isinstance(adapter_frozen, dict)
        or adapter_frozen.get("identical") is not True
        or adapter_frozen.get("before_state_manifest")
        != checkpoint_evidence.get("state_manifest")
        or adapter_frozen.get("after_state_manifest")
        != checkpoint_evidence.get("state_manifest")
        or not is_sha256(result.get("raw_rows_sha256"))
        or not is_sha256(result.get("score_sha256"))
        or not raw_rows_path.is_file()
        or not score_path.is_file()
        or sha256(raw_rows_path) != result.get("raw_rows_sha256")
        or sha256(score_path) != result.get("score_sha256")
        or not isinstance(cleanup, dict)
        or cleanup.get("strict_zero_required") is not True
        or cleanup.get("allocated_after_cublas_clear") != 0
        or cleanup.get("reserved_after_cleanup") != 0
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
    ):
        raise ValueError(f"{item['arm']} evaluation completion changed")
    return {
        "arm": item["arm"],
        "pid": done["pid"],
        "protocol_sha256": item["protocol"]["sha256"],
        "result_sha256": done["result_sha256"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "raw_rows_sha256": result["raw_rows_sha256"],
        "score_sha256": result["score_sha256"],
        "physical_rows": 384,
        "runtime_validations": 384,
        "strict_zero_cleanup": True,
    }


def require_dead(pid: Any) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 2:
        raise ValueError("invalid owned evaluation PID")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise ValueError("owned evaluation PID remains active")


def verify_lock_released(lock: dict[str, Any]) -> dict[str, Any]:
    path = Path(lock["path"])
    descriptor = os.open(path, os.O_RDWR)
    try:
        observed = os.fstat(descriptor)
        if (observed.st_dev, observed.st_ino) != (lock["device"], lock["inode"]):
            raise ValueError("persistent lock identity changed after evaluation")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    except BlockingIOError as error:
        raise ValueError("evaluation did not release the shared GPU lock") from error
    finally:
        os.close(descriptor)
    return {
        "path": str(path),
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "acquired_after_evaluation": True,
        "unlinked": False,
    }


def run_queue(
    config_path: Path,
    *,
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
) -> dict[str, Any]:
    config = validate(config_path)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_new(
        output / "RUN.json",
        {
            "schema": "paired-source-coverage-evaluation-queue-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": sha256(config_path),
            "arms": list(ARMS),
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    completed = []
    try:
        for index, item in enumerate(config["evaluations"]):
            protocol = read(Path(item["protocol"]["path"]))
            require_fresh_destination(_prefix(protocol))
            command = [
                config["python"],
                "-u",
                config["launch"]["path"],
                "--protocol",
                item["protocol"]["path"],
                "--review",
                item["review"]["path"],
                "--protocol-sha256",
                item["protocol"]["sha256"],
                "--review-sha256",
                item["review"]["sha256"],
                "--monitor",
            ]
            launched = time.time()
            process = runner(command, stdin=subprocess.DEVNULL, check=False)
            if process.returncode != 0:
                raise RuntimeError(
                    f"{item['arm']} launcher exited {process.returncode}"
                )
            evidence = validate_completion(item)
            require_dead(evidence["pid"])
            lock_evidence = verify_lock_released(config["lock"])
            release = {
                "schema": "paired-source-coverage-evaluation-release/v1",
                "arm": item["arm"],
                "pid": evidence["pid"],
                "protocol_sha256": evidence["protocol_sha256"],
                "result_sha256": evidence["result_sha256"],
                "checkpoint_sha256": evidence["checkpoint_sha256"],
                "gpu_lane_released": True,
                "owned_pid_absent": True,
                "persistent_lock": lock_evidence,
                "quality_certified": False,
                "promotion_allowed": False,
            }
            protocol_prefix = _prefix(protocol)
            release_path = protocol_prefix.with_name(
                protocol_prefix.name + "-release.json"
            )
            write_new(release_path, release)
            evidence.update(
                index=index, launched_unix=launched, completed_unix=time.time()
            )
            evidence["release"] = {
                "path": str(release_path),
                "sha256": sha256(release_path),
                "bytes": release_path.stat().st_size,
            }
            write_new(output / f"{index:02d}-{item['arm']}.json", evidence)
            completed.append(evidence)
        terminal = {
            "schema": "paired-source-coverage-evaluation-queue-done/v1",
            "pid": os.getpid(),
            "finished_unix": time.time(),
            "config_sha256": sha256(config_path),
            "completed": completed,
            "quality_certified": False,
            "promotion_allowed": False,
        }
        write_new(output / "DONE.json", terminal)
        return terminal
    except BaseException as error:
        write_new(
            output / "FAILED.json",
            {
                "schema": "paired-source-coverage-evaluation-queue-failed/v1",
                "pid": os.getpid(),
                "failed_unix": time.time(),
                "completed": completed,
                "error_type": type(error).__name__,
                "error": str(error),
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = validate(args.config)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "config_sha256": sha256(args.config),
                    "arms": [item["arm"] for item in config["evaluations"]],
                }
            )
        )
    elif args.run:
        run_queue(args.config)
    else:
        parser.error("choose --run or --validate-only")


if __name__ == "__main__":
    main()
