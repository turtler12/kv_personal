"""Bounded supervisor for the one-shot supervised initializer smoke."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def write(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump({**value, **FLAGS}, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def query_child(pid: int, gpu_uuid: str) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    process_bytes = 0
    owners = []
    for line in completed.stdout.splitlines():
        if line.strip():
            gpu, owner, memory = (part.strip() for part in line.split(","))
            if gpu == gpu_uuid:
                row = {
                    "gpu_uuid": gpu,
                    "pid": int(owner),
                    "memory_mib": int(memory),
                }
                owners.append(row)
                if row["pid"] == pid:
                    process_bytes += row["memory_mib"] * 1024 * 1024
    rss_pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
    return {
        "process_bytes": process_bytes,
        "host_rss_bytes": rss_pages * os.sysconf("SC_PAGE_SIZE"),
        "owners": owners,
    }


def terminate(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def within_bounds(row: Mapping[str, int], cuda: Mapping[str, int]) -> bool:
    return (
        row["process_bytes"] <= cuda["process_ceiling_bytes"]
        and row["host_rss_bytes"] <= cuda["host_rss_ceiling_bytes"]
    )


def owners_valid(
    owners: list[Mapping[str, Any]], child_pid: int, protected_pid: int
) -> bool:
    pids = [row.get("pid") for row in owners]
    return protected_pid in pids and all(
        pid in {protected_pid, child_pid} for pid in pids
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    parent = Path(protocol["output_root"])
    parent.mkdir(parents=True, exist_ok=False)
    write(
        parent / "dispatch.json",
        {
            "protocol_sha256": args.protocol_sha256,
            "unix": time.time(),
            "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIG,
        },
    )
    environment = dict(os.environ)
    environment["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    proc: subprocess.Popen[bytes] | None = None
    observations: list[dict[str, Any]] = []
    started = time.monotonic()
    timed_out = False
    error: dict[str, str] | None = None
    try:
        with (parent / "run.log").open("xb") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(args.protocol.parent / "smoke_driver.py"),
                    "--protocol",
                    str(args.protocol),
                    "--protocol-sha256",
                    args.protocol_sha256,
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env=environment,
            )
            write(
                parent / "launch.json",
                {
                    "pid": proc.pid,
                    "started_unix": time.time(),
                    "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIG,
                },
            )
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > protocol["timeout_seconds"]:
                    timed_out = True
                    error = {
                        "type": "TimeoutExpired",
                        "message": "600 second smoke timeout",
                    }
                    terminate(proc)
                    break
                try:
                    row = {
                        "unix": time.time(),
                        **query_child(proc.pid, protocol["cuda"]["gpu_uuid"]),
                    }
                except BaseException as exception:
                    error = {
                        "type": type(exception).__name__,
                        "message": str(exception),
                    }
                    terminate(proc)
                    break
                observations.append(row)
                with (parent / "resource-observations.jsonl").open("a") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                if not owners_valid(
                    row["owners"], proc.pid, protocol["cuda"]["protected_pid"]
                ):
                    error = {
                        "type": "ResourceIsolationFailure",
                        "message": "unexpected GPU owner observed during smoke",
                    }
                    terminate(proc)
                    break
                if not within_bounds(row, protocol["cuda"]):
                    error = {
                        "type": "ResourceCeilingExceeded",
                        "message": "smoke process resource ceiling exceeded",
                    }
                    terminate(proc)
                    break
                time.sleep(1)
            if proc.poll() is None:
                terminate(proc)
            proc.wait()
    except BaseException as exception:
        error = {"type": type(exception).__name__, "message": str(exception)}
        if proc is not None:
            terminate(proc)
    if proc is None:
        raise RuntimeError("smoke child was not created")
    exit_record = {
        "unix": time.time(),
        "pid": proc.pid,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "signals_received": [],
        "error": error,
        "resource_observations": len(observations),
        "maximum_process_bytes": max(
            (row["process_bytes"] for row in observations), default=0
        ),
        "maximum_host_rss_bytes": max(
            (row["host_rss_bytes"] for row in observations), default=0
        ),
    }
    write(parent / "exit.json", exit_record)
    if proc.returncode != 0 or error is not None:
        raise RuntimeError(f"smoke child failed: {exit_record}")
    print(json.dumps(exit_record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
