#!/usr/bin/env python3
"""Sample system paging and one bound training process without importing models."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


SCHEMA = "mesh-multiquery-memory3-process-monitor/v1"
DEFAULT_MODULE = "router.research.real_kv_transfer.mesh_campaign"
TAIL_BYTES = 4 * 1024 * 1024
BASE = Path(__file__).resolve().parent
DEFAULT_LAUNCH = BASE / "multiquery-memory3-probe-v1-launch.json"
DEFAULT_OUTPUT = BASE / "multiquery-memory3-probe-v1-memory-samples.jsonl"


def command_output(arguments: list[str]) -> str:
    return subprocess.run(
        arguments,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout


def parse_vm_stat(text: str) -> dict[str, int]:
    first, *lines = text.splitlines()
    page = re.search(r"page size of\s+(\d+) bytes", first)
    if page is None:
        raise ValueError("vm_stat lacks page size")
    counts: dict[str, int] = {}
    for line in lines:
        match = re.match(r"\s*([^:]+):\s*(\d+)\.?\s*$", line)
        if match:
            counts[match.group(1).strip().lower()] = int(match.group(2))
    if "swapins" not in counts or "swapouts" not in counts:
        raise ValueError("vm_stat lacks swap counters")
    return {
        "page_size_bytes": int(page.group(1)),
        "swapins_pages": counts["swapins"],
        "swapouts_pages": counts["swapouts"],
    }


def parse_swapusage(text: str) -> dict[str, Any]:
    values = {
        name: float(value)
        for name, value in re.findall(r"(total|used|free)\s*=\s*([0-9.]+)M", text)
    }
    if set(values) != {"total", "used", "free"}:
        raise ValueError("sysctl vm.swapusage has unexpected output")
    return {
        "total_bytes": round(values["total"] * 1024 * 1024),
        "used_bytes": round(values["used"] * 1024 * 1024),
        "free_bytes": round(values["free"] * 1024 * 1024),
        "raw": text.strip(),
    }


def process_record(pid: int) -> dict[str, Any] | None:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "pid=,etime=,%cpu=,rss=,command="],
        capture_output=True,
        text=True,
        timeout=5,
    )
    line = result.stdout.strip()
    if result.returncode != 0 or not line:
        return None
    fields = line.split(None, 4)
    if len(fields) != 5 or int(fields[0]) != pid:
        raise ValueError("ps returned an unexpected process row")
    return {
        "pid": pid,
        "elapsed": fields[1],
        "cpu_percent": float(fields[2]),
        "rss_bytes": int(fields[3]) * 1024,
        "command": fields[4],
    }


def process_matches(record: dict[str, Any], module: str, output: Path) -> bool:
    command = record["command"]
    return module in command and str(output) in command


def completed_step(path: Path) -> int:
    """Return the newest complete JSONL step, ignoring a partial final write."""

    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        start = max(0, size - TAIL_BYTES)
        stream.seek(start)
        data = stream.read()
    if start:
        newline = data.find(b"\n")
        data = data[newline + 1 :] if newline >= 0 else b""
    if data and not data.endswith(b"\n"):
        newline = data.rfind(b"\n")
        data = data[: newline + 1] if newline >= 0 else b""
    for raw in reversed(data.splitlines()):
        try:
            row = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        step = row.get("step") if isinstance(row, dict) else None
        if isinstance(step, int) and step >= 0:
            return step
    return 0


def validate_launch(launch: dict[str, Any], module: str) -> tuple[int, Path]:
    pid, output, command = launch.get("pid"), launch.get("output"), launch.get("command")
    if not isinstance(pid, int) or pid <= 0 or not isinstance(output, str):
        raise ValueError("launch record lacks PID or output")
    if not isinstance(command, list) or module not in command:
        raise ValueError("launch record is not bound to the expected module")
    try:
        output_index = command.index("--output") + 1
    except (ValueError, IndexError) as error:
        raise ValueError("launch command lacks output binding") from error
    path = Path(output).resolve()
    if Path(command[output_index]).resolve() != path:
        raise ValueError("launch output differs from command")
    return pid, path


def sample(pid: int, process: dict[str, Any], training: Path, started: float) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "record_type": "sample",
        "unix": time.time(),
        "monitor_wall_seconds": time.monotonic() - started,
        "process": process,
        "vm_stat": parse_vm_stat(command_output(["vm_stat"])),
        "swapusage": parse_swapusage(command_output(["sysctl", "vm.swapusage"])),
        "completed_step": completed_step(training),
        "run_pid": pid,
        "counters_scope": "system_wide_not_process_exclusive",
        "rss_semantics": "point_sample_not_peak",
    }


def write_record(stream: Any, record: dict[str, Any]) -> None:
    stream.write(json.dumps(record, sort_keys=True) + "\n")
    stream.flush()


def next_deadline(previous: float, interval: float, now: float) -> float:
    scheduled = previous + interval
    return scheduled if scheduled > now else now + interval


def monitor(launch_path: Path, destination: Path, interval: float, module: str) -> str:
    if interval <= 0:
        raise ValueError("sampling interval must be positive")
    launch = json.loads(launch_path.read_text())
    pid, output = validate_launch(launch, module)
    training = output / "training.jsonl"
    started, samples = time.monotonic(), 0
    next_sample = started
    final_reason = "monitor_error"
    final_process: dict[str, Any] | None = None
    with destination.open("x") as stream:
        try:
            while True:
                process = process_record(pid)
                final_process = process
                if process is None:
                    final_reason = "pid_gone"
                    break
                if not process_matches(process, module, output):
                    final_reason = "process_identity_changed"
                    break
                write_record(stream, sample(pid, process, training, started))
                samples += 1
                next_sample = next_deadline(next_sample, interval, time.monotonic())
                time.sleep(max(0.0, next_sample - time.monotonic()))
        except KeyboardInterrupt:
            final_reason = "monitor_interrupted"
        except Exception as error:
            final_reason = "monitor_error"
            write_record(
                stream,
                {
                    "schema": SCHEMA,
                    "record_type": "diagnostic",
                    "unix": time.time(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
        finally:
            write_record(
                stream,
                {
                    "schema": SCHEMA,
                    "record_type": "status",
                    "unix": time.time(),
                    "monitor_wall_seconds": time.monotonic() - started,
                    "reason": final_reason,
                    "sample_count": samples,
                    "completed_step": completed_step(training),
                    "run_pid": pid,
                    "expected_module": module,
                    "expected_output": str(output),
                    "final_process": final_process,
                },
            )
    return final_reason


def self_test() -> None:
    vm = parse_vm_stat(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Swapins: 12.\nSwapouts: 34.\n"
    )
    assert vm == {"page_size_bytes": 16384, "swapins_pages": 12, "swapouts_pages": 34}
    swap = parse_swapusage("vm.swapusage: total = 10.00M used = 2.50M free = 7.50M")
    assert swap["used_bytes"] == 2_621_440
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "training.jsonl"
        path.write_bytes(b'{"step": 2}\n{"step": 3}\n{"step":')
        assert completed_step(path) == 3
    launch = {
        "pid": 7,
        "output": "/tmp/run",
        "command": ["python", "-m", DEFAULT_MODULE, "--output", "/tmp/run"],
    }
    assert validate_launch(launch, DEFAULT_MODULE) == (7, Path("/tmp/run").resolve())
    assert process_matches(
        {"command": f"python -m {DEFAULT_MODULE} --output /tmp/run"},
        DEFAULT_MODULE,
        Path("/tmp/run"),
    )
    assert next_deadline(10.0, 10.0, 12.0) == 20.0
    assert next_deadline(10.0, 10.0, 45.0) == 55.0
    print(json.dumps({"self_test": "passed", "model_imported": False, "gpu_used": False}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, default=DEFAULT_LAUNCH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--module", default=DEFAULT_MODULE)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if monitor(args.launch, args.output, args.interval, args.module) == "monitor_error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
