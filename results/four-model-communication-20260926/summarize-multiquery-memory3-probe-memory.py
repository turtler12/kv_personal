#!/usr/bin/env python3
"""Summarize system paging samples without assigning them to the training process."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any


INPUT_SCHEMA = "mesh-multiquery-memory3-process-monitor/v1"
OUTPUT_SCHEMA = "mesh-multiquery-memory3-memory-summary/v1"
SLEEP_GAP_SECONDS = 30.0
BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE / "multiquery-memory3-probe-v1-memory-samples.jsonl"
DEFAULT_OUTPUT = BASE / "multiquery-memory3-probe-v1-memory-summary.json"


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSONL record at line {number}") from error
        if not isinstance(record, dict) or record.get("schema") != INPUT_SCHEMA:
            raise ValueError(f"unexpected monitor schema at line {number}")
        records.append(record)
    if not records:
        raise ValueError("monitor file has no records")
    return records


def integer(record: dict[str, Any], key: str) -> int:
    value = record.get(key)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"sample has invalid {key}")
    return value


def paging_window(start: dict[str, Any], end: dict[str, Any]) -> dict[str, Any]:
    start_unix, end_unix = float(start["unix"]), float(end["unix"])
    start_wall = float(start["monitor_wall_seconds"])
    end_wall = float(end["monitor_wall_seconds"])
    elapsed = end_wall - start_wall
    if elapsed < 0:
        raise ValueError("monitor wall times are not monotonic")
    start_vm, end_vm = start["vm_stat"], end["vm_stat"]
    start_page = integer(start_vm, "page_size_bytes")
    end_page = integer(end_vm, "page_size_bytes")
    starts = {
        name: integer(start_vm, name) for name in ("swapins_pages", "swapouts_pages")
    }
    ends = {
        name: integer(end_vm, name) for name in ("swapins_pages", "swapouts_pages")
    }
    reset_reasons: list[str] = []
    if start_page != end_page:
        reset_reasons.append("page_size_changed")
    for name in starts:
        if ends[name] < starts[name]:
            reset_reasons.append(f"{name}_decreased")
    start_step = integer(start, "completed_step")
    end_step = integer(end, "completed_step")
    if end_step < start_step:
        reset_reasons.append("completed_step_decreased")
    kind = "counter_reset" if reset_reasons else (
        "sleep_gap" if elapsed > SLEEP_GAP_SECONDS else "contiguous"
    )
    window: dict[str, Any] = {
        "start_unix": start_unix,
        "end_unix": end_unix,
        "start_monitor_wall_seconds": start_wall,
        "end_monitor_wall_seconds": end_wall,
        "elapsed_seconds": elapsed,
        "kind": kind,
        "start_completed_step": start_step,
        "end_completed_step": end_step,
        "completed_updates": max(0, end_step - start_step),
        "counter_reset_reasons": reset_reasons,
    }
    if reset_reasons:
        window["swapins_bytes"] = None
        window["swapouts_bytes"] = None
    else:
        window["swapins_bytes"] = (ends["swapins_pages"] - starts["swapins_pages"]) * end_page
        window["swapouts_bytes"] = (ends["swapouts_pages"] - starts["swapouts_pages"]) * end_page
    return window


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    samples = [record for record in records if record.get("record_type") == "sample"]
    statuses = [record for record in records if record.get("record_type") == "status"]
    if not samples:
        raise ValueError("monitor file has no samples")
    if len(statuses) != 1 or records[-1] is not statuses[0]:
        raise ValueError("monitor file must end in exactly one status record")
    if integer(statuses[0], "sample_count") != len(samples):
        raise ValueError("final status sample count differs from records")
    pids = {integer(sample, "run_pid") for sample in samples}
    if len(pids) != 1:
        raise ValueError("samples do not bind one process PID")
    windows = [paging_window(left, right) for left, right in zip(samples, samples[1:])]

    def total(kind: str, field: str) -> int:
        return sum(int(window[field]) for window in windows if window["kind"] == kind)

    rss_values = [integer(sample["process"], "rss_bytes") for sample in samples]
    swap_values = [integer(sample["swapusage"], "used_bytes") for sample in samples]
    kinds = ("contiguous", "sleep_gap", "counter_reset")
    return {
        "schema": OUTPUT_SCHEMA,
        "source_schema": INPUT_SCHEMA,
        "run_pid": next(iter(pids)),
        "sample_count": len(samples),
        "first_sample_unix": float(samples[0]["unix"]),
        "last_sample_unix": float(samples[-1]["unix"]),
        "first_completed_step": integer(samples[0], "completed_step"),
        "last_completed_step": integer(samples[-1], "completed_step"),
        "final_status": statuses[0],
        "window_counts": {kind: sum(window["kind"] == kind for window in windows) for kind in kinds},
        "contiguous_windows": {
            "swapins_bytes": total("contiguous", "swapins_bytes"),
            "swapouts_bytes": total("contiguous", "swapouts_bytes"),
            "completed_updates": sum(
                int(window["completed_updates"])
                for window in windows
                if window["kind"] == "contiguous"
            ),
        },
        "sleep_gap_windows": {
            "swapins_bytes": total("sleep_gap", "swapins_bytes"),
            "swapouts_bytes": total("sleep_gap", "swapouts_bytes"),
            "completed_updates": sum(
                int(window["completed_updates"])
                for window in windows
                if window["kind"] == "sleep_gap"
            ),
        },
        "largest_sampled_process_rss_bytes": max(rss_values),
        "largest_sampled_system_swap_used_bytes": max(swap_values),
        "paging_windows": windows,
        "measurement_scope": {
            "paging_and_swap": "system_wide_not_process_exclusive",
            "process_rss": "point_samples_not_a_peak_measurement",
            "sleep_gap_threshold_seconds": SLEEP_GAP_SECONDS,
            "counter_reset_windows_excluded_from_byte_totals": True,
        },
        "interpretation_limits": [
            "System paging deltas may include activity from processes other than the bound training PID.",
            "Sampled RSS and swap values are point observations, not measured maxima.",
            "Windows longer than 30 seconds are reported separately because host sleep or sampler delay may span them.",
            "Counter-reset windows have no paging-byte delta and are excluded from totals.",
        ],
        "quality_certified": False,
    }


def write_summary(source: Path, destination: Path) -> None:
    result = summarize(load_records(source))
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


def synthetic_records() -> list[dict[str, Any]]:
    def sample(unix: float, step: int, swapins: int, swapouts: int, rss: int) -> dict[str, Any]:
        return {
            "schema": INPUT_SCHEMA,
            "record_type": "sample",
            "unix": unix,
            "monitor_wall_seconds": unix - 100.0,
            "run_pid": 42,
            "completed_step": step,
            "process": {"rss_bytes": rss},
            "vm_stat": {
                "page_size_bytes": 4096,
                "swapins_pages": swapins,
                "swapouts_pages": swapouts,
            },
            "swapusage": {"used_bytes": swapouts * 4096},
        }

    records = [
        sample(100.0, 1, 10, 20, 1000),
        sample(110.0, 3, 12, 23, 1500),
        sample(150.5, 7, 15, 27, 1200),
        sample(160.5, 8, 1, 2, 900),
    ]
    records.append(
        {
            "schema": INPUT_SCHEMA,
            "record_type": "status",
            "unix": 161.0,
            "reason": "pid_gone",
            "sample_count": 4,
        }
    )
    return records


def self_test() -> None:
    records = synthetic_records()
    result = summarize(records)
    assert result["window_counts"] == {"contiguous": 1, "sleep_gap": 1, "counter_reset": 1}
    assert result["contiguous_windows"] == {
        "swapins_bytes": 8192,
        "swapouts_bytes": 12288,
        "completed_updates": 2,
    }
    assert result["sleep_gap_windows"]["completed_updates"] == 4
    assert result["paging_windows"][2]["swapins_bytes"] is None
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "samples.jsonl"
        output = Path(directory) / "summary.json"
        source.write_text("".join(json.dumps(row) + "\n" for row in records))
        write_summary(source, output)
        assert json.loads(output.read_text())["sample_count"] == 4
    print(json.dumps({"self_test": "passed", "synthetic_input": True, "gpu_used": False}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    write_summary(args.input, args.output)


if __name__ == "__main__":
    main()
