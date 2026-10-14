"""Run one frozen argv after bounded JSON/file prerequisites become ready.

The runner only polls files.  It acquires no GPU locks; a queued command may
invoke ``gpu_job.py`` after all dependencies have succeeded.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence


TIMEOUT_EXIT_CODE = 124
PREREQUISITE_FAILED_EXIT_CODE = 3


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def resolve_values(document: Any, dotted_path: str) -> list[Any]:
    """Resolve dotted object paths with ``*`` over lists or object values."""
    if not dotted_path or any(not part for part in dotted_path.split(".")):
        raise ValueError(f"invalid JSON path: {dotted_path!r}")
    values = [document]
    for part in dotted_path.split("."):
        next_values = []
        for value in values:
            if part == "*":
                if isinstance(value, list):
                    next_values.extend(value)
                elif isinstance(value, Mapping):
                    next_values.extend(value.values())
            elif isinstance(value, Mapping) and part in value:
                next_values.append(value[part])
        values = next_values
    return values


def _validate_spec(spec: Mapping[str, Any]) -> None:
    command = spec.get("command")
    if not isinstance(command, list) or not command or not all(
            isinstance(part, str) and part for part in command):
        raise ValueError("command must be a nonempty string array")
    prerequisites = spec.get("prerequisites")
    if not isinstance(prerequisites, list) or not prerequisites:
        raise ValueError("prerequisites must be a nonempty array")
    for prerequisite in prerequisites:
        if not isinstance(prerequisite, Mapping) or not isinstance(prerequisite.get("path"), str):
            raise ValueError("each prerequisite needs a JSON path")
        expected = prerequisite.get("expected", {})
        failures = prerequisite.get("failure_conditions", [])
        if not isinstance(expected, Mapping) or not expected:
            raise ValueError("each prerequisite needs expected JSON values")
        if not isinstance(failures, list):
            raise ValueError("failure_conditions must be an array")
        for condition in failures:
            if (not isinstance(condition, Mapping)
                    or condition.get("op") not in {"equals", "not_equals"}
                    or not isinstance(condition.get("json_path"), str)
                    or "value" not in condition):
                raise ValueError("invalid failure condition")
    required_files = spec.get("required_files", [])
    if not isinstance(required_files, list) or not all(
            isinstance(path, str) and path for path in required_files):
        raise ValueError("required_files must be a string array")
    if float(spec.get("timeout_seconds", 0)) <= 0:
        raise ValueError("timeout_seconds must be positive")
    if float(spec.get("poll_seconds", 0)) <= 0:
        raise ValueError("poll_seconds must be positive")
    if "cwd" in spec and not isinstance(spec["cwd"], str):
        raise ValueError("cwd must be a string")


def inspect_prerequisites(spec: Mapping[str, Any]) -> dict[str, Any]:
    checks, failed = [], []
    for prerequisite in spec["prerequisites"]:
        path = Path(prerequisite["path"])
        check: dict[str, Any] = {"path": str(path), "exists": path.is_file(),
                                 "ready": False, "expected": []}
        if not path.is_file():
            checks.append(check)
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            check["json_error"] = f"{type(error).__name__}: {error}"
            checks.append(check)
            continue
        for condition in prerequisite.get("failure_conditions", []):
            values = resolve_values(document, condition["json_path"])
            matched = any(
                value == condition["value"] if condition["op"] == "equals"
                else value != condition["value"]
                for value in values
            )
            if matched:
                failure = {"path": str(path), "condition": dict(condition), "values": values}
                failed.append(failure)
                check.setdefault("failures", []).append(failure)
        expected_ready = True
        for json_path, expected_value in prerequisite["expected"].items():
            values = resolve_values(document, str(json_path))
            matched = bool(values) and all(value == expected_value for value in values)
            check["expected"].append(
                {"json_path": json_path, "value": expected_value,
                 "observed": values, "matched": matched})
            expected_ready = expected_ready and matched
        check["ready"] = expected_ready and not check.get("failures")
        checks.append(check)

    files = [{"path": path, "exists": Path(path).is_file()}
             for path in spec.get("required_files", [])]
    return {
        "ready": all(check["ready"] for check in checks)
        and all(item["exists"] for item in files),
        "failed": bool(failed),
        "known_failures": failed,
        "json_prerequisites": checks,
        "required_files": files,
    }


def _run_locked(spec_path: Path, state_path: Path, *,
                clock: Callable[[], float], sleep: Callable[[float], None]) -> int:
    payload = spec_path.read_bytes()
    spec = json.loads(payload)
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a JSON object")
    _validate_spec(spec)
    identity = hashlib.sha256(payload).hexdigest()

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("spec_sha256") != identity:
            raise ValueError("state belongs to a different frozen spec")
        phase = state.get("phase")
        if phase in {"complete", "failed", "timeout"}:
            return int(state["exit_code"])
        if phase in {"launching", "running"}:
            raise RuntimeError("frozen command may already have launched; refusing a second execution")
    else:
        state = {"schema": "paper-replication-run-after.v1", "spec_sha256": identity,
                 "spec_path": str(spec_path.resolve()), "command": list(spec["command"]),
                 "created": clock(), "phase": "waiting", "polls": 0}
        atomic_json(state_path, state)

    deadline = float(state.get("created", clock())) + float(spec["timeout_seconds"])
    while True:
        now = clock()
        inspection = inspect_prerequisites(spec)
        checked_at = clock()
        state.update({"phase": "waiting", "updated": now,
                      "polls": int(state.get("polls", 0)) + 1,
                      "last_inspection": inspection})
        atomic_json(state_path, state)
        if inspection["failed"]:
            state.update({"phase": "failed", "exit_code": PREREQUISITE_FAILED_EXIT_CODE,
                          "finished": now, "reason": "known-prerequisite-failure"})
            atomic_json(state_path, state)
            return PREREQUISITE_FAILED_EXIT_CODE
        if checked_at >= deadline:
            state.update({"phase": "timeout", "exit_code": TIMEOUT_EXIT_CODE,
                          "finished": checked_at, "reason": "dependency-timeout"})
            atomic_json(state_path, state)
            return TIMEOUT_EXIT_CODE
        if inspection["ready"]:
            break
        sleep(min(float(spec["poll_seconds"]), max(0.0, deadline - now)))

    state.update({"phase": "launching", "ready": clock()})
    atomic_json(state_path, state)
    try:
        child = subprocess.Popen(list(spec["command"]), cwd=spec.get("cwd"))
    except OSError as error:
        state.update({"phase": "failed", "exit_code": 127, "finished": clock(),
                      "reason": "command-launch-error",
                      "error": f"{type(error).__name__}: {error}"})
        atomic_json(state_path, state)
        return 127
    state.update({"phase": "running", "pid": child.pid, "started": clock()})
    atomic_json(state_path, state)
    exit_code = child.wait()
    state.update({"phase": "complete" if exit_code == 0 else "failed",
                  "exit_code": exit_code, "finished": clock(),
                  "reason": "command-exited"})
    atomic_json(state_path, state)
    return exit_code


def run(spec_path: Path, state_path: Path, *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep) -> int:
    """Hold a sibling advisory lock for inspection, waiting, and execution."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"another run_after process holds {lock_path}; refusing concurrent launch"
            ) from None
        try:
            return _run_locked(spec_path, state_path, clock=clock, sleep=sleep)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    raise SystemExit(run(args.spec, args.state))


if __name__ == "__main__":
    main()
