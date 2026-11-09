"""Execute one untrusted HumanEval/MBPP candidate with local resource and network restrictions."""

from __future__ import annotations

import json
import os
import resource
import socket
import subprocess
import sys
import traceback
from pathlib import Path

CPU_SECONDS = 2
MEMORY_BYTES = 512 * 1024 * 1024
FILE_BYTES = 1024 * 1024


def _deny_network(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
    raise PermissionError("network disabled by kvt code benchmark sandbox")


def _limit(kind: int, value: int) -> None:
    """Lower a resource limit without exceeding a platform/container's existing hard limit."""
    _soft, hard = resource.getrlimit(kind)
    bounded = value if hard == resource.RLIM_INFINITY else min(value, hard)
    try:
        resource.setrlimit(kind, (bounded, bounded))
    except (OSError, ValueError):
        pass  # Some macOS limits report values but reject setrlimit; wall timeout still applies.


def main(inp: Path, out: Path) -> None:
    _limit(resource.RLIMIT_CPU, CPU_SECONDS)
    _limit(resource.RLIMIT_AS, MEMORY_BYTES)
    _limit(resource.RLIMIT_FSIZE, FILE_BYTES)
    _limit(resource.RLIMIT_NOFILE, 32)
    if hasattr(resource, "RLIMIT_NPROC"):
        _limit(resource.RLIMIT_NPROC, 1)
    socket.socket = _deny_network  # type: ignore[assignment]
    socket.create_connection = _deny_network  # type: ignore[assignment]
    subprocess.Popen = _deny_network  # type: ignore[assignment]
    subprocess.run = _deny_network  # type: ignore[assignment]
    os.system = _deny_network  # type: ignore[assignment]
    job = json.loads(inp.read_text())
    payload, ns = job["payload"], {"__name__": "__main__"}
    try:
        exec(compile(job["program"], "<candidate>", "exec"), ns, ns)
        if payload["kind"] == "humaneval":
            exec(compile(payload["test"], "<tests>", "exec"), ns, ns)
            ns["check"](ns[payload["entry_point"]])
        else:
            tests = "\n".join([*payload["test_imports"], *payload["test_list"]])
            exec(compile(tests, "<tests>", "exec"), ns, ns)
        result = {"status": "pass", "detail": ""}
    except BaseException as exc:  # untrusted code can raise anything
        result = {"status": "fail", "detail": "".join(traceback.format_exception_only(type(exc), exc)).strip()}
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
