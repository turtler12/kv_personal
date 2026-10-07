"""Metadata-only SSH transport for the one-shot direct-map source collector."""

from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parent
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1"
)
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"


def _remote_python(
    worker: str, script: str, arguments: Sequence[str], *, timeout: int
) -> subprocess.CompletedProcess[str]:
    if (
        worker != "gh200"
        or timeout != 900
        or len(arguments) != 2
        or arguments[0] != str(REMOTE)
    ):
        raise ValueError("fixed capture collector transport changed")
    command = shlex.join([PYTHON, "-c", script, *arguments])
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "ubuntu@192.222.58.253",
            command,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )


def transport():
    return sys.modules[__name__]
