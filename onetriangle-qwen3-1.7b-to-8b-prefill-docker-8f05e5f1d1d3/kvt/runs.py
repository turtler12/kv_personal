"""Run-output directory management."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic

RUN_ROOT = Path(os.environ.get("KVT_RUN_ROOT", str(Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "runs")))


def new_run_dir(command: str, *, root: Path | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (root or RUN_ROOT) / f"{stamp}-{command}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_result(run_dir: Path, payload: dict[str, Any], *, name: str = "result.json") -> Path:
    return write_json_atomic(run_dir / name, payload)


def write_table(run_dir: Path, text: str, *, name: str = "table.txt") -> Path:
    path = run_dir / name
    path.write_text(text)
    return path
