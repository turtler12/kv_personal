"""Shared, process-isolated pass@1 execution for HumanEval and MBPP."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

WORKER = Path(__file__).resolve().parent / "workers" / "codegen_worker.py"
FENCE_RE = re.compile(r"```[ \t]*(?:python3|python|py)?[ \t]*\n(.*?)```", re.I | re.S)


def code_of(text: str) -> str:
    """Use the longest Python fence, or the complete reply when no fence is present."""
    blocks = FENCE_RE.findall(text)
    return (max(blocks, key=len) if blocks else text).strip()


def program_of(text: str, payload: Mapping[str, object]) -> str:
    code = code_of(text)
    if payload["kind"] == "humaneval":
        entry = str(payload["entry_point"])
        if re.search(rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(entry)}\s*\(", code):
            return code
        return str(payload["prompt"]) + code
    return code


def run_program(program: str, payload: Mapping[str, object], *, timeout_s: float) -> tuple[str, str]:
    """Execute one candidate in a fresh isolated interpreter with a hard wall timeout."""
    job = {"program": program, "payload": dict(payload)}
    with tempfile.TemporaryDirectory(prefix="kvt-codegen-") as td:
        root = Path(td)
        inp, out = root / "in.json", root / "out.json"
        inp.write_text(json.dumps(job))
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(root), "TMPDIR": str(root),
               "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "none", "ROCR_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        try:
            subprocess.run([sys.executable, "-I", str(WORKER), str(inp), str(out)], cwd=root, env=env,
                           timeout=timeout_s, check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, start_new_session=True)
        except subprocess.TimeoutExpired:
            return "timeout", "wall timeout"
        if not out.exists():
            return "error", "worker exited without a result"
        result = json.loads(out.read_text())
        return str(result["status"]), str(result.get("detail", ""))[:300]


def score_code(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, reply: Reply, scorer: str,
               timeout_s: float, **_: object) -> Iterator[ScoreRow]:
    name = score_file_name(scorer)
    for row in rows:
        if row.id not in items:
            raise KeyError(f"{row.id}: not a {scorer} item of this eval")
        kind = gen_outcome(row)
        if kind is not None:
            yield score_row(row, name, correct=False, score=0.0, harness_lock=None,
                            detail={"kind": kind, "status": None})
            continue
        text = reply.text(row)
        if text is None or not code_of(text):
            yield score_row(row, name, correct=False, score=0.0, harness_lock=None,
                            detail={"kind": "no_code", "status": "no_code"})
            continue
        payload = json.loads(items[row.id].gold)
        status, detail = run_program(program_of(text, payload), payload, timeout_s=timeout_s)
        passed = status == "pass"
        yield score_row(row, name, correct=passed, score=float(passed), harness_lock=None,
                        detail={"kind": "ok", "status": status, "details": detail})
