"""MATH-500 scorer (old ``kvt.gen_math500`` score path): the last ``\\boxed{}`` of :meth:`Reply.final` checked against
the reference with ``math_verify`` (``verify(parse("$gold$"), parse("$pred$"))``) in the scorer's own environment
(``kvt/scoring/workers/math_verify_worker.py`` under ``<env>/venv/bin/python``; pinned ``math-verify==0.8.0``).

Kinds: ``looped`` / ``out_of_budget`` (fail, not verified), ``no_answer`` (an unclosed think block under
``score_after_think``: :meth:`Reply.text` is None), ``no_boxed`` (no box in the reply), ``no_key`` (the item has no
reference box: task items whose gold solution has none), ``ok`` (verified; ``verify_err`` recorded). The reference of
an eval item is its answer; of a task-split item the last box of its gold solution (old ``answer_key``).

Documented constants (DECISIONS #33 (d)): :data:`WORKERS` = 48 parallel math_verify processes (old
``gen_math500``); the per-answer 60 s verify timeout lives in the byte-pinned worker (inside the harness lock). The
worker count is recorded on every score row (``detail.workers``): under heavy load a timeout scores as wrong.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row
from kvt.scoring.harness import lock, python_of

NAME = "math500"
VERSION = SCORERS[NAME].version
WORKERS = 48
WORKER = Path(__file__).resolve().parent / "workers" / "math_verify_worker.py"
TASK_SPLITS = ("task_train", "task_val")


def harness_lock(harness: Path | None) -> str:
    if harness is None:
        raise ValueError("math500 needs its scorer environment (kvt.scoring.harness.default_env('math500'))")
    return lock(NAME, harness)


def last_boxed(text: str | None) -> str | None:
    """Content of the LAST ``\\boxed{...}`` / ``\\fbox{...}`` (balanced braces) or ``\\boxed x`` (up to ``$`` / end of
    line) in ``text``; None when there is none (old ``gen_math500.last_boxed``)."""
    if not text:
        return None
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = i + (len("\\boxed") if text.startswith("\\boxed", i) else len("\\fbox"))
    rest = text[j:]
    if rest.startswith(" ") and not rest.lstrip().startswith("{"):  # "\boxed 5"
        out = rest.strip().split("$")[0].split("\n")[0].strip()
        return out or None
    k = j + (len(rest) - len(rest.lstrip()))
    if k >= len(text) or text[k] != "{":
        return None
    depth = 0
    for m in range(k, len(text)):
        depth += {"{": 1, "}": -1}.get(text[m], 0)
        if depth == 0:
            return text[k + 1:m].strip()
    return None


def answer_key(item: BenchItem) -> str | None:
    """The reference an answer is checked against (module doc)."""
    return last_boxed(item.gold) if item.meta.get("split") in TASK_SPLITS else item.gold


def verify_pairs(pairs: Sequence[tuple[str, str]], python: Path, *, workers: int = WORKERS) -> list[dict[str, object]]:
    """[(gold, pred)] -> [{"ok", "err"}] through the math_verify worker in ``python``'s environment."""
    if not pairs:
        return []
    with tempfile.TemporaryDirectory(prefix="mv-") as d:
        inp, out = Path(d) / "in.jsonl", Path(d) / "out.jsonl"
        inp.write_text("".join(json.dumps({"i": i, "gold": g, "pred": p}) + "\n" for i, (g, p) in enumerate(pairs)))
        subprocess.run([str(python), "-I", str(WORKER), str(inp), str(out), "--workers", str(workers)], check=True,
                       cwd=d, env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")})
        res = {r["i"]: r for r in map(json.loads, out.read_text().splitlines())}
    if len(res) != len(pairs):
        raise RuntimeError(f"math_verify worker returned {len(res)} of {len(pairs)} results")
    return [{"ok": bool(res[i]["ok"]), "err": res[i].get("err")} for i in range(len(pairs))]


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          workers: int | None = None) -> Iterator[ScoreRow]:
    lk = harness_lock(harness)
    assert harness is not None
    name = score_file_name(NAME)
    n_workers = workers or WORKERS
    todo: list[tuple[ResultRow, str, str]] = []
    for r in rows:
        key = answer_key(items[r.id])
        kind = gen_outcome(r)
        text = reply.text(r) if kind is None else None
        if kind is None and text is None:
            kind = "no_answer"
        pred = last_boxed(text) if text is not None else None
        base = {"key": key, "pred": pred, "workers": n_workers}
        if kind is not None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk, detail={**base, "kind": kind})
        elif pred is None or key is None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk,
                            detail={**base, "kind": "no_boxed" if pred is None else "no_key"})
        else:
            todo.append((r, key, pred))
    res = verify_pairs([(k, p) for _, k, p in todo], python_of(harness), workers=n_workers)
    for (r, key, pred), v in zip(todo, res, strict=True):
        ok = bool(v["ok"])
        yield score_row(r, name, correct=ok, score=float(ok), harness_lock=lk,
                        detail={"key": key, "pred": pred, "workers": n_workers, "kind": "ok",
                                "verify_err": v["err"]})
