"""MATH-500 scorer: the last ``\\boxed{}`` of the reply checked against the reference with ``math_verify``.

Verification runs in the scorer's own pinned environment (``kvt/scoring/workers/math_verify_worker.py``); looped /
out-of-budget / unboxed replies score as wrong without verification. ``timeout_s`` must equal the worker's pinned value.
:func:`score_lenient` writes the separate format-lenient side score (an unboxed final answer is verified too).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import LENIENT, SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row
from kvt.scoring.harness import check_pinned, lock, python_of

NAME = "math500"
VERSION = SCORERS[NAME].version
WORKER = Path(__file__).resolve().parent / "workers" / "math_verify_worker.py"
TASK_SPLITS = ("task_train", "task_val")


def harness_lock(harness: Path | None) -> str:
    if harness is None:
        raise ValueError("math500 needs its scorer environment (kvt.scoring.harness.default_env('math500'))")
    return lock(NAME, harness)


def last_boxed(text: str | None) -> str | None:
    """Content of the LAST ``\\boxed{...}`` / ``\\fbox{...}`` or ``\\boxed x`` in ``text``; None when there is none."""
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
    """The reference: the answer of an eval item, the last box of a task item's gold solution."""
    return last_boxed(item.gold) if item.meta.get("split") in TASK_SPLITS else item.gold


def verify_pairs(pairs: Sequence[tuple[str, str]], python: Path, *, workers: int) -> list[dict[str, object]]:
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


_MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
_NUM = re.compile(r"\\[dt]?frac\{[^{}]+\}\{[^{}]+\}|-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_PHRASES = ("answer is", "therefore")


def lenient_answer(text: str | None) -> tuple[str | None, str]:
    """(answer, source): the last box; else the math span / number ending last in the last 2 non-empty lines; else
    the text after the last "answer is" (else "Therefore")."""
    if not text:
        return None, "none"
    if (b := last_boxed(text)) is not None:
        return b, "boxed"
    starts, pos = [], 0
    for ln in text.splitlines(keepends=True):
        if ln.strip():
            starts.append(pos)
        pos += len(ln)
    start = starts[-2:][0] if starts else len(text)
    found = [(m.end(), next(g for g in m.groups() if g is not None).rsplit("=", 1)[-1].strip(), "math")
             for m in _MATH.finditer(text) if m.end() > start]
    masked = _MATH.sub(lambda m: " " * len(m.group()), text)       # numbers outside math spans, same offsets
    found += [(m.end(), m.group().replace(",", ""), "number") for m in _NUM.finditer(masked, start)]
    if found:
        _, ans, source = max(found)
        return ans or None, source
    for kw in _PHRASES:
        if ms := re.findall(rf"{kw}[:,]?\s*(.+?)(?:\.\s|\.?$)", text, flags=re.I | re.M):
            return ms[-1].strip() or None, "phrase"
    return None, "none"


def _score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
           workers: int, timeout_s: int, name: str, lenient: bool) -> Iterator[ScoreRow]:
    lk = harness_lock(harness)
    assert harness is not None
    check_pinned(WORKER, "OUTER_TIMEOUT_S", timeout_s)
    todo: list[tuple[ResultRow, str, str, dict[str, object]]] = []
    no_pred = "no_pred" if lenient else "no_boxed"
    for r in rows:
        key = answer_key(items[r.id])
        kind = gen_outcome(r)
        text = reply.text(r) if kind is None else None
        if kind is None and text is None:
            kind = "no_answer"
        extra: dict[str, object] = {}
        if lenient:
            pred, source = lenient_answer(text) if text is not None else (None, "none")
            extra = {"source": source}
        else:
            pred = last_boxed(text) if text is not None else None
        base = {"key": key, "pred": pred, **extra}
        if kind is not None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk, detail={**base, "kind": kind})
        elif pred is None or key is None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk,
                            detail={**base, "kind": no_pred if pred is None else "no_key"})
        else:
            todo.append((r, key, pred, extra))
    res = verify_pairs([(k, p) for _, k, p, _ in todo], python_of(harness), workers=workers)
    for (r, key, pred, extra), v in zip(todo, res, strict=True):
        ok = bool(v["ok"])
        yield score_row(r, name, correct=ok, score=float(ok), harness_lock=lk,
                        detail={"key": key, "pred": pred, **extra, "kind": "ok", "verify_err": v["err"]})


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          workers: int, timeout_s: int) -> Iterator[ScoreRow]:
    return _score(rows, items, harness=harness, reply=reply, workers=workers, timeout_s=timeout_s,
                  name=score_file_name(NAME), lenient=False)


def score_lenient(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
                  workers: int, timeout_s: int) -> Iterator[ScoreRow]:
    """:func:`score` with :func:`lenient_answer` for the prediction, rows named ``LENIENT[NAME]``."""
    return _score(rows, items, harness=harness, reply=reply, workers=workers, timeout_s=timeout_s,
                  name=LENIENT[NAME], lenient=True)
