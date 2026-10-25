"""DevEval scorer (old ``kvt.gen_deveval`` score path, plotted as ``deveval-score-v2-clean``): the function body is
extracted from the reply (:meth:`Reply.text`) and run through DevEval's own ``pass_k.py`` in the harness environment
(``<env>/harness``: Source_Code, data.jsonl, nltk_data, constraints.txt; ``<env>/venv``: Python 3.9 with DevEval's
pins). pass@1 = the harness result ``Pass``.

Kinds: ``looped`` / ``out_of_budget`` (fail, not run), ``unparseable`` (no answer: an unclosed think block under
``score_after_think``, or code that does not parse as a body), ``empty_body`` (only pass / ... / docstrings), ``ok``
(the longest fenced block) and ``no_block`` (no fence: the whole reply is the code; still run). Harness runs: one
repository's items run sequentially (the harness swaps each completion into the repository file and restores it), up
to ``workers`` repositories in parallel, biggest first; completions that time out are re-run once afterwards with
``retry_workers`` repositories in parallel (less CPU contention), as the old scorer did. One harness job per harness
copy at a time (an fcntl lock in it): ``copies`` copies (``env/harness``, ``env/harness_1`` ..., made on first use) let
that many arms score in parallel; swapped files left by a crashed run are restored before and after. Score rows are
yielded per repository as its run finishes (kill-safe; ``pass_k.py`` resumes from its per-tag log, deleted once the
repository's rows are yielded).

Settings (``[scorers.deveval]``, recorded in the score header): ``workers`` repositories in parallel, ``retry_workers``
for the one TimeOut re-run (old ``gen_deveval`` 16 / 8; CPU load can still turn a pass into a TimeOut), ``copies``
harness copies. Constant: :data:`UNPINNED_EGG_REPOS` = the repositories installed without the dependency time pin. The
harness lock covers the time-pin file, this list and the interpreter version (``kvt.scoring.harness``), so an
environment built differently never mixes into a score file.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import textwrap
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row
from kvt.scoring.harness import lock, python_of

NAME = "deveval"
VERSION = SCORERS[NAME].version
# Repositories whose eggs are fetched WITHOUT the time pin (chosen once on the 2026-10-15 gold check: with the pin
# their own requirement ranges resolve to versions without py3.9 wheels / with conflicts; unpinned, references pass).
UNPINNED_EGG_REPOS = frozenset({
    "Communications/zulip-term", "Database/arctic-latest", "Scientific-Engineering/bentoml",
    "Scientific-Engineering/datasets", "Software-Development/pandas-profiling", "Software-Development/ydata-profiling",
    "Utilities/sacred", "Text-Processing/pycorrector", "Security/threatingestor"})


def harness_lock(harness: Path | None) -> str:
    if harness is None:
        raise ValueError("deveval needs its scorer environment (kvt.scoring.harness.default_env('deveval'))")
    return lock(NAME, harness)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------- extraction
FENCE_RE = re.compile(r"```[ \t]*(?:python3|python|py)?[ \t]*\n(.*?)```", flags=re.S | re.I)
_EMPTY_STMT = (ast.Pass,)


def _is_doc(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
        and isinstance(node.value.value, str)


def _trivial(stmts: list[ast.stmt]) -> bool:
    """Only pass / ... / docstrings: an empty body."""
    return all(isinstance(s, _EMPTY_STMT) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                              and (s.value.value is Ellipsis or isinstance(s.value.value, str)))
               for s in stmts)


def _parse_body(body: str) -> list[ast.stmt] | None:
    """Statements of a function body (any indentation), or None when it does not parse inside a def."""
    try:
        tree = ast.parse("def _kvt_body_():\n" + textwrap.indent(textwrap.dedent(body), "    "))
    except SyntaxError:
        return None
    return tree.body[0].body  # type: ignore[attr-defined]


def extract_body(text: str, name: str) -> tuple[str, str]:
    """(kind, body) of a reply: code = the LONGEST fenced block, else the whole reply (``no_block``); if the code
    defines ``name``, its body without the docstring, else the code is taken to be the body (old
    ``gen_deveval.extract_body``, unchanged)."""
    blocks = FENCE_RE.findall(text)
    code = max(blocks, key=len) if blocks else text.strip("\n")
    kind = "ok" if blocks else "no_block"
    if not code.strip():
        return "empty_body", "    pass\n"
    src = textwrap.dedent(code)
    body = src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    if tree is not None:
        lines = src.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                stmts = list(node.body)
                if len(stmts) > 1 and _is_doc(stmts[0]):
                    stmts = stmts[1:]
                if _trivial(stmts):
                    return "empty_body", "    pass\n"
                first = stmts[0]
                if first.lineno == node.lineno:  # one-line def: `def f(x): return x`
                    seg = lines[first.lineno - 1][first.col_offset:]
                    body = "    " + seg + "".join(lines[first.lineno:node.end_lineno])
                else:
                    body = "".join(lines[first.lineno - 1:node.end_lineno])
                break
    stmts_b = _parse_body(body)
    if stmts_b is None:
        return ("no_block" if kind == "no_block" else "unparseable"), body
    if _trivial(stmts_b):
        return "empty_body", "    pass\n"
    return kind, body


# ------------------------------------------------------------------------------------------------- harness
class HarnessLock:
    """One harness job per harness copy at a time: an fcntl lock in the copy's dir (local disk)."""

    def __init__(self, h: Path, *, wait: bool = True) -> None:
        self.path = h / ".kvt_harness.lock"
        self.wait = wait
        self.f: Any = None

    def __enter__(self) -> HarnessLock:
        self.f = open(self.path, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX if self.wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise
        self.f.seek(0)
        self.f.truncate()
        self.f.write(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.f.flush()
        return self

    def __exit__(self, *exc: object) -> None:
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def data_rows(h: Path) -> dict[str, dict[str, Any]]:
    """namespace -> DevEval data row (``project_path``, ``completion_path``, ...) of the harness's data.jsonl."""
    rows = [json.loads(ln) for ln in (h / "data.jsonl").read_text().splitlines() if ln.strip()]
    return {r["namespace"]: r for r in rows}


def harness_copy(env: Path, k: int) -> Path:
    """Harness copy ``k``: ``env/harness`` (0, the built one), else ``env/harness_<k>``."""
    return env / "harness" if k == 0 else env / f"harness_{k}"


def _make_copy(env: Path, k: int) -> Path:
    """Copy ``k`` of the harness (once; swapped files a running job left in the source are restored before use)."""
    dst = harness_copy(env, k)
    if dst.exists():
        return dst
    tmp = env / f".harness_{k}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.copytree(env / "harness", tmp, symlinks=True, ignore=shutil.ignore_patterns(".kvt_harness.lock"))
    except shutil.Error:          # files a running job created / removed meanwhile (restore_source fixes swaps)
        pass
    try:
        tmp.rename(dst)
    except OSError:               # another process made it first
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


def acquire(env: Path, copies: int) -> tuple[HarnessLock, int]:
    """The lock of the first free harness copy (made on first use), else wait for copy ``pid % copies``."""
    for k in range(max(1, copies)):
        lk = HarnessLock(_make_copy(env, k) if k else harness_copy(env, 0), wait=False)
        try:
            lk.__enter__()
        except BlockingIOError:
            continue
        return lk, k
    k = os.getpid() % max(1, copies)
    lk = HarnessLock(harness_copy(env, k))
    lk.__enter__()
    return lk, k


def _tmpdir(env: Path, repo: str | None, k: int = 0) -> Path:
    d = (env / "tmp" if k == 0 else env / "tmp" / f"copy{k}") / (_sha(repo)[:12] if repo else "_norepo")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _clear_tmp(env: Path, repo: str | None, k: int = 0) -> None:
    for p in _tmpdir(env, repo, k).iterdir():
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() and not p.is_symlink() else p.unlink(missing_ok=True)


def _sub_env(env: Path, repo: str | None = None, k: int = 0) -> dict[str, str]:
    """Environment of a harness subprocess: the harness venv first on PATH, the harness's LOCAL constraints file as
    PIP_CONSTRAINT (except the unpinned repositories), nltk data, a per-repository TMPDIR emptied after each job."""
    h, venv = env / "harness", env / "venv"
    local = h / "constraints.txt"
    pin = local.exists() and repo not in UNPINNED_EGG_REPOS
    return {"PATH": f"{venv / 'bin'}:/usr/local/bin:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/root"),
            "NLTK_DATA": str(h / "nltk_data"), "LANG": "C.UTF-8", "PIP_NO_INPUT": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1", **({"PIP_CONSTRAINT": str(local)} if pin else {}),
            "TMPDIR": str(_tmpdir(env, repo, k))}


def restore_source(env: Path, k: int = 0) -> int:
    """DevEval's check_source_code.py on copy ``k``: moves back every tmp_* file a crashed run left swapped; returns
    how many."""
    h = harness_copy(env, k)
    p = subprocess.run([str(python_of(env)), "check_source_code.py", str(h / "Source_Code")], cwd=h,
                       env=_sub_env(env, None, k), capture_output=True, text=True, check=True)
    return p.stdout.count("---------------------")


def check_harness(env: Path) -> None:
    h = env / "harness"
    for p in (h / "pass_k.py", h / "check_source_code.py", h / "data.jsonl", h / "Source_Code", python_of(env)):
        if not p.exists():
            raise FileNotFoundError(f"DevEval harness incomplete: {p} missing (kvt.scoring.harness.ensure('deveval'))")


def _work(env: Path, k: int) -> Path:
    return env / "work" / ("score" if k == 0 else f"score_{k}")


def run_pass_k(env: Path, tag: str, comps: list[dict[str, str]], repo: str | None = None, k: int = 0
               ) -> dict[str, str]:
    """DevEval's pass_k.py on harness copy ``k`` on ``comps`` ([{namespace, completion}], ONE repository; sequential,
    files swapped in place and restored). Resumes from an existing log of the same tag. Returns namespace -> Pass /
    Error / OOM / TimeOut."""
    if not comps:
        return {}
    h, work = harness_copy(env, k), _work(env, k)
    work.mkdir(parents=True, exist_ok=True)
    out, log = work / f"completion_{tag}.jsonl", work / f"test_output_{tag}.jsonl"
    out.write_text("".join(json.dumps({"namespace": c["namespace"], "completion": c["completion"]}) + "\n"
                           for c in comps))
    cmd = [str(python_of(env)), "pass_k.py", "--output_file", str(out), "--log_file", str(log),
           "--source_code_root", str(h / "Source_Code"), "--data_file", str(h / "data.jsonl"), "--n", "1", "--k", "1"]
    budget = 600 + 180 * len(comps)  # DevEval's own limit is 60 s per item; this only guards a hung harness
    try:
        p = subprocess.run(cmd, cwd=h, env=_sub_env(env, repo, k), check=False, capture_output=True, text=True,
                           timeout=budget)
        if p.returncode != 0:
            (work / f"stderr_{tag}.txt").write_text(p.stderr[-20000:])
    except subprocess.TimeoutExpired:
        (work / f"stderr_{tag}.txt").write_text(f"pass_k.py exceeded {budget} s")
    _clear_tmp(env, repo, k)
    res: dict[str, str] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                res[r["namespace"]] = r.get("Result") or r.get("result") or "Error"
    return res


def _tag(prefix: str, repo: str, comps: list[dict[str, str]]) -> str:
    """pass_k work tag (run_pass_k resumes from an existing log of the same tag): scorer version + repository +
    completions, so a resume never crosses scorer versions or completions."""
    return f"{prefix}_{_sha(score_file_name(NAME) + '|' + repo)[:12]}_{_sha(json.dumps(comps, sort_keys=True))[:10]}"


def _drop_tag(env: Path, k: int, tag: str) -> None:
    """Delete a tag's completion / log files once its rows are yielded (the score file holds them)."""
    for f in (f"completion_{tag}.jsonl", f"test_output_{tag}.jsonl"):
        (_work(env, k) / f).unlink(missing_ok=True)


def run_repos(env: Path, jobs: Mapping[str, tuple[str, list[dict[str, str]]]], workers: int, k: int = 0
              ) -> Iterator[tuple[str, dict[str, str]]]:
    """``jobs``: repository -> (tag, completions). Repositories in parallel (biggest first) on harness copy ``k``;
    yields (repository, namespace -> result) as each finishes."""
    order = sorted(jobs, key=lambda r: -len(jobs[r][1]))
    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = {ex.submit(run_pass_k, env, jobs[r][0], jobs[r][1], r, k): r for r in order}
        for fut in as_completed(futs):
            yield futs[fut], fut.result()


# ------------------------------------------------------------------------------------------------- scoring
@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          workers: int, retry_workers: int, copies: int) -> Iterator[ScoreRow]:
    lk = harness_lock(harness)
    assert harness is not None
    env = Path(harness)
    name = score_file_name(NAME)
    meta = data_rows(env / "harness")
    by_repo: dict[str, list[tuple[ResultRow, str, str]]] = defaultdict(list)   # repo -> (row, kind, body)
    for r in rows:
        if r.id not in meta:
            raise KeyError(f"{r.id!r} is not a DevEval namespace of the harness")
        repo = str(meta[r.id]["project_path"])
        base = {"repo": repo, "result": None}
        kind = gen_outcome(r)
        if kind is not None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk, detail={**base, "kind": kind})
            continue
        text = reply.text(r)
        if text is None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk,
                            detail={**base, "kind": "unparseable", "think_closed": False})
            continue
        kind2, body = extract_body(text, r.id.split(".")[-1])
        if kind2 in ("unparseable", "empty_body"):
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk, detail={**base, "kind": kind2})
            continue
        by_repo[repo].append((r, kind2, body))
    if not by_repo:
        return
    check_harness(env)
    jobs: dict[str, tuple[str, list[dict[str, str]]]] = {}
    for repo, xs in by_repo.items():
        comps = [{"namespace": r.id, "completion": body} for r, _k, body in xs]
        jobs[repo] = (_tag("score", repo, comps), comps)
    again: dict[str, list[tuple[ResultRow, str, str]]] = defaultdict(list)
    held, k = acquire(env, copies)
    try:
        restore_source(env, k)
        for repo, res in run_repos(env, jobs, workers, k):
            for r, kind, body in by_repo[repo]:
                result = res.get(r.id)
                if result is None:
                    raise RuntimeError(f"deveval: no harness result for {r.id} ({jobs[repo][0]}); see "
                                       f"{_work(env, k)}/stderr_{jobs[repo][0]}.txt")
                if result == "TimeOut":
                    again[repo].append((r, kind, body))
                    continue
                yield score_row(r, name, correct=result == "Pass", score=float(result == "Pass"), harness_lock=lk,
                                detail={"repo": repo, "kind": kind, "result": result, "timeout_retried": False})
            _drop_tag(env, k, jobs[repo][0])
        if again:
            rjobs = {}
            for repo, xs in again.items():
                comps = [{"namespace": r.id, "completion": body} for r, _k, body in xs]
                rjobs[repo] = (_tag("scoreretry", jobs[repo][0], comps), comps)
            for repo, res in run_repos(env, rjobs, retry_workers, k):
                for r, kind, _body in again[repo]:
                    result = res.get(r.id, "TimeOut")
                    yield score_row(r, name, correct=result == "Pass", score=float(result == "Pass"),
                                    harness_lock=lk, detail={"repo": repo, "kind": kind, "result": result,
                                                             "timeout_retried": True})
                _drop_tag(env, k, rjobs[repo][0])
        restore_source(env, k)
    finally:
        held.__exit__()
