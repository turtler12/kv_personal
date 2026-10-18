"""BigCodeBench ("complete" prompts), thinking OFF -- 1015 fine-tune vs transfer, builder 2.

Data: HF ``bigcode/bigcodebench`` @ b74c0d0bf70d, ``data/v0.1.4-00000-of-00001.parquet`` (1,140 tasks; task_id,
complete_prompt, code_prompt, canonical_solution, test, entry_point, libs), fetched once via
``kvt.reason_benches._hf_file``. Harness: GitHub ``bigcode-project/bigcodebench`` @ :data:`HARNESS_COMMIT` (its
``Requirements/requirements-eval.txt`` + the ``bigcodebench`` package, installed ``--no-deps``) in a SEPARATE Python
3.10 venv on local disk (``tools/bcb_harness.sh`` -> /root/bcb/venv); tests run there through ``tools/bcb_worker.py``
with the benchmark's own ``sanitize`` + ``untrusted_check`` (its defaults: 30 GB address-space / data limits, 10 MB
stack, 240 s per task, calibrated = ``code_prompt + "\\n    pass\\n" + solution``).

Item (``kvt.reason`` format, thinking OFF):
  context  = "```python\\n<complete_prompt: imports + signature + docstring>\\n```"   (A prefills it)
  question = :data:`QUESTION` (the official chat instruction, pointing at the prompt above)   (B, native)
  answer   = eval: None (scored by the tests); task train/val: the gold text (:func:`gold_text`).

Gold check (``gold``; computed ONCE, frozen as ``$HF_HOME/kvt-raw/bcb/bcb_scorable.json``): every task's reference
(``complete_prompt + "\\n" + canonical_solution``, the benchmark's own ground-truth program) through ``untrusted_check``
3 times (run 1 at ``--workers``, runs 2-3 at a third of that); scorable = ``pass`` in all 3 (flaky / environment-
dependent tasks are dropped from eval AND training; counts reported).

Library-disjoint split (``splits``; :func:`task_groups`, :func:`assign_splits`): library counts over the 1,140
tasks; CORE = non-stdlib libraries used by >= 20% of tasks (pandas 37%, numpy 29%, matplotlib 27%), treated as shared
background like the stdlib. GROUP = the task's rarest non-stdlib, non-core library (ties by name); tasks with none ->
``core:<rarest stdlib module>`` / ``std:<rarest stdlib module>``. Why not union-find over shared non-stdlib
libraries: it puts 800 of the 1,140 tasks in one component (375 even with the three core libraries excluded), so no
~500-task eval could be disjoint from training; and the plain rarest-library rule leaves 3 groups (matplotlib 152,
sklearn 126, numpy 104 = tasks that use only the core stack) that would dominate any eval's cluster bootstrap. Split:
groups with > 60 tasks always -> train; the others in sha256("bcb-v1\\0" + group) order: eval takes a group while it
has < 500 tasks and the group keeps it <= 520; then val likewise (60 / 75); the rest = train (kvt.taskdata.seeded_order).
No group is in two splits, so no eval task's specific (non-core) library is a training task's group library. Eval items
in sha256("bcb-v1\\0" + task_id) order (any prefix is a uniform sample); clusters (``meta["document"]``) = the group.

Scores: one ``_scores/<result>.scores.jsonl`` per result file (rows keyed by id + sha256 of the generated text);
kinds ``ok`` (tested: status pass / fail / timeout) / ``no_code`` (sanitize found nothing) / ``looped`` /
``out_of_budget``; only ``pass`` passes. Analyzer API :func:`arm_scores` (shape of kvt.gen_deveval.arm_scores).
Bench ``bcb_think`` (same items, thinking on; header settings.bench): only the text after </think> is scored; thinking
never closed -> ``no_code`` (not run). Plug-in alias ``kvt.gen_bcb_think``.

    python -m kvt.gen_bcb fetch
    python -m kvt.gen_bcb groups                 # group table (no harness)
    python -m kvt.gen_bcb gold [--workers 48]    # -> bcb_scorable.json (frozen)
    python -m kvt.gen_bcb splits                 # eval file + task file
    python -m kvt.gen_bcb gold-targets [--workers 48]   # gold texts of train + val through the scorer path
    python -m kvt.gen_bcb score <result.jsonl ...> [--workers 48]
    python -m kvt.gen_bcb stats
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_REPO, DATA_REV = "bigcode/bigcodebench", "b74c0d0bf70d2c0bc459be537895cca163007f1a"
DATA_FILE = "data/v0.1.4-00000-of-00001.parquet"
DATA_SHA256 = ""  # filled from the first fetch (2026-10-16); a mismatch raises
HARNESS_COMMIT = "09dd993f46c3fbf3a799465bb96d524edcb0b199"
N_TASKS = 1140
QUESTION = "Please provide a self-contained Python script that solves the problem above in a markdown code block."
SALT = "bcb-v1"
VERSION = "v1"
EVAL_TARGET, EVAL_MAX = 500, 520
VAL_TARGET, VAL_MAX = 60, 75
GOLD_RUNS = 3
MAX_PREFILL_TOKENS = 28_000
MAX_NEW = 4096          # first-pass budget: the 2026-10-16 re-pilot budget (coordinator: "allow more budget")
RETRY_MAX_NEW = 16384   # out-of-budget items once more at min(this, 32,768 - prompt)
SCORER_VERSION = os.environ.get("KVT_BCB_SCORER_VERSION", "bcb-score-v1")
BCB_ROOT = Path(os.environ.get("KVT_BCB_ROOT", "/root/bcb"))
BCB_PYTHON = Path(os.environ.get("KVT_BCB_PYTHON", str(BCB_ROOT / "venv" / "bin" / "python")))
WORKER = Path(__file__).resolve().parents[1] / "tools" / "bcb_worker.py"
# modules of the Python 3.10 standard library missing from 3.12's sys.stdlib_module_names (removed in 3.12)
_REMOVED_STDLIB = frozenset({"asynchat", "asyncore", "distutils", "imp", "smtpd"})


def stdlib() -> frozenset[str]:
    return frozenset(sys.stdlib_module_names) | _REMOVED_STDLIB


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def order_key(key: str) -> str:
    return hashlib.sha256(f"{SALT}\0{key}".encode()).hexdigest()


def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "bcb"


def scorable_path() -> Path:
    return raw_dir() / "bcb_scorable.json"


def eval_path() -> Path:
    return raw_dir() / f"bcb-eval-{VERSION}.json"


def data_file() -> Path:
    from .reason_benches import _hf_file

    p = _hf_file(DATA_REPO, DATA_REV, DATA_FILE)
    if DATA_SHA256:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != DATA_SHA256:
            raise RuntimeError(f"{p}: sha256 {h} differs from the pin {DATA_SHA256}")
    return p


@lru_cache(maxsize=1)
def rows() -> tuple[dict, ...]:
    import pyarrow.parquet as pq

    out = []
    for r in pq.read_table(data_file()).to_pylist():
        libs = r["libs"]
        r = dict(r)
        r["libs"] = sorted(set(ast.literal_eval(libs) if isinstance(libs, str) else libs))
        out.append(r)
    if len(out) != N_TASKS or len({r["task_id"] for r in out}) != N_TASKS:
        raise RuntimeError(f"bigcodebench: {len(out)} tasks, expected {N_TASKS} unique")
    return tuple(out)


def by_id() -> dict[str, dict]:
    return {r["task_id"]: r for r in rows()}


CORE_FRAC = 0.20   # a non-stdlib library used by >= 20% of the 1,140 tasks is "core" background (pandas, numpy, matplotlib)
BIG_GROUP = 60     # a group with more tasks than this always goes to train (keeps the eval's clusters small)


def task_groups(task_libs: dict[str, list[str]], std: frozenset[str] | None = None) -> dict[str, str]:
    """(pure) task -> group. Library counts over ALL tasks; CORE = non-stdlib libraries used by >= CORE_FRAC of them
    (background, like the stdlib: they link nearly every task). Group = the task's rarest non-stdlib, non-core library
    (ties by name); a task with none -> "core:<rarest stdlib module>" if it uses a core library, else
    "std:<rarest stdlib module>" ("core:<rarest core library>" / "_none" when it imports no stdlib module)."""
    std = stdlib() if std is None else std
    cnt = Counter(lib for libs in task_libs.values() for lib in set(libs))
    n = len(task_libs)
    core = {x for x, c in cnt.items() if x not in std and c >= CORE_FRAC * n}
    rare = lambda xs: min(xs, key=lambda x: (cnt[x], x))  # noqa: E731
    out = {}
    for t, libs in task_libs.items():
        ns = [x for x in libs if x not in std and x not in core]
        if ns:
            out[t] = rare(ns)
            continue
        st = [x for x in libs if x in std]
        cr = [x for x in libs if x in core]
        out[t] = (("core:" if cr else "std:") + rare(st)) if st else ("core:" + rare(cr) if cr else "_none")
    return out


def assign_splits(groups: dict[str, str]) -> dict[str, str]:
    """(pure) group -> "eval" / "val" / "train": groups with > BIG_GROUP tasks -> train; the others in order_key
    order: eval takes a group while < EVAL_TARGET and the group keeps it <= EVAL_MAX; then val (VAL_TARGET /
    VAL_MAX); the rest train."""
    size = Counter(groups.values())
    out = {g: "train" for g in size if size[g] > BIG_GROUP}
    n_eval, n_val = 0, 0
    for g in sorted(size, key=order_key):
        if g not in out and n_eval < EVAL_TARGET and n_eval + size[g] <= EVAL_MAX:
            out[g], n_eval = "eval", n_eval + size[g]
    for g in sorted(size, key=order_key):
        if g in out:
            continue
        if n_val < VAL_TARGET and n_val + size[g] <= VAL_MAX:
            out[g], n_val = "val", n_val + size[g]
        else:
            out[g] = "train"
    return out


def context_of(r: dict) -> str:
    return "```python\n" + r["complete_prompt"].strip("\n") + "\n```"


def gold_program(r: dict) -> str:
    """The benchmark's ground-truth program (bigcodebench.evaluate.get_groundtruth)."""
    return r["complete_prompt"] + "\n" + r["canonical_solution"]


def gold_text(r: dict) -> str:
    """The F1 gold target: the whole reference function (prompt imports + signature + docstring + reference body) in
    one fenced block, no stop token."""
    return "```python\n" + r["complete_prompt"].rstrip("\n") + "\n" + r["canonical_solution"].rstrip() + "\n```"


# ------------------------------------------------------------------------------------------------ harness
def _reap(run_dir: Path) -> int:
    """SIGKILL leftover processes of one worker run (pool children that outlive the executor, e.g. after a timed-out
    test): every process whose command line names ``run_dir``. Returns how many were killed."""
    import signal

    n, me = 0, os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if str(run_dir) in cmd:
            try:
                os.kill(int(pid), signal.SIGKILL)
                n += 1
            except OSError:
                pass
    if n:
        print(f"[bcb] reaped {n} leftover worker processes of {run_dir.name}", flush=True)
    return n


def run_worker(jobs: list[dict], workers: int = 48) -> list[dict]:
    """[{"mode": "gold"|"gen", "task_id", "program"|"text"}] -> [{"status", "details"}] via tools/bcb_worker.py in the
    harness venv (TMPDIR = a fresh local directory, removed afterwards)."""
    if not jobs:
        return []
    db = by_id()
    if workers > 48:
        raise SystemExit("bcb scorer: at most 48 workers (the pod's DevEval scorers share the CPUs)")
    tmp_root = BCB_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="run-", dir=tmp_root))
    try:
        inp, out = d / "in.jsonl", d / "out.jsonl"
        with open(inp, "w") as f:
            for i, j in enumerate(jobs):
                r = db[j["task_id"]]
                f.write(json.dumps({"i": i, "mode": j["mode"], "task_id": j["task_id"],
                                    "program": j.get("program"), "text": j.get("text"),
                                    "code_prompt": r["code_prompt"], "test": r["test"],
                                    "entry_point": r["entry_point"]}) + "\n")
        (d / "t").mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CUDA"))}
        env.update({"TMPDIR": str(d / "t"), "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": ""})
        subprocess.run([str(BCB_PYTHON), "-I", str(WORKER), str(inp), str(out), "--workers", str(workers)],
                       check=True, cwd=d / "t", env=env)
        res = {r["i"]: r for r in map(json.loads, out.read_text().splitlines())}
    finally:
        _reap(d)
        shutil.rmtree(d, ignore_errors=True)
    if len(res) != len(jobs):
        raise RuntimeError(f"bcb worker returned {len(res)} of {len(jobs)} results")
    return [res[i] for i in range(len(jobs))]


def cmd_gold(workers: int = 48) -> Path:
    """Frozen scorable set: every reference program GOLD_RUNS times; scorable = pass in every run."""
    p = scorable_path()
    if p.exists():
        raise SystemExit(f"{p} exists (the scorable set is frozen; move it away to recompute)")
    ids = [r["task_id"] for r in rows()]
    db = by_id()
    runs = []
    for k in range(GOLD_RUNS):
        w = workers if k == 0 else max(1, workers // 3)
        res = run_worker([{"mode": "gold", "task_id": t, "program": gold_program(db[t])} for t in ids], workers=w)
        runs.append({t: r for t, r in zip(ids, res)})
        print(f"[bcb] gold run {k + 1}/{GOLD_RUNS} ({w} workers): "
              f"{dict(Counter(r['status'] for r in res))}", flush=True)
    ok = [t for t in ids if all(run[t]["status"] == "pass" for run in runs)]
    fail = {t: [run[t]["status"] for run in runs] for t in ids if t not in set(ok)}
    rec = {"data": f"{DATA_REPO}@{DATA_REV}/{DATA_FILE}", "harness": HARNESS_COMMIT, "runs": GOLD_RUNS,
           "workers": workers, "built": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
           "n": len(ids), "scorable": ok, "failed": fail,
           "failed_details": {t: next((run[t].get("details") or "")[:400] for run in runs
                                      if run[t]["status"] != "pass") for t in fail}}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    print(f"[bcb] scorable {len(ok)}/{len(ids)}; failing: {Counter(tuple(v) for v in fail.values()).most_common()}",
          flush=True)
    return p


@lru_cache(maxsize=1)
def scorable_ids() -> frozenset[str]:
    p = scorable_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m kvt.gen_bcb gold` (the frozen scorable set)")
    return frozenset(json.loads(p.read_text())["scorable"])


# ------------------------------------------------------------------------------------------------ splits
def build_splits(force: bool = False) -> tuple[Path, Path]:
    from .reason import ReasonItem
    from .taskdata import SEED, TRAIN_CAP, _tokenizer_count, prefill_text, seeded_order, task_file

    tf, ef = task_file("bcb"), eval_path()
    if tf.exists() and ef.exists() and not force:
        return ef, tf
    ok = scorable_ids()
    all_groups = task_groups({r["task_id"]: r["libs"] for r in rows()})  # rarity over ALL 1,140 tasks
    db = {t: r for t, r in by_id().items() if t in ok}
    groups = {t: all_groups[t] for t in db}
    split_of = assign_splits(groups)
    count = _tokenizer_count()
    tokens = {t: count(prefill_text(context_of(r))) for t, r in db.items()}
    too_long = sorted(t for t, n in tokens.items() if n > MAX_PREFILL_TOKENS)
    items = {t: ReasonItem(id=t, context=context_of(r), question=QUESTION, answer=gold_text(r),
                           meta={"doc_id": "bcb-" + t.split("/")[-1], "group": groups[t]})
             for t, r in db.items() if t not in too_long}
    ev = sorted((it for t, it in items.items() if split_of[groups[t]] == "eval"), key=lambda it: order_key(it.id))
    train = seeded_order([it for t, it in items.items() if split_of[groups[t]] == "train"])
    val = seeded_order([it for t, it in items.items() if split_of[groups[t]] == "val"])
    val_ids = {it.id for it in val}
    erec = {"bench": "bcb", "version": VERSION, "salt": SALT, "data": f"{DATA_REPO}@{DATA_REV}/{DATA_FILE}",
            "n": len(ev), "groups": sorted({it.meta["group"] for it in ev}),
            "items": [{"id": it.id, "context": it.context, "question": it.question,
                       "meta": {**it.meta, "document": it.meta["group"], "libs": db[it.id]["libs"],
                                "context_tokens": tokens[it.id]}} for it in ev]}
    row = lambda it: {"id": it.id, "doc_id": it.meta["doc_id"], "question": it.question,  # noqa: E731
                      "answer": it.answer, "group": it.meta["group"]}
    trec = {"bench": "bcb", "version": VERSION, "seed": SEED, "train_cap": TRAIN_CAP,
            "max_doc_tokens": MAX_PREFILL_TOKENS, "eval_bench": "bcb",
            "split_rule": "library-disjoint: group = rarest non-stdlib library (kvt/gen_bcb.py)",
            "group_split": split_of, "eval_groups": sorted(g for g, s in split_of.items() if s == "eval"),
            "val_groups": sorted(g for g, s in split_of.items() if s == "val"),
            "dropped_eval_overlap_docs": [], "dropped_too_long_docs": too_long,
            "dropped_unscorable": sorted(set(by_id()) - ok), "n_candidate_items": len(db),
            "docs": [{"doc_id": it.meta["doc_id"], "context": it.context, "tokens": tokens[it.id],
                      "group": it.meta["group"], "split": "val" if it.id in val_ids else "train"}
                     for it in sorted(train + val, key=lambda x: x.meta["doc_id"])],
            "train": [row(it) for it in train], "val": [row(it) for it in val]}
    for path, rec in ((ef, erec), (tf, trec)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.gettempdir()) / f".{path.name}.{os.getpid()}.part"
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        shutil.copyfile(tmp, path)
        tmp.unlink()
    print(f"[bcb] splits: eval {len(ev)} / {len(erec['groups'])} groups; train {len(train)} / val {len(val)} "
          f"({len(trec['val_groups'])} val groups); unscorable {len(trec['dropped_unscorable'])}; too long "
          f"{len(too_long)}", flush=True)
    try:
        from . import taskdata

        taskdata._load.cache_clear()
    except Exception:
        pass
    _eval_items.cache_clear()
    return ef, tf


@lru_cache(maxsize=1)
def _eval_items() -> tuple[Any, ...]:
    from .reason import ReasonItem

    p = eval_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m kvt.gen_bcb splits` (after the gold check)")
    rec = json.loads(p.read_text())
    return tuple(ReasonItem(id=r["id"], context=r["context"], question=r["question"], answer=None, meta=r["meta"])
                 for r in rec["items"])


def eval_items() -> list[Any]:
    return list(_eval_items())


@lru_cache(maxsize=None)
def env_hash(python: str) -> str:
    """sha256[:12] of the sorted ``*.dist-info`` names (package + version) of the venv that owns ``python`` (+ the
    worker script's own sha): part of every score row's key, so a changed scorer env never reuses old scores."""
    venv = Path(python).parent.parent  # <venv>/bin/python (not resolved: uv links it to the base interpreter)
    dists = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    if not dists:
        raise RuntimeError(f"{venv}: no installed distributions (scorer venv missing?)")
    return hashlib.sha256(("\n".join(dists) + "\n" + hashlib.sha256(WORKER.read_bytes()).hexdigest()).encode()
                          ).hexdigest()[:12]


def scorer_key() -> str:
    """SCORER_VERSION + scorer-env hash: score rows of any other key are ignored (never reused)."""
    return f"{SCORER_VERSION}+env-{env_hash(str(BCB_PYTHON))}"


# ------------------------------------------------------------------------------------------------ scores
def scores_path(result: Path) -> Path:
    return Path(result).parent / "_scores" / (Path(result).name.removesuffix(".jsonl") + ".scores.jsonl")


def _header(path: Path) -> dict:
    with open(path) as f:
        first = f.readline()
    try:
        return json.loads(first).get("settings", {}) or {}
    except (json.JSONDecodeError, AttributeError):
        return {}


def read_score_rows(path: Path) -> dict[tuple[str, str], dict]:
    """Score rows of the CURRENT scorer key only (version + env hash)."""
    if not path.exists():
        return {}
    key = scorer_key()
    out = {}
    for ln in path.read_text().splitlines():
        r = json.loads(ln)
        if "id" in r and r.get("scorer") == key:
            out[(r["id"], r["text_sha256"])] = r
    return out


def score_files(paths: list[Path], workers: int = 48) -> dict[str, dict]:
    """Score every unscored row of each result file (all files' rows in ONE worker run); returns per-file counts.
    Thinking-on files (bench ``bcb_think``): only the text after </think> goes to the scorer; never closed -> kind
    ``no_code`` (status ``no_code``, ``think_closed`` False), not run."""
    from .reason import chat_of_settings, final_part, read_results, think_answer

    plan: list[tuple[Path, dict]] = []
    jobs: list[dict] = []
    new: dict[Path, list[dict]] = {}
    files = {}
    for p in map(Path, paths):
        bench = _header(p).get("bench", "")
        if not str(bench).startswith("bcb"):
            raise SystemExit(f"{p}: not a bcb result file (bench {bench!r})")
        rws = read_results(p)
        files[p] = (bench, rws)
        have = read_score_rows(scores_path(p))
        new[p] = []
        for i, r in rws.items():
            sha = _sha(r["text"])
            if (i, sha) in have:
                continue
            base = {"id": i, "text_sha256": sha, "scorer": scorer_key()}
            if r.get("looped") or not r["finished"]:
                new[p].append({**base, "pass": False, "kind": "looped" if r.get("looped") else "out_of_budget",
                               "status": None})
                continue
            chat = chat_of_settings(_header(p))  # the generating family's stop strings (Qwen3 if unset)
            reply = think_answer(r["text"], chat) if str(bench).endswith("_think") else final_part(r["text"], chat)
            if reply is None:  # thinking never closed: no answer
                new[p].append({**base, "pass": False, "kind": "no_code", "status": "no_code", "think_closed": False})
                continue
            plan.append((p, base))
            jobs.append({"mode": "gen", "task_id": i, "text": reply})
    for (p, base), res in zip(plan, run_worker(jobs, workers=workers)):
        kind = "no_code" if res["status"] == "no_code" else "ok"
        new[p].append({**base, "pass": res["status"] == "pass", "kind": kind, "status": res["status"],
                       "details": (res.get("details") or "")[:300]})
    summary = {}
    for p, (bench, rws) in files.items():
        sp = scores_path(p)
        if new[p]:
            sp.parent.mkdir(parents=True, exist_ok=True)
            with open(sp, "a") as f:
                f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in new[p]))
        allr = read_score_rows(sp)
        cur = [allr[(i, _sha(r["text"]))] for i, r in rws.items() if (i, _sha(r["text"])) in allr]
        summary[str(p)] = {"bench": bench, "rows": len(rws), "scored": len(cur), "new": len(new[p]),
                           "pass": sum(x["pass"] for x in cur), "status": dict(Counter(x["status"] for x in cur)),
                           "kinds": dict(Counter(x["kind"] for x in cur))}
    return summary


def arm_scores(first: Path, retry: Path | None = None, ids: list[str] | None = None, bench: str | None = None
               ) -> dict[str, dict]:
    """Analyzer API: per item, first pass + budget retry merged (kvt.reason.merge_retry); each row gets ``pass``,
    ``kind``, ``status`` (pass / fail / timeout / no_code / None) and ``result`` (= status, for report.py's TimeOut
    count) from the scores file of the file the row came from. Unscored items raise KeyError."""
    from .reason import merge_retry, read_results

    a = read_results(Path(first))
    has_retry = retry is not None and Path(retry).exists()
    b = read_results(Path(retry)) if has_retry else {}
    sa = read_score_rows(scores_path(Path(first)))
    sb = read_score_rows(scores_path(Path(retry))) if has_retry else {}
    want = set(ids) if ids is not None else None
    out = {}
    for i, r in merge_retry(a, b).items():
        if want is not None and i not in want:
            continue
        s = (sb if r["retried"] else sa).get((i, _sha(r["text"])))
        if s is None:
            raise KeyError(f"{first}: item {i} is not scored (python -m kvt.gen_bcb score ...)")
        out[i] = {**r, "pass": bool(s["pass"]), "kind": s["kind"], "status": s.get("status"),
                  "result": "TimeOut" if s.get("status") == "timeout" else s.get("status")}
    if want is not None and len(out) != len(want):
        missing = sorted(want - set(out))
        raise KeyError(f"{first}: {len(missing)} requested items have no row, e.g. {missing[:3]}")
    return out


def gold_targets_check(workers: int = 48) -> dict[str, Any]:
    """Every train + val gold target (:func:`gold_text`) through the full generation scorer path (sanitize ->
    calibrated program -> tests): all must pass."""
    from .taskdata import task_items

    out = {}
    for split in ("train", "val"):
        its = task_items("bcb", split)
        res = run_worker([{"mode": "gen", "task_id": it.id, "text": str(it.answer)} for it in its], workers=workers)
        bad = {it.id: r["status"] for it, r in zip(its, res) if r["status"] != "pass"}
        out[split] = {"n": len(its), "pass": len(its) - len(bad), "fail": bad}
    return out


def stats() -> dict[str, Any]:
    from .taskdata import _load

    rec = _load("bcb")
    ev = eval_items()
    gs = Counter(it.meta["group"] for it in ev)
    tr_libs = {lib for r in rec["train"] for lib in by_id()[r["id"]]["libs"]}
    std = stdlib()
    ev_key_in_train = sum(it.meta["group"] in tr_libs for it in ev)
    return {"eval": len(ev), "eval_groups": len(gs), "largest_eval_groups": gs.most_common(8),
            "train": len(rec["train"]), "train_groups": len({r["group"] for r in rec["train"]}),
            "val": len(rec["val"]), "val_groups": rec["val_groups"],
            "unscorable": len(rec["dropped_unscorable"]),
            "eval_items_whose_group_lib_appears_in_some_train_task": ev_key_in_train,
            "eval_items_with_a_nonstdlib_lib_absent_from_train": sum(
                any(x not in std and x not in tr_libs for x in it.meta["libs"]) for it in ev),
            "eval_context_tokens_max": max(it.meta["context_tokens"] for it in ev)}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kvt.gen_bcb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("groups")
    g = sub.add_parser("gold")
    g.add_argument("--workers", type=int, default=48)
    s = sub.add_parser("splits")
    s.add_argument("--force", action="store_true")
    gt = sub.add_parser("gold-targets")
    gt.add_argument("--workers", type=int, default=48)
    sc = sub.add_parser("score")
    sc.add_argument("results", nargs="+")
    sc.add_argument("--workers", type=int, default=48)
    sub.add_parser("stats")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        p = data_file()
        print(p, hashlib.sha256(p.read_bytes()).hexdigest())
    elif a.cmd == "groups":
        gr = task_groups({r["task_id"]: r["libs"] for r in rows()})
        sp = assign_splits(gr)
        size = Counter(gr.values())
        for split in ("eval", "val", "train"):
            gs = [g for g in sp if sp[g] == split]
            print(f"{split}: {sum(size[g] for g in gs)} tasks / {len(gs)} groups; largest "
                  f"{sorted(((size[g], g) for g in gs), reverse=True)[:8]}")
    elif a.cmd == "gold":
        cmd_gold(workers=a.workers)
    elif a.cmd == "splits":
        build_splits(force=a.force)
    elif a.cmd == "gold-targets":
        print(json.dumps(gold_targets_check(workers=a.workers), indent=1))
    elif a.cmd == "score":
        print(json.dumps(score_files(a.results, workers=a.workers), indent=1))
    elif a.cmd == "stats":
        print(json.dumps(stats(), indent=1))
    return 0


if __name__ == "__main__":
    import importlib

    raise SystemExit(importlib.import_module("kvt.gen_bcb").main())
