"""MATH (competition mathematics, worked solutions), thinking OFF -- 1015 fine-tune vs transfer, builder 2.

Data (pinned HF revisions, fetched once through ``kvt.reason_benches._hf_file`` into
``$HF_HOME/kvt-raw/reason/<repo>/<rev12>/``; every file is checked against :data:`FILE_SHA256` on load):
  eval  = HuggingFaceH4/MATH-500 @ 6e4ed1a2a79a ``test.jsonl`` (500 problems; problem, solution, answer, subject, level,
          unique_id);
  train = EleutherAI/hendrycks_math @ 21a5633873b6 ``<subject>/train-*.parquet`` (7 subjects, 7,500 problems with
          gold worked solutions; the answer key of a train problem = the LAST ``\\boxed{}`` of its solution, the MATH
          convention).

Item (``kvt.reason`` format, thinking OFF). The PROBLEM is the context, so a transfer arm's 1.7B prefills it and the
8B reads only a fixed instruction natively (otherwise transfer would trivially be the 8B):
  context  = the problem statement, verbatim (stripped)                                      (A prefills it)
  question = :data:`QUESTION` = "Solve the problem above. Put your final answer within \\boxed{}."   (B, native)
  answer   = eval: MATH-500's ``answer``; task train/val: the gold worked solution (its last box = the key).
Eval ids = MATH-500 ``unique_id`` (e.g. ``test/precalculus/807.json``), in sha256("math500-v1\\0" + id) order (any
prefix is a uniform sample: the pilot = the first 50). Clusters (``meta["document"]``) = the problem itself (items are
independent; the bootstrap resamples problems).

Task split (``build_task_file``; kvt.taskdata CUSTOM_BUILD of task bench ``math500``): the 7,500 train problems, minus
  (1) problems whose solution has no ``\\boxed`` answer (no key; reported),
  (2) problems whose normalised text (``kvt.taskdata.doc_keys``: whitespace removed, lower-cased; full text OR the
      2,000-char prefix) equals a MATH-500 problem's,
  (3) duplicates within train (same normalised text; the first id wins);
val = :data:`VAL_N` problems (kvt.taskdata's 10% rule is capped at 100 = VAL_MAX) stratified by subject x level
(proportional allocation, largest remainder, ties by stratum name; within a stratum the first in
sha256("math500-v1-val\\0" + id) order); train = the rest in kvt.taskdata.seeded_order (kvt.taskdata caps the used train
list at TRAIN_CAP = 1,280). Each problem is its own document (doc_id = item id).

Scoring (CPU, after generation; never inside a kvt.reason job): the response's LAST ``\\boxed{...}`` (``\\boxed x`` /
``\\fbox{}`` accepted) vs the key with ``math_verify`` (``verify(parse("$key$"), parse("$pred$"))``), run in its own
venv (:data:`MV_PYTHON`, default /root/b2/mvenv; ``tools/math_verify_worker.py``) so /opt/kv-venv is untouched. One
``_scores/<result>.scores.jsonl`` per result file (rows keyed by id + sha256 of the text); kinds ``ok`` / ``no_boxed``
/ ``looped`` / ``out_of_budget`` (only ``ok`` rows can pass). Analyzer API :func:`arm_scores` (first pass + retry merged
with ``kvt.reason.merge_retry``), the shape of kvt.gen_deveval.arm_scores (``pass`` per row).

    python -m kvt.gen_math500 fetch                   # pinned files (network) + sha256 check
    python -m kvt.gen_math500 build                   # task file (tokenizer) = python -m kvt.taskdata build math500
    python -m kvt.gen_math500 stats
    python -m kvt.gen_math500 gold [--workers 48]     # answer-key checks (MATH-500 solutions; train/val gold targets)
    python -m kvt.gen_math500 score <result.jsonl ...> [--workers 48]
    python -m kvt.gen_math500 probe --model 8B [--n 50]   # contamination probe (GPU)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

EVAL_REPO, EVAL_REV, EVAL_FILE = "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"
TRAIN_REPO, TRAIN_REV = "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
            "precalculus")
TRAIN_FILE = "{subject}/train-00000-of-00001.parquet"
# sha256 of every pinned file (filled from the first fetch, 2026-10-16; a mismatch raises)
FILE_SHA256: dict[str, str] = {}
QUESTION = "Solve the problem above. Put your final answer within \\boxed{}."
SALT = "math500-v1"
VERSION = "v1"
EVAL_N = 500
VAL_N = 100
MAX_PREFILL_TOKENS = 28_000
MAX_NEW = 4096          # first-pass budget: the 2026-10-16 re-pilot budget (coordinator: "allow more budget")
RETRY_MAX_NEW = 16384   # out-of-budget items once more at min(this, 32,768 - prompt)
SCORER_VERSION = "math500-score-v1"
MV_PYTHON = os.environ.get("KVT_MV_PYTHON", "/root/b2/mvenv/bin/python")
WORKER = Path(__file__).resolve().parents[1] / "tools" / "math_verify_worker.py"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def order_key(key: str, salt: str = SALT) -> str:
    return hashlib.sha256(f"{salt}\0{key}".encode()).hexdigest()


def _file(repo: str, rev: str, path: str) -> Path:
    from .reason_benches import _hf_file

    p = _hf_file(repo, rev, path)
    want = FILE_SHA256.get(f"{repo}/{path}")
    if want and _sha_file(p) != want:
        raise RuntimeError(f"{p}: sha256 differs from the pin")
    return p


def fetch() -> dict[str, str]:
    out = {f"{EVAL_REPO}/{EVAL_FILE}": _sha_file(_file(EVAL_REPO, EVAL_REV, EVAL_FILE))}
    for s in SUBJECTS:
        path = TRAIN_FILE.format(subject=s)
        out[f"{TRAIN_REPO}/{path}"] = _sha_file(_file(TRAIN_REPO, TRAIN_REV, path))
    return out


# ------------------------------------------------------------------------------------------------ answers
def last_boxed(text: str | None) -> str | None:
    """Content of the LAST ``\\boxed{...}`` / ``\\fbox{...}`` (balanced braces) or ``\\boxed x`` (up to ``$`` / end of
    line) in ``text``; None when there is none."""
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


def response_text(text: str) -> str:
    from .reason import final_part

    return final_part(text)


# ------------------------------------------------------------------------------------------------ items
@lru_cache(maxsize=1)
def eval_rows() -> tuple[dict, ...]:
    p = _file(EVAL_REPO, EVAL_REV, EVAL_FILE)
    rows = tuple(json.loads(ln) for ln in p.read_text().splitlines() if ln.strip())
    if len(rows) != EVAL_N or len({r["unique_id"] for r in rows}) != EVAL_N:
        raise RuntimeError(f"MATH-500: {len(rows)} rows, expected {EVAL_N} with unique ids")
    return rows


@lru_cache(maxsize=1)
def train_rows() -> tuple[dict, ...]:
    import pyarrow.parquet as pq

    out = []
    for s in SUBJECTS:
        for i, r in enumerate(pq.read_table(_file(TRAIN_REPO, TRAIN_REV, TRAIN_FILE.format(subject=s))).to_pylist()):
            out.append({"id": f"math-{s}-{i:04d}", "subject": s, "problem": r["problem"], "solution": r["solution"],
                        "level": r["level"], "type": r["type"]})
    if len(out) != 7500:
        raise RuntimeError(f"hendrycks_math train: {len(out)} rows, expected 7,500")
    return tuple(out)


@lru_cache(maxsize=1)
def _eval_items() -> tuple[Any, ...]:
    from .reason import ReasonItem

    rows = sorted(eval_rows(), key=lambda r: order_key(r["unique_id"]))
    return tuple(ReasonItem(id=r["unique_id"], context=r["problem"].strip(), question=QUESTION, answer=r["answer"],
                            meta={"document": r["unique_id"], "doc_id": "math500-" + _sha(r["problem"])[:16],
                                  "subject": r["subject"], "level": int(r["level"])}) for r in rows)


def eval_items() -> list[Any]:
    """The ``math500`` eval items, in sha256 order of their unique_id."""
    return list(_eval_items())


def strata_alloc(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation of ``n`` over strata (largest remainder; ties by stratum name)."""
    tot = sum(sizes.values())
    quota = {k: n * v / tot for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    left = n - sum(out.values())
    for k in sorted(sizes, key=lambda k: (-(quota[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def split_pool(rows: list[dict], eval_problems: list[str], n_val: int = VAL_N) -> dict[str, Any]:
    """(pure) The task split of the train rows: drop no-box solutions, eval-overlap and within-train duplicates, then a
    stratified (subject x level) val of ``n_val`` and the train rest in kvt.taskdata.seeded_order."""
    from .taskdata import doc_keys

    ekeys = {k for p in eval_problems for k in doc_keys(p)}
    no_box, overlap, dup, kept, seen = [], [], [], [], set()
    for r in sorted(rows, key=lambda r: r["id"]):
        if last_boxed(r["solution"]) is None:
            no_box.append(r["id"])
            continue
        ks = doc_keys(r["problem"])
        if set(ks) & ekeys:
            overlap.append(r["id"])
            continue
        if ks[0] in seen:
            dup.append(r["id"])
            continue
        seen.add(ks[0])
        kept.append(r)
    strata: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        strata[f"{r['subject']}|{r['level']}"].append(r)
    alloc = strata_alloc({k: len(v) for k, v in strata.items()}, n_val)
    val_ids = set()
    for k, v in strata.items():
        val_ids |= {r["id"] for r in sorted(v, key=lambda r: order_key(r["id"], SALT + "-val"))[:alloc[k]]}
    return {"kept": kept, "val_ids": val_ids, "no_box": no_box, "eval_overlap": overlap, "duplicates": dup,
            "alloc": alloc}


def task_file() -> Path:
    from .taskdata import task_file as tf

    return tf("math500")


def build_task_file(force: bool = False) -> Path:
    """The kvt.taskdata task file of bench ``math500`` (docs / train / val; answer = the gold solution)."""
    from .reason import ReasonItem
    from .taskdata import SEED, TRAIN_CAP, _tokenizer_count, prefill_text, seeded_order

    path = task_file()
    if path.exists() and not force:
        return path
    sp = split_pool(list(train_rows()), [r["problem"] for r in eval_rows()])
    count = _tokenizer_count()
    items = {r["id"]: ReasonItem(id=r["id"], context=r["problem"].strip(), question=QUESTION, answer=r["solution"],
                                 meta={"doc_id": r["id"]}) for r in sp["kept"]}
    tokens = {i: count(prefill_text(it.context)) for i, it in items.items()}
    too_long = sorted(i for i, t in tokens.items() if t > MAX_PREFILL_TOKENS)
    keep = [it for i, it in items.items() if i not in too_long]
    train = seeded_order([it for it in keep if it.id not in sp["val_ids"]])
    val = seeded_order([it for it in keep if it.id in sp["val_ids"]])
    meta = {r["id"]: r for r in sp["kept"]}
    row = lambda it: {"id": it.id, "doc_id": it.id, "question": it.question, "answer": it.answer,  # noqa: E731
                      "subject": meta[it.id]["subject"], "level": meta[it.id]["level"]}
    rec = {"bench": "math500", "version": VERSION, "seed": SEED, "train_cap": TRAIN_CAP,
           "max_doc_tokens": MAX_PREFILL_TOKENS, "eval_bench": "math500",
           "split_rule": f"val = {VAL_N} stratified by subject x level; each problem its own document",
           "source": {"train": f"{TRAIN_REPO}@{TRAIN_REV}", "eval": f"{EVAL_REPO}@{EVAL_REV}"},
           "dropped_no_boxed": sp["no_box"], "dropped_eval_overlap_docs": sp["eval_overlap"],
           "dropped_duplicates": sp["duplicates"], "dropped_too_long_docs": too_long,
           "n_candidate_items": len(train_rows()), "val_alloc": sp["alloc"],
           "docs": [{"doc_id": it.id, "context": it.context, "tokens": tokens[it.id],
                     "split": "val" if it.id in sp["val_ids"] else "train"} for it in sorted(keep, key=lambda x: x.id)],
           "train": [row(it) for it in train], "val": [row(it) for it in val]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.gettempdir()) / f".{path.name}.{os.getpid()}.part"
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    import shutil

    shutil.copyfile(tmp, path)  # one whole-file write to the volume
    tmp.unlink()
    print(f"[math500] task file {path}: train {len(train)} / val {len(val)}; dropped no-box {len(sp['no_box'])}, "
          f"eval-overlap {len(sp['eval_overlap'])}, duplicates {len(sp['duplicates'])}, too long {len(too_long)}",
          flush=True)
    return path


def answer_key(bench: str, item: Any) -> str | None:
    """The key an answer is checked against: the eval's ``answer``; a task item's = the last box of its gold solution."""
    return str(item.answer) if bench in ("math500", "math500_think") else last_boxed(str(item.answer))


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
    return f"{SCORER_VERSION}+env-{env_hash(str(MV_PYTHON))}"


# ------------------------------------------------------------------------------------------------ verify (math_verify)
def verify_pairs(pairs: list[tuple[str, str]], workers: int = 48) -> list[dict]:
    """[(key, pred)] -> [{"ok": bool, "err": str|None}] through tools/math_verify_worker.py in :data:`MV_PYTHON`."""
    if not pairs:
        return []
    with tempfile.TemporaryDirectory(prefix="mv-") as d:
        inp, out = Path(d) / "in.jsonl", Path(d) / "out.jsonl"
        inp.write_text("".join(json.dumps({"i": i, "gold": g, "pred": p}) + "\n" for i, (g, p) in enumerate(pairs)))
        subprocess.run([MV_PYTHON, "-I", str(WORKER), str(inp), str(out), "--workers", str(workers)], check=True,
                       cwd=d, env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")})
        res = {r["i"]: r for r in map(json.loads, out.read_text().splitlines())}
    if len(res) != len(pairs):
        raise RuntimeError(f"math_verify worker returned {len(res)} of {len(pairs)} results")
    return [{"ok": bool(res[i]["ok"]), "err": res[i].get("err")} for i in range(len(pairs))]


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


def _kind(r: dict) -> str | None:
    if r.get("looped"):
        return "looped"
    if not r["finished"]:
        return "out_of_budget"
    return None


def score_files(paths: list[Path], workers: int = 48) -> dict[str, dict]:
    """Score every unscored row of each result file (appends to its scores file); returns per-file counts."""
    from . import reason_benches  # noqa: F401
    from .reason import REASON_BENCHES, read_results

    summary = {}
    for p in map(Path, paths):
        bench = _header(p).get("bench")
        if bench not in REASON_BENCHES or not str(bench).startswith("math500"):
            raise SystemExit(f"{p}: not a math500 result file (bench {bench!r})")
        items = {it.id: it for it in REASON_BENCHES[bench].load()}
        rows = read_results(p)
        sp = scores_path(p)
        have = read_score_rows(sp)
        todo, new = [], []
        for i, r in rows.items():
            sha = _sha(r["text"])
            if (i, sha) in have or i not in items:
                continue
            key = answer_key(bench, items[i])
            kind = _kind(r)
            pred = last_boxed(response_text(r["text"])) if kind is None else None
            base = {"id": i, "text_sha256": sha, "key": key, "pred": pred, "scorer": scorer_key()}
            if kind is not None:
                new.append({**base, "pass": False, "kind": kind})
            elif pred is None or key is None:
                new.append({**base, "pass": False, "kind": "no_boxed" if pred is None else "no_key"})
            else:
                todo.append(base)
        for base, v in zip(todo, verify_pairs([(b["key"], b["pred"]) for b in todo], workers=workers)):
            new.append({**base, "pass": v["ok"], "kind": "ok", "verify_err": v["err"]})
        if new:
            sp.parent.mkdir(parents=True, exist_ok=True)
            with open(sp, "a") as f:
                f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in new))
        allr = read_score_rows(sp)
        cur = [allr[(i, _sha(r["text"]))] for i, r in rows.items() if (i, _sha(r["text"])) in allr]
        summary[str(p)] = {"bench": bench, "rows": len(rows), "scored": len(cur), "new": len(new),
                           "pass": sum(x["pass"] for x in cur), "kinds": dict(Counter(x["kind"] for x in cur))}
    return summary


def arm_scores(first: Path, retry: Path | None = None, ids: list[str] | None = None, bench: str | None = None
               ) -> dict[str, dict]:
    """Analyzer API: per item, first pass + budget retry merged (kvt.reason.merge_retry); each row gets ``pass``
    (bool), ``kind``, ``pred``, ``key`` from the scores file of the file the row came from. Unscored items raise
    KeyError (score first); ``ids`` restricts (and requires) the items."""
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
            raise KeyError(f"{first}: item {i} is not scored (python -m kvt.gen_math500 score ...)")
        out[i] = {**r, "pass": bool(s["pass"]), "kind": s["kind"], "pred_box": s.get("pred"), "key": s.get("key")}
    if want is not None and len(out) != len(want):
        missing = sorted(want - set(out))
        raise KeyError(f"{first}: {len(missing)} requested items have no row, e.g. {missing[:3]}")
    return out


# ------------------------------------------------------------------------------------------------ gold checks
def gold_check(workers: int = 48) -> dict[str, Any]:
    """(1) MATH-500: the last box of each reference solution verifies against its ``answer`` (scorer sanity);
    (2) task train + val: every gold target (the worked solution, as a response) scores as correct against its own key
    through the full scorer path (last box -> math_verify)."""
    from .taskdata import task_items

    ev = eval_items()
    sol = {r["unique_id"]: r["solution"] for r in eval_rows()}
    p1 = [(str(it.answer), last_boxed(sol[it.id]) or "") for it in ev]
    r1 = verify_pairs(p1, workers=workers)
    bad1 = [ev[k].id for k, v in enumerate(r1) if not v["ok"]]
    out: dict[str, Any] = {"math500_solution_box_vs_answer": {"n": len(ev), "ok": len(ev) - len(bad1),
                                                              "fail": bad1[:20],
                                                              "no_box": sum(not b for _a, b in p1)}}
    for split in ("train", "val"):
        its = task_items("math500", split)
        p2 = [(answer_key("math500_task", it) or "", last_boxed(str(it.answer)) or "") for it in its]
        r2 = verify_pairs(p2, workers=workers)
        bad = [its[k].id for k, v in enumerate(r2) if not v["ok"]]
        out[f"task_{split}_gold"] = {"n": len(its), "ok": len(its) - len(bad), "fail": bad[:20]}
    return out


# ------------------------------------------------------------------------------------------------ contamination probe
def probe(model_name: str, n: int = 50, cont_tokens: int = 32, device: str = "cuda:0") -> dict[str, Any]:
    """Contamination probe: the first half (tokens) of each of the first ``n`` eval problems (and, as a reference, of
    the first ``n`` task-train problems) as a raw text prompt (no chat template); greedy continuation of
    min(cont_tokens, rest) tokens; ``verbatim`` = the continuation equals the problem's own next tokens exactly."""
    import torch

    from .registry import load_model
    from .taskdata import task_items

    b = load_model(model_name, device=device, dtype="bfloat16")
    m, tok = b.model.eval(), b.tokenizer
    out: dict[str, Any] = {"model": model_name, "n": n, "cont_tokens": cont_tokens}
    for name, its in (("math500", eval_items()[:n]), ("train", task_items("math500", "train")[:n])):
        rows = []
        for it in its:
            ids = tok.encode(it.context, add_special_tokens=False)
            h = len(ids) // 2
            ref = ids[h:h + cont_tokens]
            with torch.no_grad():
                g = m.generate(torch.tensor([ids[:h]], device=device), max_new_tokens=len(ref), do_sample=False,
                               pad_token_id=tok.eos_token_id)[0, h:].tolist()
            pre = next((k for k, (x, y) in enumerate(zip(g, ref)) if x != y), min(len(g), len(ref)))
            rows.append({"id": it.id, "n_ref": len(ref), "verbatim": g == ref, "prefix_match": pre / max(1, len(ref)),
                         "gen": tok.decode(g), "ref": tok.decode(ref)})
        out[name] = {"verbatim": sum(r["verbatim"] for r in rows), "n": len(rows),
                     "mean_prefix_match": sum(r["prefix_match"] for r in rows) / max(1, len(rows)), "rows": rows}
    return out


# ------------------------------------------------------------------------------------------------ stats / CLI
def stats() -> dict[str, Any]:
    from .taskdata import _load

    rec = _load("math500")
    ev = eval_items()
    return {"eval": {"n": len(ev), "by_subject": dict(Counter(it.meta["subject"] for it in ev)),
                     "by_level": dict(sorted(Counter(it.meta["level"] for it in ev).items()))},
            "train": len(rec["train"]), "val": len(rec["val"]), "train_used": min(len(rec["train"]), rec["train_cap"]),
            "dropped": {k: len(rec[k]) for k in ("dropped_no_boxed", "dropped_eval_overlap_docs", "dropped_duplicates",
                                                 "dropped_too_long_docs")},
            "val_by_subject": dict(Counter(r["subject"] for r in rec["val"])),
            "val_by_level": dict(sorted(Counter(r["level"] for r in rec["val"]).items())),
            "context_tokens_max": max(d["tokens"] for d in rec["docs"])}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kvt.gen_math500")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true")
    sub.add_parser("stats")
    g = sub.add_parser("gold")
    g.add_argument("--workers", type=int, default=48)
    s = sub.add_parser("score")
    s.add_argument("results", nargs="+")
    s.add_argument("--workers", type=int, default=48)
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(json.dumps(fetch(), indent=1))
    elif a.cmd == "build":
        build_task_file(force=a.force)
    elif a.cmd == "stats":
        print(json.dumps(stats(), indent=1))
    elif a.cmd == "gold":
        print(json.dumps(gold_check(workers=a.workers), indent=1))
    elif a.cmd == "score":
        print(json.dumps(score_files(a.results, workers=a.workers), indent=1))
    elif a.cmd == "probe":
        res = probe(a.model, n=a.n, device=a.device)
        text = json.dumps(res, indent=1, ensure_ascii=False)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text)
        print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v)
                          for k, v in res.items()}, indent=1))
    return 0


if __name__ == "__main__":
    import importlib

    raise SystemExit(importlib.import_module("kvt.gen_math500").main())
