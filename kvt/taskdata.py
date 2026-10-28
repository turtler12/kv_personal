"""Task-specific training data for the 2026-10-14 sweep (instructions/1013_sweep.md §3.2, §4.6).

Per benchmark that is evaluated with reasoning on, the TRAINING + VAL items (thinking-on EVAL format) and the matching
stage-1 documents, never an eval document:

| task bench    | eval bench                    | training pool                                                              |
|---------------|-------------------------------|----------------------------------------------------------------------------|
| `zebralogic`  | `zebralogic`                  | `zebralogic_train` (puzzles of the non-eval grid sizes, one question each)  |
| `quality`     | `quality_d50q10_think`        | QuALITY train + validation articles, minus the 50 eval articles              |
| `contractnli` | `contractnli_d50q10_think`    | contractnli_b train + validation contracts, deduplicated by text against ALL |
|               |                               | test contracts; question text = the `contractnli_d50q10` format              |
| `longhealth`  | `longhealth_test_think`       | the 8 TRAIN patients (val = the 2 VAL patients) of the LongHealth split       |
| `bamboo`      | `bamboo_paperqa_16k_think`    | BAMBOO `paperqa_4k.jsonl` clean rows (no paper of the 16k eval)              |
| `longbench2`  | `longbench2_28k_think`        | LongBench v2 questions not in `longbench2_28k`, whole context <= 32,768 tokens|
| `logiqa2`     | `logiqa2_think`               | LogiQA 2.0 native train split minus every eval passage (1014 8B->32B suite)  |
| `gsminf16k_opN` | `gsminf16k_opN`             | GSM-Infinite 16k op level N: the items of the level after the 400 eval items |
| `qmsum`       | `qmsum` (thinking OFF)        | QMSum release train + val meetings, queries whose prefill span <= 28,000 tokens |

Thinking-OFF task benches (instructions/1014_code_summ.md; ``<bench>_task_{train,val}`` registered with thinking=False):
items in the eval's thinking-off format; the targets are B's RESPONSES at the bench's first-pass budget
(:func:`nothink_budget`), see :data:`TRACE_CMD_NOTHINK`; per-bench document limit :data:`BENCH_MAX_DOC_TOKENS`.

Rules (§3.2): every document is <= 32,768 Qwen3 tokens (counted on the PREFILL span A prefills: the chat header +
the stripped context + a blank line, :func:`prefill_text`) and never truncated (QuALITY articles the benchmark's
100k-character guard would cut are dropped); every document is disjoint from the eval documents (whitespace-free
lower-cased full-text key AND the kvt.evalmatched 2000-character body-prefix key); val = 10% of the pool's items
(at least 4, at most 100), chosen BY DOCUMENT (documents in a seed-0 shuffled order, a document is added while the
val count is below the target and it does not push the count past 100); LongHealth's val = the 2 val patients.
Train items are in a seeded random order (``random.Random(0)`` shuffle of the id-sorted list), capped at the first
1,280. Items are built through ``kvt.benchmarks.spec.build_row`` + ``kvt.reason_benches.letters_think_item`` -- the
exact code path of the eval's ``<bench>_think`` items (zebralogic: ``zebralogic_train``'s own builder, the eval's
format).

Built once per benchmark to ``$HF_HOME/kvt-raw/taskdata/<bench>-v1.json`` (needs the network on first build: the
benchmark sources + the 1.7B tokenizer); later calls read that file. ``task_digest(bench)`` = its sha256.

Interface (consumed by kvt/reason_benches.py ``<bench>_task_{train,val}`` and the fit code):
  task_items(bench, split)      -> list[ReasonItem]   split in {"train", "val"}; meta = {doc_id, bench, split}
  task_documents(bench, split)  -> list[(doc_id, prefill_text)]   distinct documents, sorted by doc_id

CLI:  python -m kvt.taskdata build [bench ...]     (idempotent; KVT_TASKDATA_FORCE=1 rebuilds)
      python -m kvt.taskdata stats [bench ...]     (counts vs the §3.2 table + eval-overlap check + trace commands)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from .artifacts import read_text_robust

# 8B->32B suite (instructions/1014_8b32b_suite.md): LogiQA 2.0 and the GSM-Infinite 16k op levels of the native pilot
# (only a benchmark that passes the native gate gets task maps; the pools are defined up front).
GSMINF_TASK_OPS = (8, 12, 16, 20)
TASK_BENCHES = ("zebralogic", "quality", "contractnli", "longhealth", "bamboo", "longbench2", "logiqa2",
                *(f"gsminf16k_op{op}" for op in GSMINF_TASK_OPS))
EVAL_BENCH = {"zebralogic": "zebralogic", "quality": "quality_d50q10_think", "contractnli": "contractnli_d50q10_think",
              "longhealth": "longhealth_test_think", "bamboo": "bamboo_paperqa_16k_think",
              "longbench2": "longbench2_28k_think", "logiqa2": "logiqa2_think",
              **{f"gsminf16k_op{op}": f"gsminf16k_op{op}" for op in GSMINF_TASK_OPS}}
VERSION = "v1"
SEED = 0
TRAIN_CAP = 1280
VAL_FRAC, VAL_MIN, VAL_MAX = 0.10, 4, 100
MAX_DOC_TOKENS = 32_768
BENCH_MAX_DOC_TOKENS: dict[str, int] = {}  # per-bench prefill-span limit where it is not MAX_DOC_TOKENS (1014 gen: 28k)
# §3.2 table (approximate sizes of the whole pool = train + val): items, documents, tokens
EXPECTED = {"zebralogic": (517, 517, 150_000), "quality": (3700, 215, 1_400_000), "contractnli": (8000, 480, 1_000_000),
            "longhealth": (200, 10, 110_000), "bamboo": (74, 25, 70_000), "longbench2": (19, 19, None),
            "logiqa2": (11594, 11434, 1_008_000), "gsminf16k_op8": (1017, 1017, 9_647_000),
            "gsminf16k_op12": (504, 504, 4_707_000), "gsminf16k_op16": (478, 478, 4_229_000),
            "gsminf16k_op20": (600, 600, 5_048_000)}
_HEADERS = ("Contract:\n", "Paper:\n", "Document:\n", "Report:\n", "Article:\n", "Solve the following logic puzzle.\n\n")


def prefill_text(context: str) -> str:
    """What A prefills for a thinking-on item: exactly ``kvt.reason.build_ids``'s context span (chat header + the
    stripped context + a blank line); ``tok.encode(prefill_text(c), add_special_tokens=False)`` = those tokens."""
    from .reason import HEAD

    return HEAD + context.strip() + "\n\n"


def _body(context: str) -> str:
    text = context.strip()
    for h in _HEADERS:
        if text.startswith(h.strip("\n")):
            return text[len(h.strip("\n")):]
    return text


def doc_keys(context: str) -> tuple[str, str]:
    """(full-text key, kvt.evalmatched-style 2000-char prefix key) of a document body (header stripped, all whitespace
    removed, lower-cased): two documents with the same text under a different header/spacing collide."""
    body = re.sub(r"\s+", "", _body(context)).lower()
    return (hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(body[:2000].encode()).hexdigest())


def _h(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


# ---------------------------------------------------------------- candidates: (items with meta doc_id, fixed val docs)

def _letters_items(spec_name: str, records: Iterable[dict], id_of: Callable[[dict], str],
                   doc_of: Callable[[dict, str], str], bench: str) -> list[Any]:
    """Thinking-on items from raw records through the eval's own row builder (``spec_name``'s builders, lettered)."""
    from .benchmarks import get_specs
    from .benchmarks.spec import build_row, with_letter_options
    from .reason_benches import letters_think_item

    spec = with_letter_options(get_specs([spec_name])[0])
    out = []
    for m in records:
        row = build_row(spec, m, id_of(m))
        out.append(letters_think_item(row, {"doc_id": doc_of(m, row.context), "bench": bench}))
    return out


def _zebralogic() -> tuple[list[Any], list[str] | None]:
    from .reason import ReasonItem
    from .reason_benches import _zebra_train_items

    return [ReasonItem(id=it.id, context=it.context, question=it.question, answer=it.answer,
                       meta={"doc_id": it.id.split("#")[0], "bench": "zebralogic"}) for it in _zebra_train_items()], None


def _quality() -> tuple[list[Any], list[str] | None]:
    from datasets import load_dataset

    from .benchmarks.quality import _MAX_ARTICLE_CHARS, _REV

    recs, too_long = [], set()
    for split in ("train", "validation"):
        for r in load_dataset("tasksource/QuALITY", split=split, revision=_REV):
            if len(str(r["article"])) > _MAX_ARTICLE_CHARS:  # the benchmark would cut it: never train on a cut doc
                too_long.add(str(r["article_id"]))
                continue
            recs.append(dict(r))
    if too_long:
        print(f"[taskdata] quality: dropped {len(too_long)} articles > {_MAX_ARTICLE_CHARS} chars (would be cut)")
    return _letters_items("quality_d50q10", recs, lambda m: f"quality-{m['question_unique_id']}",
                          lambda m, c: f"quality-{_h(c)}", "quality"), None


def _contractnli() -> tuple[list[Any], list[str] | None]:
    from datasets import load_dataset

    from .benchmarks.contractnli import _REV, _records as test_records

    test = {k for r in test_records() for k in doc_keys(f"Contract:\n{r['premise']}\n\n")}
    recs, dropped = [], set()
    for split in ("train", "validation"):
        url = (f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{_REV}/"
               f"contractnli_b/{split}/0000.parquet")
        for r in load_dataset("parquet", data_files={split: url}, split=split):
            if set(doc_keys(f"Contract:\n{r['premise']}\n\n")) & test:
                dropped.add(_h(str(r["premise"])))
                continue
            recs.append(dict(r))
    print(f"[taskdata] contractnli: dropped {len(dropped)} train/validation contracts whose text is a TEST contract")
    return _letters_items("contractnli_d50q10", recs,
                          lambda m: f"contractnli-{_h(str(m['premise']))}-{_h(str(m['hypothesis']), 10)}",
                          lambda m, c: f"contractnli-{_h(c)}", "contractnli"), None


def _longhealth() -> tuple[list[Any], list[str] | None]:
    from .benchmarks.longhealth import _records, patient_split

    recs = _records()
    split = patient_split(str(r["patient_id"]) for r in recs)
    keep = set(split["train"]) | set(split["val"])
    items = _letters_items("longhealth_test", [r for r in recs if str(r["patient_id"]) in keep],
                           lambda m: f"longhealth-{m['uid']}", lambda m, c: str(m["patient_id"]), "longhealth")
    return items, list(split["val"])


def _bamboo() -> tuple[list[Any], list[str] | None]:
    from .benchmarks.bamboo import _records

    return _letters_items("bamboo_paperqa_16k", _records("paperqa_4k.jsonl"),
                          lambda m: f"bamboo4k-{_h(m['content'].strip())}-{_h(m['question'], 10)}",
                          lambda m, c: f"bamboo-{_h(c)}", "bamboo"), None


def _longbench2() -> tuple[list[Any], list[str] | None]:
    from .benchmarks.longbench2 import _context, _records, items, record

    eval_raw = {r["id"] for r in _records()}  # exactly the longbench2_28k rows (all of them are the eval)
    # whole context <= 32,768 tokens needs <= ~10 chars/token at most: longer raw contexts are not tokenized
    recs = [record(x) for x in sorted(items(), key=lambda x: x["_id"])
            if x["_id"] not in eval_raw and len(_context(x)) <= MAX_DOC_TOKENS * 10]
    return _letters_items("longbench2_28k", recs, lambda m: f"longbench2-{m['id']}",
                          lambda m, c: f"longbench2-{_h(c)}", "longbench2"), None


def _logiqa2() -> tuple[list[Any], list[str] | None]:
    """LogiQA 2.0 native TRAIN split (the eval's passages are dropped by split_items' doc-key overlap rule: the
    official train split repeats ~200 test items verbatim)."""
    from .benchmarks.logiqa2 import records

    return _letters_items("logiqa2", list(records("train")), lambda m: m["id"], lambda m, c: f"logiqa2-{_h(c)}",
                          "logiqa2"), None


def _gsminf(op: int) -> tuple[list[Any], list[str] | None]:
    """GSM-Infinite 16k, one op level: every item of the level that is not in the eval (each item its own problem)."""
    from .reason import ReasonItem
    from .reason_benches import gsminf_pool

    bench = f"gsminf16k_op{op}"
    return [ReasonItem(id=it.id, context=it.context, question=it.question, answer=it.answer,
                       meta={"doc_id": f"gsminf-{it.id}", "bench": bench}) for it in gsminf_pool(op)], None


CANDIDATES: dict[str, Callable[[], tuple[list[Any], list[str] | None]]] = {
    "zebralogic": _zebralogic, "quality": _quality, "contractnli": _contractnli, "longhealth": _longhealth,
    "bamboo": _bamboo, "longbench2": _longbench2, "logiqa2": _logiqa2,
    **{f"gsminf16k_op{op}": (lambda op=op: _gsminf(op)) for op in GSMINF_TASK_OPS}}


# ---- generation, reasoning OFF (instructions/1014_code_summ.md): QMSum
def _qmsum() -> tuple[list[Any], list[str] | None]:
    """QMSum release train + val meetings (kvt.gen_qmsum.task_candidates; doc_id = the meeting): the length rule
    (28,000 tokens) and the eval-overlap check are split_items'; val = 10% by meeting."""
    from .gen_qmsum import task_candidates

    return task_candidates(), None


TASK_BENCHES = (*TASK_BENCHES, "qmsum")
EVAL_BENCH["qmsum"] = "qmsum"
EXPECTED["qmsum"] = (1488, 191, 2_403_000)
CANDIDATES["qmsum"] = _qmsum
BENCH_MAX_DOC_TOKENS["qmsum"] = 28_000


# ---- generation, reasoning OFF (instructions/1014_code_summ.md): DevEval (kvt/gen_deveval.py). Split BY REPOSITORY
# (meta group = project_path), not by document: its own builder (CUSTOM_BUILD) writes the task file, in this module's
# format plus per-item ``group`` and ``stage1_docs`` (per file its longest training-item context = the stage-1 corpus,
# returned by task_documents). Needs the frozen scorable set (python -m kvt.gen_deveval gold).
CUSTOM_BUILD: dict[str, Callable[[bool], Any]] = {}


def _deveval() -> tuple[list[Any], list[str] | None]:
    """Every scorable DevEval item (the candidates; the split is kvt.gen_deveval.build_splits, via CUSTOM_BUILD)."""
    from .gen_deveval import all_items, scorable_ids

    ok = scorable_ids()
    return [it for it in all_items() if it.id in ok], None


def _deveval_build(force: bool) -> Any:
    from .gen_deveval import build_splits

    return build_splits(force=force)


TASK_BENCHES = (*TASK_BENCHES, "deveval")
EVAL_BENCH["deveval"] = "deveval"
EXPECTED["deveval"] = (520, 520, 1_592_000)  # 2026-10-15 build: 454 train + 66 val items (one context each)
CANDIDATES["deveval"] = _deveval
CUSTOM_BUILD["deveval"] = _deveval_build
BENCH_MAX_DOC_TOKENS["deveval"] = 28_000



# ---- 1015 builder 2 (thinking OFF): MATH (kvt/gen_math500.py; train = hendrycks_math train, val = 100 stratified by
# subject x level, each problem its own document) and BigCodeBench (kvt/gen_bcb.py; library-disjoint split, meta group =
# the task's rarest non-stdlib library). Both write their own task file (CUSTOM_BUILD); answer = the gold target text.
def _math500_build(force: bool) -> Any:
    from .gen_math500 import build_task_file

    return build_task_file(force=force)


def _bcb_build(force: bool) -> Any:
    from .gen_bcb import build_splits

    return build_splits(force=force)


TASK_BENCHES = (*TASK_BENCHES, "math500", "bcb")
EVAL_BENCH.update({"math500": "math500", "bcb": "bcb"})
EXPECTED.update({"math500": (7400, 7400, 700_000), "bcb": (600, 600, 250_000)})  # approximate (built 2026-10-16)
CANDIDATES.update({"math500": lambda: ([], None), "bcb": lambda: ([], None)})
CUSTOM_BUILD.update({"math500": _math500_build, "bcb": _bcb_build})
BENCH_MAX_DOC_TOKENS.update({"math500": 28_000, "bcb": 28_000})

# ---- 1015 ORACLE-CAPACITY DIAGNOSTIC (tools/why_long_output.py; never a result): "<eval>_evalctx" = the eval's OWN
# items and contexts as the task training data (in-sample). train = every SCORED eval item (ORACLE_N) (one document per distinct
# context); val = the first ORACLE_VAL eval items, on "#val" copies of their documents (the stage-1 held-out docs and
# the early-stopping val items -- in-sample too, by design). Targets = 8B's own eval responses (point
# KVT_TASK_TRACES_<BENCH>_{TRAIN,VAL} at the 8B native eval result file).
ORACLE_VAL = {"zebralogic": 20, "deveval": 30}
ORACLE_N = {"zebralogic": 200, "deveval": 500}  # the eval prefix that is scored (kvt.reason --examples)


def _evalctx_build(eval_bench: str) -> Callable[[bool], Any]:
    def build_(force: bool) -> Any:
        from .reason import REASON_BENCHES
        from . import reason_benches  # noqa: F401

        bench = f"{eval_bench}_evalctx"
        path = task_file(bench)
        if path.exists() and not force:
            return path
        items = REASON_BENCHES[eval_bench].load()[:ORACLE_N[eval_bench]]
        count = _tokenizer_count()
        doc_of: dict[str, str] = {}
        docs = []
        for it in items:
            key = _h(it.context)
            if key not in doc_of:
                doc_of[key] = f"ev-{key}"
                docs.append({"doc_id": f"ev-{key}", "context": it.context, "tokens": count(prefill_text(it.context)),
                             "split": "train"})
        nval = ORACLE_VAL[eval_bench]
        val_items = items[:nval]
        seen_val = set()
        for it in val_items:
            d = doc_of[_h(it.context)] + "#val"
            if d not in seen_val:
                seen_val.add(d)
                docs.append({"doc_id": d, "context": it.context, "tokens": count(prefill_text(it.context)),
                             "split": "val"})
        row = lambda it, suffix="": {"id": it.id, "doc_id": doc_of[_h(it.context)] + suffix,  # noqa: E731
                                     "question": it.question, "answer": it.answer}
        rec = {"bench": bench, "version": VERSION, "eval_bench": eval_bench, "oracle_in_sample": True,
               "docs": docs, "train": [row(it) for it in items], "val": [row(it, "#val") for it in val_items]}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        print(f"[taskdata] {bench} (ORACLE, in-sample): wrote {path} (train {len(rec['train'])} items / "
              f"{sum(d['split'] == 'train' for d in docs)} docs, val {len(rec['val'])})", flush=True)
        return path
    return build_


for _eb in ORACLE_VAL:
    TASK_BENCHES = (*TASK_BENCHES, f"{_eb}_evalctx")
    EVAL_BENCH[f"{_eb}_evalctx"] = _eb
    CANDIDATES[f"{_eb}_evalctx"] = lambda: ([], None)
    CUSTOM_BUILD[f"{_eb}_evalctx"] = _evalctx_build(_eb)
BENCH_MAX_DOC_TOKENS["deveval_evalctx"] = 28_000


def nothink_budget(bench: str) -> int | None:
    """First-pass max_new of a THINKING-OFF task bench (its ``<bench>_task_train`` registration has thinking=False):
    B's target responses are generated at this budget and keyed by it (kvt.task_stage2.trace_file). None = thinking on
    (or not registered): the 1013 trace recipe (max_new = trace_tokens + 64)."""
    from .reason import REASON_BENCHES
    from . import reason_benches  # noqa: F401
    if bench.startswith("user_"):
        from . import user_task_benches  # noqa: F401

    b = REASON_BENCHES.get(f"{bench}_task_train")
    return None if b is None or b.thinking else int(b.max_new)


def max_doc_tokens(bench: str) -> int:
    return BENCH_MAX_DOC_TOKENS.get(bench, MAX_DOC_TOKENS)


@lru_cache(maxsize=None)
def eval_doc_keys(bench: str) -> frozenset[str]:
    """Both keys of every document of the eval ``EVAL_BENCH[bench]`` (ALL its items, not a prefix)."""
    from .reason import REASON_BENCHES
    from . import reason_benches  # noqa: F401

    if bench.startswith("user_"):
        # Product tasks: the held-out split lives in the same immutable task file; its
        # documents are the overlap set (kvt.task_project already split group-disjoint).
        from . import user_task_benches  # noqa: F401

        eval_name = f"{bench}_eval"
        if eval_name not in REASON_BENCHES:
            return frozenset()
        return frozenset(k for it in REASON_BENCHES[eval_name].load() for k in doc_keys(it.context))
    return frozenset(k for it in REASON_BENCHES[EVAL_BENCH[bench]].load() for k in doc_keys(it.context))


# ---------------------------------------------------------------- split (pure; tested on synthetic data)

def val_target(n_items: int) -> int:
    return min(VAL_MAX, max(VAL_MIN, round(VAL_FRAC * n_items)))


def choose_val_docs(n_by_doc: dict[str, int], seed: int = SEED) -> list[str]:
    """Val documents: documents in a seeded shuffled order (of the sorted ids); add a document while the val count
    is below the target, skipping any that would push it past VAL_MAX."""
    target = val_target(sum(n_by_doc.values()))
    docs = sorted(n_by_doc)
    random.Random(seed).shuffle(docs)
    val, n = [], 0
    for d in docs:
        if n >= target:
            break
        if n + n_by_doc[d] > VAL_MAX:
            continue
        val.append(d)
        n += n_by_doc[d]
    return sorted(val)


def seeded_order(items: list[Any], seed: int = SEED) -> list[Any]:
    out = sorted(items, key=lambda it: it.id)
    random.Random(seed).shuffle(out)
    return out


def split_items(bench: str, items: list[Any], *, fixed_val: list[str] | None, eval_keys: frozenset[str] | set[str],
                count_tokens: Callable[[str], int], max_tokens: int = MAX_DOC_TOKENS) -> dict[str, Any]:
    """Filter (eval overlap, length), dedupe, split by document, order. Returns the stored record."""
    ctx_of: dict[str, str] = {}
    for it in items:
        d = it.meta["doc_id"]
        if ctx_of.setdefault(d, it.context) != it.context:
            raise ValueError(f"{bench}: doc {d} has two different contexts")
    overlap = {d for d, c in ctx_of.items() if set(doc_keys(c)) & eval_keys}
    tokens = {d: count_tokens(prefill_text(c)) for d, c in ctx_of.items() if d not in overlap}
    too_long = {d for d, t in tokens.items() if t > max_tokens}
    keep_docs = set(tokens) - too_long
    seen, ids, kept = set(), set(), []
    for it in sorted(items, key=lambda it: it.id):  # one item per (document, question text); first id wins
        key = (it.meta["doc_id"], it.question)
        if it.meta["doc_id"] not in keep_docs or key in seen:
            continue
        if it.id in ids:
            raise ValueError(f"{bench}: item id {it.id} on two different (document, question) pairs")
        seen.add(key)
        ids.add(it.id)
        kept.append(it)
    n_by_doc: dict[str, int] = {}
    for it in kept:
        n_by_doc[it.meta["doc_id"]] = n_by_doc.get(it.meta["doc_id"], 0) + 1
    val_docs = sorted(set(fixed_val) & set(n_by_doc)) if fixed_val is not None else choose_val_docs(n_by_doc)
    vset = set(val_docs)
    train = seeded_order([it for it in kept if it.meta["doc_id"] not in vset])
    val = seeded_order([it for it in kept if it.meta["doc_id"] in vset])
    docs_used = {it.meta["doc_id"] for it in kept}
    return {
        "bench": bench, "version": VERSION, "seed": SEED, "train_cap": TRAIN_CAP, "max_doc_tokens": max_tokens,
        "eval_bench": EVAL_BENCH.get(bench, ""), "dropped_eval_overlap_docs": sorted(overlap),
        "dropped_too_long_docs": sorted(too_long), "n_candidate_items": len(items),
        "docs": [{"doc_id": d, "context": ctx_of[d], "tokens": tokens[d], "split": "val" if d in vset else "train"}
                 for d in sorted(docs_used)],
        "train": [_item_row(it) for it in train], "val": [_item_row(it) for it in val],
    }


def _item_row(it: Any) -> dict[str, Any]:
    return {"id": it.id, "doc_id": it.meta["doc_id"], "question": it.question, "answer": it.answer}


# ---------------------------------------------------------------- build / load

def task_file(bench: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "taskdata" / f"{bench}-{VERSION}.json"


@lru_cache(maxsize=1)
def _tokenizer_count() -> Callable[[str], int]:
    from .registry import load_tokenizer

    tok = load_tokenizer("1.7B")  # every Qwen3 size shares this tokenizer
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def build(bench: str, force: bool = False) -> Path:
    path = task_file(bench)
    # Product/user tasks are materialised by kvt.task_project in the same immutable
    # taskdata format as the built-in benchmarks.  They intentionally have no
    # network-backed CANDIDATES builder, so accept an existing versioned file.
    if bench.startswith("user_") and path.exists() and not force:
        return path
    if bench not in CANDIDATES:
        raise KeyError(f"unknown task bench {bench!r}; one of {TASK_BENCHES}")
    if path.exists() and not force:
        return path
    if bench in CUSTOM_BUILD:  # own split rule (DevEval: by repository); the builder writes the task file
        CUSTOM_BUILD[bench](force)
        _load.cache_clear()
        return path
    items, fixed_val = CANDIDATES[bench]()
    rec = split_items(bench, items, fixed_val=fixed_val, eval_keys=eval_doc_keys(bench),
                      count_tokens=_tokenizer_count(), max_tokens=max_doc_tokens(bench))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    print(f"[taskdata] {bench}: wrote {path} (train {len(rec['train'])}, val {len(rec['val'])} items)", flush=True)
    _load.cache_clear()
    return path


@lru_cache(maxsize=None)
def _load(bench: str) -> dict[str, Any]:
    path = build(bench, force=False)
    return json.loads(read_text_robust(path))


def task_digest(bench: str) -> str:
    return hashlib.sha256(build(bench).read_bytes()).hexdigest()


def task_items(bench: str, split: str) -> list[Any]:
    """Thinking-on items of one split: "train" (seeded order, first TRAIN_CAP) or "val" (seeded order)."""
    from .reason import ReasonItem

    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    rec = _load(bench)
    ctx = {d["doc_id"]: d["context"] for d in rec["docs"]}
    rows = rec[split][:TRAIN_CAP] if split == "train" else rec[split]
    return [ReasonItem(id=r["id"], context=ctx[r["doc_id"]], question=r["question"], answer=r["answer"],
                       meta={"doc_id": r["doc_id"], "bench": bench, "split": split,
                             **({"group": r["group"]} if "group" in r else {})}) for r in rows]


def task_documents(bench: str, split: str) -> list[tuple[str, str]]:
    """(doc_id, prefill text) of EVERY document of the split (train: all train documents, not only those of the
    capped item list), sorted by doc_id. The text is what A prefills (:func:`prefill_text`)."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    rec = _load(bench)
    docs = rec.get("stage1_docs", rec["docs"])  # DevEval: per file its longest item context (kvt.gen_deveval)
    return sorted((d["doc_id"], prefill_text(d["context"])) for d in docs if d["split"] == split)


# ---------------------------------------------------------------- stats

def stats(bench: str) -> dict[str, Any]:
    rec = _load(bench)
    docs = {d["doc_id"]: d for d in rec["docs"]}
    tr_docs = [d for d in rec["docs"] if d["split"] == "train"]
    va_docs = [d for d in rec["docs"] if d["split"] == "val"]
    ekeys = eval_doc_keys(bench)
    overlap = sum(bool(set(doc_keys(d["context"])) & ekeys) for d in rec["docs"])
    tr_vs_va = bool({d["doc_id"] for d in tr_docs} & {d["doc_id"] for d in va_docs})
    used = min(len(rec["train"]), TRAIN_CAP)
    # max thinking-on prompt (prefill span + question + assistant header) over the trace items -> the trace batch
    from .reason import NO_THINK, TAIL, auto_batch

    count = _tokenizer_count()
    nothink = nothink_budget(bench)  # thinking off: the eval's template (empty think block) and the bench's budget
    tail = TAIL + (NO_THINK if nothink else "")
    max_prompt = max(docs[r["doc_id"]]["tokens"] + count(r["question"].strip() + tail)
                     for r in rec["train"][:TRAIN_CAP] + rec["val"])
    trace_batch = auto_batch("8B", None, pad_to=max_prompt, max_new=nothink or 4096, gpu_bytes=H200_BYTES)
    return {"bench": bench, "eval_bench": rec["eval_bench"], "train_items": len(rec["train"]), "train_used": used,
            "train_docs": len(tr_docs), "train_tokens": sum(d["tokens"] for d in tr_docs),
            "val_items": len(rec["val"]), "val_docs": len(va_docs), "val_tokens": sum(d["tokens"] for d in va_docs),
            "max_doc_tokens": max(d["tokens"] for d in rec["docs"]), "eval_overlap_docs": overlap,
            "train_val_doc_overlap": tr_vs_va, "passes_per_item_at_cap": round(TRAIN_CAP / used, 2),
            "dropped_eval_overlap_docs": len(rec["dropped_eval_overlap_docs"]),
            "dropped_too_long_docs": len(rec["dropped_too_long_docs"]),
            "train_docs_in_capped_items": len({r["doc_id"] for r in rec["train"][:TRAIN_CAP]}),
            "val_docs_ids": [d["doc_id"] for d in va_docs] if bench == "longhealth" else None,
            "items_missing_doc": sum(r["doc_id"] not in docs for r in rec["train"] + rec["val"]),
            "max_prompt_tokens": max_prompt, "trace_batch": trace_batch, "sha256": task_digest(bench)[:16],
            "nothink_budget": nothink, "doc_limit": max_doc_tokens(bench)}


# traces (sweep §3.2): B = 8B, thinking on, first 1,024 (+64) tokens of a 4,096-sized run (--alloc-new: P1.11). The
# batch is auto_batch at the ALLOCATED 4,096 budget on an H200 (--batch auto would size it for 1,088 -> too large).
H200_BYTES = 150.7e9
TRACE_CMD = ("python -m kvt.reason --bench {b}_task_{s} --prefill 1.7B --decode 8B --arms B --examples {n} "
             "--max-new 1088 --alloc-new 4096 --seed 0 --batch {nb}")
# thinking-off task benches (1014 gen): B's RESPONSES at the bench's first-pass budget, all items, no retry (truncated
# responses are kept as targets); --batch auto sizes the slots for exactly this budget
TRACE_CMD_NOTHINK = ("python -m kvt.reason --bench {b}_task_{s} --prefill 1.7B --decode 8B --arms B --examples {n} "
                     "--max-new {mx} --seed 0 --batch auto")


def trace_cmd(bench: str, split: str, n: int, nb: int) -> str:
    mx = nothink_budget(bench)
    if mx is not None:
        return TRACE_CMD_NOTHINK.format(b=bench, s=split, n=n, mx=mx)
    return TRACE_CMD.format(b=bench, s=split, n=n, nb=nb)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv else "stats"
    benches = argv or list(TASK_BENCHES)
    if cmd == "build":
        force = bool(os.environ.get("KVT_TASKDATA_FORCE"))
        for b in benches:
            build(b, force=force)
        return 0
    if cmd != "stats":
        raise SystemExit("usage: python -m kvt.taskdata build|stats [bench ...]")
    hdr = (f"{'bench':12s} {'eval bench':26s} {'train it':>8s} {'used':>5s} {'tr docs':>7s} {'tr tokens':>10s} "
           f"{'val it':>6s} {'val docs':>8s} {'max doc tok':>11s} {'eval ovl':>8s} {'passes':>6s}  §3.2 (items/docs/tok)")
    print(hdr)
    rows = []
    for b in benches:
        s = stats(b)
        rows.append(s)
        exp = EXPECTED.get(b, (0, 0, 0))  # user_* benches have no published §3.2 row
        print(f"{b:12s} {s['eval_bench']:26s} {s['train_items']:8d} {s['train_used']:5d} {s['train_docs']:7d} "
              f"{s['train_tokens']:10d} {s['val_items']:6d} {s['val_docs']:8d} {s['max_doc_tokens']:11d} "
              f"{s['eval_overlap_docs']:8d} {s['passes_per_item_at_cap']:6.2f}  ~{exp[0]}/~{exp[1]}/"
              f"{'~%.2fM' % (exp[2] / 1e6) if exp[2] else '-'}")
    print()
    for s in rows:
        b = s["bench"]
        tot_items, tot_docs = s["train_items"] + s["val_items"], s["train_docs"] + s["val_docs"]
        tot_tok = s["train_tokens"] + s["val_tokens"]
        ok = s["eval_overlap_docs"] == 0 and not s["train_val_doc_overlap"] and s["items_missing_doc"] == 0 \
            and s["max_doc_tokens"] <= s["doc_limit"]
        print(f"{b}: pool {tot_items} items / {tot_docs} docs / {tot_tok / 1e6:.3f}M tokens; dropped eval-overlap docs "
              f"{s['dropped_eval_overlap_docs']}, too-long docs {s['dropped_too_long_docs']}; capped train items span "
              f"{s['train_docs_in_capped_items']} docs; file sha {s['sha256']}; checks {'OK' if ok else 'FAILED'}"
              + (f"; val patients {s['val_docs_ids']}" if s["val_docs_ids"] else ""))
        print(f"  max prompt {s['max_prompt_tokens']} tokens -> trace batch {s['trace_batch']}\n  traces: "
              + trace_cmd(b, "train", s["train_used"], s["trace_batch"]) + "\n          "
              + trace_cmd(b, "val", s["val_items"], s["trace_batch"]))
    return 0


if __name__ == "__main__":
    import importlib

    rc = importlib.import_module("kvt.taskdata").main()  # the registered module (not this __main__ copy)
    sys.stdout.flush()
    os._exit(rc)  # HF download threads can hang interpreter exit
