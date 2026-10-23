"""Synthetic long-context benches (data pin ``eval-longctx``, parquet files as published, never fetched by an eval):

* **RULER** (``ruler``; Hsieh et al., 2024) = ``simonjegou/ruler`` @ 24adceac8a0e (the NVIDIA kvpress RULER set: 13
  tasks x 500 items at 4k, 8k and 16k context; ``context`` / ``question`` already split, ``answer`` = the reference
  strings). Eval set = ``per_cell`` (``globals [benches.ruler]``, 10) items of every (length, task) cell, 390, in sha256("ruler-v1" NUL id) order within a cell and
  round-robin over the cells (sorted by length, task), so any prefix spreads over every task and length; ids
  ``<length>-<task>-<row of that task in the file>``. The question piece = the question + the set's answer prefix.
* **MRCR** (``mrcr``; OpenAI MRCR, Gemini MRCR style) = ``openai/mrcr`` @ f4c69fae7cf8 (2,400 multi-turn
  conversations, 2 / 4 / 8 needles). Eval set = ``per_cell`` (``[benches.mrcr]``, 10) items of every (needles, length
  bin) cell, 240, ordered like RULER;
  the bin = OpenAI's power-of-two token bins (4k-8k ... 512k-1M) estimated from the prompt's characters (4 per token).
  Every message before the final ask is a REAL prior chat turn (``Record.history``: rendered in each decoding model's
  own chat format, the mapped piece; lily-merge decision 6d, loader version v2 -- v1 flattened them into a plain
  ``User:`` / ``Assistant:`` transcript), the question piece = the final ask (a new user turn, native). ``gold`` = the
  reference answer, ``meta["prefix"]`` = the random string it must start with.
* **Generated RULER** (``ruler_gen``) = the same 13 RULER tasks generated in a pair's OWN tokenizer by NVIDIA/RULER
  @ c3f5e3b4f87f ``prepare.py`` (``scripts/ruler_generate.sh``; template ``base``, seed 42) at max_seq_length =
  window - 192, so prompt + the 128-token budget fit the window; converted to the simonjegou schema by
  :func:`build_ruler_pin` (context / question split as kvpress' ``create_huggingface_dataset.py``; ``answer_prefix`` =
  RULER's own field). Its data pin, directory, windows and item salt are the bench's ``globals [benches.ruler_gen]``
  table (``pin`` / ``dir`` / ``windows`` / ``salt``; today the Mistral-Medium-3.5-128B set, eval ``ruler_mistral``);
  loader, ids (``<window>-<task>-<row>``), round-robin order and scorer as ``ruler``.

* **RULER task subsets** (``ruler_vt``) = the published RULER set (pin, ids, salt and round-robin rule as ``ruler``)
  restricted to the tasks its ``globals [benches.<name>]`` table lists (``tasks``), ``per_cell`` from that table: today
  variable tracking only (``vt``, 30 per length = 90 items, eval ``ruler_vt``: the multi-hop thinking-on test). Its
  first ``[benches.ruler] per_cell`` items of a cell are exactly ``ruler``'s items of that cell (same salt, same sort).

No bench filters by length (``kvt.evals.lengths``: items beyond a window are counted, never run).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig

__all__ = ["LONGCTX_PIN", "MRCR_DIR", "RULER_DIR", "MrcrBench", "RulerBench", "build_pin", "build_ruler_pin",
           "round_robin_cells", "ruler_set", "ruler_tasks",
           "split_ruler_input"]

LONGCTX_PIN = "eval-longctx"
RULER_DIR = "ruler/24adceac8a0e"
RULER_LENGTHS = (4096, 8192, 16384)
RULER_CATEGORY = {**{t: "retrieval" for t in ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
                                             "niah_multikey_2", "niah_multikey_3", "niah_multivalue",
                                             "niah_multiquery")},
                  "vt": "multi-hop tracing", "cwe": "aggregation", "fwe": "aggregation", "qa_1": "QA", "qa_2": "QA"}
"""RULER's four task categories (Hsieh et al., 2024, section 3): the plot splits the eval by them (``plot_split``)."""
MRCR_DIR = "mrcr/f4c69fae7cf8"
MRCR_FILES = tuple(f"{k}needle/{k}needle_{i}.parquet" for k in (2, 4, 8) for i in (0, 1))


def pin_file(rel: str, pin: str = LONGCTX_PIN):  # noqa: ANN201 - a Path
    p = paths.hot(f"{paths.data_rel(pin)}/{rel}")
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: data pin {pin!r} lacks {rel} (restore the pin; evals never fetch)")
    return p


def round_robin_cells(cells: dict[tuple[object, ...], list[Record]], salt: str, per_cell: int) -> list[Record]:
    """``per_cell`` records of every cell (sha256(salt NUL id) order within it), round-robin over the sorted cells."""
    ranked = {c: sorted(rs, key=lambda r: salted_sha(salt, r.id))[:per_cell] for c, rs in cells.items()}
    order = sorted(ranked)
    return [ranked[c][k] for k in range(per_cell) for c in order if k < len(ranked[c])]


def ruler_set(limits: Mapping[str, object]) -> tuple[str, str, tuple[int, ...], str]:
    """(data pin, directory, lengths, item salt) of a RULER bench: its limits table's ``pin`` / ``dir`` / ``windows``
    / ``salt`` when it names a pin (a generated set), else the published simonjegou set (``ruler``)."""
    if "pin" not in limits:
        salt = "ruler-v1"
        return LONGCTX_PIN, RULER_DIR, RULER_LENGTHS, salt
    windows = limits["windows"]
    if not isinstance(windows, tuple) or not windows:
        raise ValueError(f"RULER set {limits['pin']!r}: 'windows' must be a non-empty list of token counts")
    return str(limits["pin"]), str(limits["dir"]), tuple(int(w) for w in windows), str(limits["salt"])


@dataclass
class RulerBench(BenchBase):
    """A RULER set in the simonjegou layout, ``<dir>/<length>/test-00000-of-00001.parquet`` of a data pin, chosen by
    :func:`ruler_set` from the bench's limits (module doc)."""

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        import pyarrow.parquet as pq

        limits = self.limits(rules)
        pin, ruler_dir, lengths, salt = ruler_set(limits)
        tasks = ruler_tasks(limits)
        cells: dict[tuple[object, ...], list[Record]] = {}
        for length in lengths:
            rows = pq.read_table(pin_file(f"{ruler_dir}/{length}/test-00000-of-00001.parquet", pin)).to_pylist()
            seen: dict[str, int] = {}
            for r in rows:
                task = str(r["task"])
                j = seen[task] = seen.get(task, -1) + 1
                if tasks is not None and task not in tasks:
                    continue
                rid = f"{length}-{task}-{j}"
                cells.setdefault((length, task), []).append(Record(
                    id=rid, doc=f"document:{rid}",
                    fields={"context": r["context"], "question": r["question"].strip(),
                            "answer_prefix": r["answer_prefix"].strip()},
                    gold=json.dumps([str(a) for a in r["answer"]]),
                    meta={"task": task, "category": RULER_CATEGORY[task], "length": str(length),
                          "max_new_tokens": str(r["max_new_tokens"])}))
        if tasks is not None and {t for _, t in cells} != set(tasks):
            raise ValueError(f"{self.name}: tasks {sorted(tasks)} but the set holds {sorted({t for _, t in cells})}")
        return round_robin_cells(cells, salt, int(limits["per_cell"]))


def ruler_tasks(limits: Mapping[str, object]) -> frozenset[str] | None:
    """The RULER tasks a bench keeps (its limits table's ``tasks``: comma-separated task names, since a globals
    setting holds no string list), None = every task (``ruler``, ``ruler_gen``)."""
    if "tasks" not in limits:
        return None
    raw = limits["tasks"]
    tasks = [t.strip() for t in raw.split(",")] if isinstance(raw, str) else []
    if not tasks or any(t not in RULER_CATEGORY for t in tasks):
        raise ValueError(f"RULER 'tasks' must be comma-separated names of {sorted(RULER_CATEGORY)}, got {raw!r}")
    return frozenset(tasks)


def mrcr_bin(n_chars: int) -> int:
    """0..7 = OpenAI's token bins 4k-8k ... 512k-1M, estimated at 4 characters per token."""
    return min(7, max(0, math.floor(math.log2(max(n_chars / 4, 4096) / 4096))))


@dataclass
class MrcrBench(BenchBase):
    version: str = "v2"          # v2: the history as real chat turns (v1: a flattened plain transcript)

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        import pyarrow.parquet as pq

        from kvt.models.chat import Message

        keys = ("n_needles", "n_chars", "random_string_to_prepend", "desired_msg_index", "total_messages")
        cells: dict[tuple[object, ...], list[Record]] = {}
        where: dict[str, tuple[str, int]] = {}
        for f in MRCR_FILES:     # metadata first: only the sampled conversations are read whole
            meta = pq.read_table(pin_file(f"{MRCR_DIR}/{f}"), columns=list(keys)).to_pylist()
            for i, m in enumerate(meta):
                rid = f"{f.split('/')[1].removesuffix('.parquet')}-{i}"
                where[rid] = (f, i)
                cells.setdefault((int(m["n_needles"]), mrcr_bin(int(m["n_chars"]))), []).append(Record(
                    id=rid, doc=f"document:{rid}", fields={},
                    meta={"needles": str(m["n_needles"]), "n_chars": str(m["n_chars"]),
                          "prefix": str(m["random_string_to_prepend"]), "bin": str(mrcr_bin(int(m["n_chars"])))}))
        picked = round_robin_cells(cells, "mrcr-v1", int(self.limits(rules)["per_cell"]))
        by_file: dict[str, list[int]] = {}
        for r in picked:
            by_file.setdefault(where[r.id][0], []).append(where[r.id][1])
        full: dict[str, dict[str, Any]] = {}
        for f, idx in by_file.items():
            t = pq.read_table(pin_file(f"{MRCR_DIR}/{f}"), columns=["prompt", "answer"]).take(sorted(idx)).to_pylist()
            for i, row in zip(sorted(idx), t, strict=True):
                full[f"{f.split('/')[1].removesuffix('.parquet')}-{i}"] = row
        out = []
        for r in picked:
            row = full[r.id]
            msgs = json.loads(row["prompt"])
            if msgs[-1]["role"] != "user":
                raise ValueError(f"mrcr {r.id}: the last message is not the user's ask")
            out.append(Record(id=r.id, doc=r.doc, meta=r.meta, gold=str(row["answer"]),
                              fields={"ask": msgs[-1]["content"].strip()},
                              history=tuple(Message.of({"role": m["role"], "content": m["content"]})
                                            for m in msgs[:-1])))
        return out


# ------------------------------------------------------------------------------------------------- the data pin
RULER_REPO = ("simonjegou/ruler", "24adceac8a0e6532936e8d721cd9e9084d2e4686")
MRCR_REPO = ("openai/mrcr", "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d")


def build_pin() -> None:
    """Download the pinned parquet files into ``<hot>/data/eval-longctx`` and write its ``MANIFEST.json`` (size +
    sha256 per file, provenance); then ``kvt push data/eval-longctx`` copies it to durable. Network: the HF Hub."""
    import hashlib
    import shutil
    import time

    from huggingface_hub import hf_hub_download

    from kvt.store.atomic import write_json_atomic

    root = paths.hot(paths.data_rel(LONGCTX_PIN))
    wanted = [(RULER_REPO, f"{L}/test-00000-of-00001.parquet", f"{RULER_DIR}/{L}/test-00000-of-00001.parquet")
              for L in RULER_LENGTHS] + [(MRCR_REPO, f, f"{MRCR_DIR}/{f}") for f in MRCR_FILES]
    files = []
    for (repo, rev), src, rel in wanted:
        dst = root / rel
        if not dst.is_file():
            got = hf_hub_download(repo, src, repo_type="dataset", revision=rev)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, dst)
        h = hashlib.sha256()
        with open(dst, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        files.append({"path": rel, "sha256": h.hexdigest(), "size": dst.stat().st_size})
        print(rel, files[-1]["size"], files[-1]["sha256"][:16], flush=True)
    write_json_atomic(root / "MANIFEST.json", {
        "pin": LONGCTX_PIN, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files,
        "source": "huggingface.co datasets", "provenance": {
            "ruler": {"repo": RULER_REPO[0], "revision": RULER_REPO[1]},
            "mrcr": {"repo": MRCR_REPO[0], "revision": MRCR_REPO[1]},
            "builder": "python -m kvt.evals.benches.longctx build"}})



# ---------------------------------------------------------------- a generated RULER pin (NVIDIA/RULER, not fetched)
RULER_COMMIT = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
RULER_MAX_NEW = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}
"""RULER's ``tokens_to_generate`` per task family (``scripts/data/synthetic/constants.py``; kvpress MAX_NEW_TOKENS)."""
RULER_QUESTION = {"niah": r"What (?:is|are all) the special magic",
                  "vt": r"Question: Find all variables that are assigned the value",
                  "cwe": r"Question: What are the 10 most common words in the above list\?",
                  "fwe": r"Question: Do not provide any explanation\.",
                  "qa": r"Answer the question based on the given documents\."}
"""Where the question starts (its LAST match): kvpress ``create_huggingface_dataset.py`` QUESTION_PATTERNS, the split
the simonjegou set used."""
RULER_SOURCES = {
    "PaulGrahamEssays.json": "RULER json/download_paulgraham_essay.py (gkamradt/LLMTest_NeedleInAHaystack + "
                             "paulgraham.com, fetched 2026-10-23)",
    "squad.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
    "hotpotqa.json": "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/"
                     "7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
    "english_words.json": f"https://media.githubusercontent.com/media/NVIDIA/RULER/{RULER_COMMIT}/scripts/data/"
                          "synthetic/json/english_words.json (git-lfs oid sha256 affcd6d4...)"}
"""The generator's inputs (copied into the pin's ``sources/``) and where ``scripts/ruler_generate.sh`` got them."""
RULER_GEN_DEPS = {"wonderwords": "2.2.0", "tenacity": "9.1.2", "html2text": "2025.4.15", "beautifulsoup4": "4.13.4",
                  "soupsieve": "2.7", "scipy": "1.16.2"}


def split_ruler_input(task: str, text: str) -> tuple[str, str]:
    """(context, question) of a RULER ``input`` (the prompt without its answer prefix): the question starts at the
    last match of the task family's :data:`RULER_QUESTION` pattern."""
    import re

    hits = list(re.finditer(RULER_QUESTION[task.split("_")[0]], text))
    if not hits:
        raise ValueError(f"ruler {task}: no question in the input")
    i = hits[-1].start()
    return text[:i], text[i:]


def build_ruler_pin(bench: str, work: str, tokenizer_dir: str, tokenizer_id: str, tokenizer_revision: str, *,
                    num_samples: int = 10) -> None:
    """Convert the RULER ``prepare.py`` output of ``scripts/ruler_generate.sh`` (``<work>/out/<window>/<task>/
    validation.jsonl``) into the data pin that ``globals [benches.<bench>]`` names (``pin`` / ``dir`` / ``windows``):
    one simonjegou-schema parquet per window (rows grouped by task in :data:`RULER_CATEGORY` order, RULER's order
    within a task), the generator inputs under ``sources/`` and ``MANIFEST.json`` (size + sha256 per file, provenance
    incl. the tokenizer files' sha256, RULER's own token counts per cell). Refuses a cell without exactly
    ``num_samples`` rows, an unsplittable input or an empty answer prefix / answer list."""
    import hashlib
    import shutil
    import time
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kvt.config.load import load_globals
    from kvt.store.atomic import write_json_atomic

    pin, ruler_dir, windows, _ = ruler_set(load_globals().bench(bench))
    if pin == LONGCTX_PIN:
        raise ValueError(f"globals [benches.{bench}] names no generated pin")
    src, tokdir = Path(work), Path(tokenizer_dir)
    root = paths.hot(paths.data_rel(pin))
    schema = pa.schema([("context", pa.string()), ("question", pa.string()), ("answer_prefix", pa.string()),
                        ("answer", pa.list_(pa.string())), ("task", pa.string()), ("max_new_tokens", pa.int64())])

    def sha(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest()

    files, cells = [], {}
    for window in windows:
        cols: dict[str, list[object]] = {n: [] for n in schema.names}
        for task in RULER_CATEGORY:
            rows = [json.loads(line) for line in (src / "out" / str(window) / task / "validation.jsonl")
                    .read_text().splitlines() if line.strip()]
            if len(rows) != num_samples:
                raise ValueError(f"ruler {window}/{task}: {len(rows)} rows, want {num_samples}")
            for r in rows:
                context, question = split_ruler_input(task, r["input"])
                prefix, answer = r["answer_prefix"].strip(), [str(a) for a in r["outputs"]]
                if not prefix or not answer:
                    raise ValueError(f"ruler {window}/{task} row {r['index']}: empty answer prefix or answer")
                for k, v in (("context", context), ("question", question), ("answer_prefix", prefix),
                             ("answer", answer), ("task", task),
                             ("max_new_tokens", RULER_MAX_NEW[task.split("_")[0]])):
                    cols[k].append(v)
            ruler_len = [int(r["length"]) for r in rows]
            cells[f"{window}/{task}"] = {"rows": len(rows), "ruler_length_min": min(ruler_len),
                                         "ruler_length_max": max(ruler_len)}
        rel = f"{ruler_dir}/{window}/test-00000-of-00001.parquet"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols, schema=schema), root / rel)
        files.append(rel)
    for name in RULER_SOURCES:
        (root / "sources").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "sources" / name, root / "sources" / name)
        files.append(f"sources/{name}")
    listed = [{"path": rel, "sha256": sha(root / rel), "size": (root / rel).stat().st_size} for rel in files]
    for f in listed:
        print(f["path"], f["size"], f["sha256"][:16], flush=True)
    write_json_atomic(root / "MANIFEST.json", {
        "pin": pin, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": listed,
        "source": "generated (NVIDIA/RULER prepare.py, CPU)", "bench": bench, "cells": cells, "provenance": {
            "ruler": {"repo": "https://github.com/NVIDIA/RULER", "commit": RULER_COMMIT,
                      "command": "scripts/data/prepare.py --benchmark synthetic --tokenizer_type hf "
                                 "--model_template_type base --random_seed 42 --num_samples "
                                 f"{num_samples} --max_seq_length <window - 192>",
                      "tasks": list(RULER_CATEGORY), "windows": list(windows),
                      "max_seq_length": "window - 192 (RULER counts the template-filled prompt incl. its answer "
                                        "prefix + the task's tokens_to_generate; no BOS, no chat format)",
                      "random_seed": 42, "env": {"PYTHONHASHSEED": "0"}, "deps": RULER_GEN_DEPS,
                      "patch": "scripts/ruler_qa_floor.patch: qa.py's haystack shrink stops at the question's own "
                               "documents (upstream steps below them and loops forever: HotpotQA at window 4096); "
                               "output unchanged wherever upstream terminates"},
            "tokenizer": {"id": tokenizer_id, "revision": tokenizer_revision,
                          "files_sha256": {p.name: sha(p) for p in sorted(tokdir.glob("tokenizer*.json"))}},
            "sources": RULER_SOURCES,
            "split": "context / question at the last RULER_QUESTION match (kvpress create_huggingface_dataset.py); "
                     "answer_prefix = RULER's answer_prefix field, stripped; max_new_tokens = RULER tokens_to_generate",
            "generator": f"scripts/ruler_generate.sh <work> <tokenizer_dir> <jobs> {num_samples}",
            "builder": f"python -m kvt.evals.benches.longctx build-ruler {bench} <work> <tokenizer_dir> "
                       f"{tokenizer_id} {tokenizer_revision}"}})


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["build"]:
        build_pin()
    elif sys.argv[1:2] == ["build-ruler"] and len(sys.argv) == 7:
        build_ruler_pin(*sys.argv[2:7])
    else:
        raise SystemExit("usage: python -m kvt.evals.benches.longctx build | build-ruler <bench> <work> "
                         "<tokenizer_dir> <tokenizer_id> <tokenizer_revision>")
