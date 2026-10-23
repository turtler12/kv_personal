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
  The context piece = every message before the final ask as a plain ``User:`` / ``Assistant:`` transcript (one
  document a source can prefill; OpenAI sends real chat turns), the question piece = the final ask. ``gold`` = the
  reference answer, ``meta["prefix"]`` = the random string it must start with.

Neither bench filters by length (``kvt.evals.lengths``: items beyond a window are counted, never run).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import GlobalsConfig

__all__ = ["LONGCTX_PIN", "MRCR_DIR", "RULER_DIR", "MrcrBench", "RulerBench", "build_pin", "round_robin_cells"]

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


def pin_file(rel: str):  # noqa: ANN201 - a Path
    p = paths.hot(f"{paths.data_rel(LONGCTX_PIN)}/{rel}")
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: data pin {LONGCTX_PIN!r} lacks {rel} (restore the pin; evals never "
                                f"fetch)")
    return p


def round_robin_cells(cells: dict[tuple[object, ...], list[Record]], salt: str, per_cell: int) -> list[Record]:
    """``per_cell`` records of every cell (sha256(salt NUL id) order within it), round-robin over the sorted cells."""
    ranked = {c: sorted(rs, key=lambda r: salted_sha(salt, r.id))[:per_cell] for c, rs in cells.items()}
    order = sorted(ranked)
    return [ranked[c][k] for k in range(per_cell) for c in order if k < len(ranked[c])]


@dataclass
class RulerBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        import pyarrow.parquet as pq

        cells: dict[tuple[object, ...], list[Record]] = {}
        for length in RULER_LENGTHS:
            rows = pq.read_table(pin_file(f"{RULER_DIR}/{length}/test-00000-of-00001.parquet")).to_pylist()
            seen: dict[str, int] = {}
            for r in rows:
                task = str(r["task"])
                j = seen[task] = seen.get(task, -1) + 1
                rid = f"{length}-{task}-{j}"
                cells.setdefault((length, task), []).append(Record(
                    id=rid, doc=f"document:{rid}",
                    fields={"context": r["context"], "question": r["question"].strip(),
                            "answer_prefix": r["answer_prefix"].strip()},
                    gold=json.dumps([str(a) for a in r["answer"]]),
                    meta={"task": task, "category": RULER_CATEGORY[task], "length": str(length),
                          "max_new_tokens": str(r["max_new_tokens"])}))
        return round_robin_cells(cells, "ruler-v1", int(self.limits(rules)["per_cell"]))


def mrcr_bin(n_chars: int) -> int:
    """0..7 = OpenAI's token bins 4k-8k ... 512k-1M, estimated at 4 characters per token."""
    return min(7, max(0, math.floor(math.log2(max(n_chars / 4, 4096) / 4096))))


def mrcr_transcript(messages: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages)


@dataclass
class MrcrBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        import pyarrow.parquet as pq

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
                              fields={"transcript": mrcr_transcript(msgs[:-1]), "ask": msgs[-1]["content"].strip()}))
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


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["build"]:
        raise SystemExit("usage: python -m kvt.evals.benches.longctx build")
    build_pin()
