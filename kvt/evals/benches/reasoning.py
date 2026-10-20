"""ZebraLogic (letter answers; the ``zebralogic`` / ``zebralogic_cot`` evals differ only in their templates) and
MATH-500 (free text, scored by ``math500``).

ZebraLogic (old ``reason_benches._zebra_items``): WildEval/ZebraLogic mc_mode test, the Medium + Large grid sizes, ONE
question per puzzle (the question with the smallest sha256("zebra" NUL id)), items in sha256("zebra-items" NUL id)
order; ``doc`` = ``puzzle:<puzzle id>``. MATH-500 (old ``gen_math500.eval_items``): HuggingFaceH4/MATH-500
``test.jsonl`` (``n`` rows, ``globals [benches.math500]``), items in sha256("math500-v1" NUL unique_id) order;
``doc`` = ``document:<unique_id>``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import GlobalsConfig

__all__ = ["MATH500_FILE", "ZEBRA_FILE", "Math500Bench", "ZebraBench"]

ZEBRA_FILE = "reason/WildEval__ZebraLogic/0a473f5a0054/mc_mode/test-00000-of-00001.parquet"   # rev 0a473f5a0054...
ZEBRA_SIZES = frozenset({"3x4", "3x5", "3x6", "4x3", "4x4", "4x5", "4x6", "5x2", "5x3", "5x4", "6x2", "6x3"})
MATH500_FILE = "reason/HuggingFaceH4__MATH-500/6e4ed1a2a79a/test.jsonl"                     # rev 6e4ed1a2a79a...


def _size(row_id: str) -> str:
    m = re.search(r"test-(\d+x\d+)-", row_id)
    if m is None:
        raise ValueError(f"ZebraLogic id {row_id!r} has no grid size")
    return m.group(1)


@dataclass
class ZebraBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        by_puzzle: dict[str, dict] = {}
        for r in sources.parquet_rows(ZEBRA_FILE):
            if _size(r["id"]) not in ZEBRA_SIZES:
                continue
            p = r["id"].split("#")[0]
            if p not in by_puzzle or salted_sha("zebra", r["id"]) < salted_sha("zebra", by_puzzle[p]["id"]):
                by_puzzle[p] = r
        recs = []
        for p, r in by_puzzle.items():
            choices = tuple(str(c) for c in r["choices"])
            recs.append(Record(id=r["id"], doc=f"puzzle:{p}", fields={"puzzle": r["puzzle"].rstrip(),
                                                                       "question": r["question"]},
                               options=choices, gold=choices.index(r["answer"]),
                               meta={"size": _size(r["id"]), "n_choices": str(len(choices))}))
        return sorted(recs, key=lambda r: salted_sha("zebra-items", r.id))


@dataclass
class Math500Bench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        n = self.limits(rules)["n"]
        rows = [json.loads(ln) for ln in sources.raw_text(MATH500_FILE).splitlines() if ln.strip()]
        if len(rows) != n or len({r["unique_id"] for r in rows}) != n:
            raise RuntimeError(f"MATH-500: {len(rows)} rows, expected {n} with unique ids")
        return [Record(id=r["unique_id"], doc=f"document:{r['unique_id']}", fields={"problem": r["problem"].strip()},
                       gold=str(r["answer"]), meta={"subject": str(r["subject"]), "level": str(r["level"])})
                for r in sorted(rows, key=lambda r: salted_sha("math500-v1", r["unique_id"]))]
