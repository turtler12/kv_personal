"""ZebraLogic (letter answers; ``zebralogic`` / ``zebralogic_cot`` differ only in templates) and MATH-500 (free text,
``math500`` scorer).

ZebraLogic: one question per puzzle over every grid size, items in sha256("zebra-items" NUL id) order. MATH-500: the
first ``n`` rows in sha256("math500-v1" NUL unique_id) order."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig

__all__ = ["MATH500_FILE", "ZEBRA_FILE", "Math500Bench", "ZebraBench", "zebra_bucket"]

ZEBRA_FILE = "reason/WildEval__ZebraLogic/0a473f5a0054/mc_mode/test-00000-of-00001.parquet"
MATH500_FILE = "reason/HuggingFaceH4__MATH-500/6e4ed1a2a79a/test.jsonl"


def _size(row_id: str) -> str:
    m = re.search(r"test-(\d+x\d+)-", row_id)
    if m is None:
        raise ValueError(f"ZebraLogic id {row_id!r} has no grid size")
    return m.group(1)


def zebra_bucket(size: str) -> str:
    """ZebraLogic difficulty group of an ``NxM`` grid by search space (N!)^M: small < 1e3 <= medium < 1e6 <= large
    < 1e10 <= xlarge (Lin et al., 2025, section 2.5)."""
    n, m = map(int, size.split("x"))
    space = math.factorial(n) ** m
    return "small" if space < 10**3 else "medium" if space < 10**6 else "large" if space < 10**10 else "xlarge"


@dataclass
class ZebraBench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        by_puzzle: dict[str, dict] = {}
        for r in sources.parquet_rows(ZEBRA_FILE):
            p = r["id"].split("#")[0]
            if p not in by_puzzle or salted_sha("zebra", r["id"]) < salted_sha("zebra", by_puzzle[p]["id"]):
                by_puzzle[p] = r
        recs = []
        for p, r in by_puzzle.items():
            choices = tuple(str(c) for c in r["choices"])
            recs.append(Record(id=r["id"], doc=f"puzzle:{p}", fields={"puzzle": r["puzzle"].rstrip(),
                                                                       "question": r["question"]},
                               options=choices, gold=choices.index(r["answer"]),
                               meta={"size": _size(r["id"]), "bucket": zebra_bucket(_size(r["id"])),
                                     "n_choices": str(len(choices))}))
        return sorted(recs, key=lambda r: salted_sha("zebra-items", r.id))


@dataclass
class Math500Bench(BenchBase):
    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        n = self.limits(rules)["n"]
        rows = [json.loads(ln) for ln in sources.raw_text(MATH500_FILE).splitlines() if ln.strip()]
        if len(rows) != n or len({r["unique_id"] for r in rows}) != n:
            raise RuntimeError(f"MATH-500: {len(rows)} rows, expected {n} with unique ids")
        return [Record(id=r["unique_id"], doc=f"document:{r['unique_id']}", fields={"problem": r["problem"].strip()},
                       gold=str(r["answer"]), meta={"subject": str(r["subject"]), "level": str(r["level"])})
                for r in sorted(rows, key=lambda r: salted_sha("math500-v1", r["unique_id"]))]
