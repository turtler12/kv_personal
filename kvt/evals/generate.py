"""Generate mode: first pass at ``budget_first`` + out-of-budget retry at min(budget_retry, context_cap - prompt) (rows
``pass="retry"``, RNG salt = the first-pass budget), item sharding, retry merge. Owner: agent H. STUB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kvt.config.schema import EvalSpec
from kvt.evals.base import ArmId, BenchItem, ResultRow
from kvt.gen.base import Generator

_OWNER = "agent H: kvt/evals/generate.py"


def run_generate(spec: EvalSpec, arm: ArmId, items: Sequence[BenchItem], gen: Generator, *,
                 done: frozenset[str]) -> list[ResultRow]:
    raise NotImplementedError(_OWNER)


def merge_retry(rows: Mapping[str, ResultRow]) -> dict[str, ResultRow]:
    """item id -> the effective row (retry replaces an out-of-budget first pass)."""
    raise NotImplementedError(_OWNER)
