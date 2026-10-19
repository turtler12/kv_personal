"""Paired doc-clustered ClusterBoot, bit-compatible with ``tools/reason_ci.py`` (seed 0, same cluster order, same
n_boot), and paired differences. Owner: agent I (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_OWNER = "agent I: kvt/analysis/stats.py"


@dataclass(frozen=True)
class Stat:
    n: int
    mean: float
    lo: float
    hi: float
    items_sha: str


class ClusterBoot:
    def __init__(self, items: Sequence[str], clusters: Mapping[str, str], *, n_boot: int, seed: int = 0) -> None:
        raise NotImplementedError(_OWNER)

    def mean_ci(self, values: Mapping[str, float]) -> Stat:
        raise NotImplementedError(_OWNER)

    def diff_ci(self, a: Mapping[str, float], b: Mapping[str, float]) -> Stat:
        raise NotImplementedError(_OWNER)
