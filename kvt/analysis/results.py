"""The one result reader: exact paths from (EvalSpec, ArmId, declared backend) (no globbing), retry merge, score join
(unscored = pending), doc clusters. Owner: agent I (phase 2). STUB."""

from __future__ import annotations

from dataclasses import dataclass

from kvt.config.schema import EvalSpec
from kvt.evals.base import ArmId

_OWNER = "agent I: kvt/analysis/results.py"


@dataclass(frozen=True)
class ArmValues:
    values: dict[str, float]        # item id -> correct / score
    clusters: dict[str, str]        # item id -> doc
    pending: int                    # wanted items without a (scored) row
    env: dict[str, list[str]]       # provenance values seen (gpu, tf, torch, backend, code)


def values(spec: EvalSpec, arm: ArmId, *, n: int) -> ArmValues:
    raise NotImplementedError(_OWNER)
