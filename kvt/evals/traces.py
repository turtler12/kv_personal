"""The ``traces`` protocol: receiver native rows on a bench's task train / val splits (budget rule, no retry, seed 0,
thinking per bench, ids kept), and the reader that hands them to ``data/examples`` (looped rows dropped, a missing
trace is an error). Owner: agent H. STUB."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from kvt.config.schema import EvalSpec, ModelSpec
from kvt.evals.base import ResultRow

_OWNER = "agent H: kvt/evals/traces.py"


def load_traces(spec: EvalSpec, receiver: ModelSpec, part: Literal["task_train", "task_val"], *,
                n: int) -> Sequence[ResultRow]:
    raise NotImplementedError(_OWNER)
