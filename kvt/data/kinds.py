"""Stage-2 data kinds (``DataConfig.kind``; ext A1 #19): each kind's builder and the keys of its ``run_key``
``stage2_inputs`` (the upstream artifacts it is built from: what the planner must produce first). A new kind = one
schema arm + one entry here."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import NamedTuple

from kvt.data.examples import corpus_examples, selfstudy_examples, trace_examples
from kvt.train.base import Stage2Data

__all__ = ["DATA_KINDS", "DataKind", "stage2_inputs"]


class DataKind(NamedTuple):
    inputs: tuple[str, ...]
    build: Callable[..., Stage2Data]


DATA_KINDS: dict[str, DataKind] = {
    "selfstudy": DataKind(("answers", "prompts"), selfstudy_examples),   # answers None = student continuations
    "traces": DataKind(("train", "val"), trace_examples),                # result keys of the traces rows
    "corpus": DataKind(("docs",), corpus_examples),                      # tokens_sha of the corpus docs
}


def stage2_inputs(data: Stage2Data) -> dict[str, str | None]:
    """The ``run_key`` ``stage2_inputs`` of built data (its ``inputs_key`` JSON, keys checked against the kind)."""
    got = json.loads(data.inputs_key)
    if tuple(sorted(got)) != tuple(sorted(DATA_KINDS[data.kind].inputs)):
        raise ValueError(f"{data.kind} stage-2 data: inputs {sorted(got)} != {sorted(DATA_KINDS[data.kind].inputs)}")
    return got
