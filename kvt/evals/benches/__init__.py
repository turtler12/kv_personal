"""The kept benchmark loaders (hellaswag, piqa, arc, zebralogic(+cot), quality_d50q10, contractnli_d50q10,
bamboo_paperqa_16k, longhealth_test, longbench2_28k, deveval, qmsum, math500, bcb; task splits for the 1013 task
benches), each a ``kvt.evals.base.Bench``. Owner: agent H (phase 2). STUB."""

from __future__ import annotations

from kvt.evals.base import Bench

BENCHES: dict[str, Bench] = {}


def bench(name: str) -> Bench:
    raise NotImplementedError("agent H: kvt/evals/benches")
