"""The kept benchmark loaders, each a ``kvt.evals.base.Bench`` (DECISIONS #8 + PLAN: what the plots of record, their
arms and the task maps / controls use):

=====================  ======  ==========================================================================
bench                  kind    task split file (``taskdata/<task>-v1.json``)
=====================  ======  ==========================================================================
hellaswag, piqa,       letter  -
arc_challenge
quality_d50q10         letter  quality
contractnli_d50q10     letter  contractnli
bamboo_paperqa_16k     letter  bamboo
longhealth_test        letter  longhealth (the 8 train / 2 val patients)
longbench2_28k         letter  longbench2
zebralogic             letter  zebralogic
zebralogic_cot         letter  -  (the zebralogic items, think-then-answer instruction)
deveval                free    deveval
qmsum                  free    qmsum
math500                free    math500
bcb                    free    bcb
=====================  ======  ==========================================================================

Prompt texts live in ``configs/evals/prompts/templates.toml``; data pins in :mod:`kvt.evals.benches.sources`.
"""

from __future__ import annotations

from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, DevEvalBench, QmsumBench
from kvt.evals.benches.options import option_benches
from kvt.evals.benches.reasoning import Math500Bench, ZebraBench

__all__ = ["BENCHES", "bench", "names"]

BENCHES: dict[str, BenchBase] = {}


def _register() -> None:
    for b in (*option_benches(),
              ZebraBench(name="zebralogic", kind="letter", task="zebralogic"),
              ZebraBench(name="zebralogic_cot", kind="letter"),
              DevEvalBench(name="deveval", kind="free", task="deveval"),
              QmsumBench(name="qmsum", kind="free", task="qmsum", uses_filter=True),
              Math500Bench(name="math500", kind="free", task="math500"),
              BcbBench(name="bcb", kind="free", task="bcb")):
        BENCHES[b.name] = b


def names() -> tuple[str, ...]:
    if not BENCHES:
        _register()
    return tuple(BENCHES)


def bench(name: str) -> BenchBase:
    """The bench ``name`` (built once per process; its templates are read at first use)."""
    if not BENCHES:
        _register()
    if name not in BENCHES:
        raise KeyError(f"unknown bench {name!r} (kept: {sorted(BENCHES)})")
    return BENCHES[name]
