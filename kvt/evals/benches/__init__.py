"""The bench registry: every kept benchmark loader, a ``kvt.evals.base.Bench`` (DECISIONS #8 + PLAN: what the plots
of record, their arms and the task maps / controls use). A new bench = a loader + one entry here; its evals' prompt
templates live in ``configs/evals/*.toml``, its limits in ``globals.toml [benches.<name>]``.

=====================  ===========================================  ==========================================
bench                  loader                                       task split file (``taskdata/<task>-v1``)
=====================  ===========================================  ==========================================
hellaswag, piqa,       options.OptionBench (option-text NLL)        -
arc_challenge
quality_d50q10         options.OptionBench                          quality
contractnli_d50q10     options.OptionBench                          contractnli
bamboo_paperqa_16k     options.OptionBench                          bamboo
longhealth_test        options.OptionBench                          longhealth (the train / val patients)
longbench2_28k         options.OptionBench (filter tokenizer)       longbench2
zebralogic             reasoning.ZebraBench                         zebralogic
zebralogic_cot         reasoning.ZebraBench                         -
deveval, bcb           generation (frozen eval files)               deveval, bcb
qmsum                  generation.QmsumBench (filter tokenizer)     qmsum
math500                reasoning.Math500Bench                       math500
=====================  ===========================================  ==========================================
"""

from __future__ import annotations

from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, DevEvalBench, QmsumBench
from kvt.evals.benches.options import option_benches
from kvt.evals.benches.reasoning import Math500Bench, ZebraBench

__all__ = ["BENCHES", "bench", "names"]

BENCHES: dict[str, BenchBase] = {b.name: b for b in (
    *option_benches(),
    ZebraBench(name="zebralogic", task="zebralogic"),
    ZebraBench(name="zebralogic_cot"),
    DevEvalBench(name="deveval", task="deveval"),
    QmsumBench(name="qmsum", task="qmsum", uses_filter=True),
    Math500Bench(name="math500", task="math500"),
    BcbBench(name="bcb", task="bcb"),
)}


def names() -> tuple[str, ...]:
    return tuple(BENCHES)


def bench(name: str) -> BenchBase:
    """The bench ``name`` (one instance per process: its loaded records are cached)."""
    if name not in BENCHES:
        raise KeyError(f"unknown bench {name!r} (kept: {sorted(BENCHES)})")
    return BENCHES[name]
