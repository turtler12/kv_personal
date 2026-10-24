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
longbench2             options.OptionBench (all 503 questions)      - (its 28k-32k pool overlaps the eval)
zebralogic             reasoning.ZebraBench (every grid size)       - (its pool used the other sizes)
zebralogic_cot         reasoning.ZebraBench                         -
deveval, bcb           generation (frozen eval files; DevEval v2:   deveval, bcb
                       pin eval-deveval-v2, no length rule)
qmsum                  generation.QmsumBench (all 281 queries)      qmsum (train / val meetings)
math500                reasoning.Math500Bench                       math500
ruler                  longctx.RulerBench (pin eval-longctx)        -
ruler_gen              longctx.RulerBench (pin in its globals)      -
ruler_vt               longctx.RulerBench (ruler's tasks subset)    -
mrcr                   longctx.MrcrBench (pin eval-longctx)         -
locomo                 locomo.LocomoBench (pin eval-locomo-v1)      -
=====================  ===========================================  ==========================================
"""

from __future__ import annotations

from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, DevEvalBench, QmsumBench
from kvt.evals.benches.locomo import LocomoBench
from kvt.evals.benches.longctx import MrcrBench, RulerBench
from kvt.evals.benches.options import option_benches
from kvt.evals.benches.reasoning import Math500Bench, ZebraBench

__all__ = ["BENCHES", "bench", "names"]

BENCHES: dict[str, BenchBase] = {b.name: b for b in (
    *option_benches(),
    ZebraBench(name="zebralogic", version="v2"),
    ZebraBench(name="zebralogic_cot", version="v2"),
    DevEvalBench(name="deveval", task="deveval", version="v2"),   # v2: eval-deveval-v2 (no 28k Qwen3 rule)
    QmsumBench(name="qmsum", task="qmsum", version="v2"),
    Math500Bench(name="math500", task="math500"),
    BcbBench(name="bcb", task="bcb"),
    RulerBench(name="ruler"),
    RulerBench(name="ruler_gen"),
    RulerBench(name="ruler_vt"),
    MrcrBench(name="mrcr"),
    LocomoBench(name="locomo"),
)}


def names() -> tuple[str, ...]:
    return tuple(BENCHES)


def bench(name: str) -> BenchBase:
    """The bench ``name`` (one instance per process: its loaded records are cached)."""
    if name not in BENCHES:
        raise KeyError(f"unknown bench {name!r} (kept: {sorted(BENCHES)})")
    return BENCHES[name]
