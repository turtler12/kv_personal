"""The bench registry: every kept benchmark loader (a ``kvt.evals.base.Bench``), one instance per name.

A new bench = a loader + one entry here; its prompt templates live in ``configs/evals/*.toml``, its limits in
``globals.toml [benches.<name>]`` and its task split (if any) in ``taskdata/<task>-v1``.
"""

from __future__ import annotations

from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, CodeGenBench, CowTextBench, DevEvalBench, QmsumBench
from kvt.evals.benches.locomo import LocomoBench
from kvt.evals.benches.longctx import MrcrBench, RulerBench
from kvt.evals.benches.options import option_benches
from kvt.evals.benches.reason import DocMathBench, GsmInfBench, LongReasonBench
from kvt.evals.benches.reasoning import Math500Bench, ZebraBench

__all__ = ["BENCHES", "bench", "names"]

BENCHES: dict[str, BenchBase] = {b.name: b for b in (
    *option_benches(),
    ZebraBench(name="zebralogic", version="v2"),
    ZebraBench(name="zebralogic_cot", version="v2"),
    DevEvalBench(name="deveval", task="deveval", version="v2"),  # eval-deveval-v2, no length rule
    DevEvalBench(name="deveval_qwen38", task="deveval-qwen3.8", version="v2"),
    QmsumBench(name="qmsum", task="qmsum", version="v2"),
    CowTextBench(name="cowtext"),  # text proxy, not official generated-media CoW-Bench
    Math500Bench(name="math500", task="math500"),
    BcbBench(name="bcb", task="bcb"),
    BcbBench(name="bcb_qwen38", task="bcb-qwen3.8"),
    CodeGenBench(name="humaneval"),
    CodeGenBench(name="mbpp"),
    RulerBench(name="ruler"),
    RulerBench(name="ruler_gen"),
    RulerBench(name="ruler_vt"),
    MrcrBench(name="mrcr"),
    LocomoBench(name="locomo"),
    LongReasonBench(name="longreason"),
    GsmInfBench(name="gsminf"),
    DocMathBench(name="docmath"),
)}


def names() -> tuple[str, ...]:
    return tuple(BENCHES)


def bench(name: str) -> BenchBase:
    """The bench ``name`` (one instance per process: its loaded records are cached)."""
    if name not in BENCHES:
        raise KeyError(f"unknown bench {name!r} (kept: {sorted(BENCHES)})")
    return BENCHES[name]
