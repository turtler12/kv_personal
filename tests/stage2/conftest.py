"""Shared stage-2 test helpers: tmp KVT roots, a toy (FakeAdapter) pair with a random base SlotMap, examples, configs
and a Stage2Context."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.config.schema import (
    AttnMapTerm,
    AttnOutTerm,
    ContinuationConfig,
    EarlyStop,
    FixedBest,
    FullAdapter,
    HeldoutConfig,
    HiddenTerm,
    KLDistillConfig,
    KLTerm,
    LossConfig,
    LowRankAdapter,
    MlpAdapter,
    OptimConfig,
    SelfStudyData,
    SpeedConfig,
    TraceData,
)
from kvt.data.base import Example
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Stage2Context
from kvt.models.base import input_order, routing
from kvt.store.checkpoint import Checkpoint
from kvt.train.base import Stage2Data
from kvt.train.teacher import TeacherCache
from tests.fakes.fake_adapter import FakeAdapter, FakeMlaAdapter, fake_pair

LAYER_TERMS = {"attn_out": AttnOutTerm, "attn_map": AttnMapTerm, "hidden": HiddenTerm}


@pytest.fixture(autouse=True)
def kvt_roots(tmp_path: Path) -> Iterator[Path]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(tmp_path / "hot"))
        mp.setenv("KVT_DURABLE", str(tmp_path / "durable"))
        yield tmp_path


def toy_pair(family: str = "gqa", *, train: bool = True) -> tuple[FakeAdapter, FakeAdapter]:
    s_cfg, t_cfg = fake_pair(family)  # type: ignore[arg-type]
    cls = FakeAdapter if family == "gqa" else FakeMlaAdapter
    return cls.build(s_cfg, name=f"src-{family}"), cls.build(t_cfg, name=f"tgt-{family}", train=train)


def toy_map(src: FakeAdapter, tgt: FakeAdapter, *, seed: int = 3, centered: bool = True, groups: int = 1) -> SlotMap:
    """A random map over relative-depth bands of 1-2 source layers per target layer (every target slot)."""
    g = torch.Generator().manual_seed(seed)
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    n_src = src.cache.n_layers
    layers = []
    for slot in tgt.cache.slots:
        for t in slot.layers:
            centre = round(t * (n_src - 1) / max(1, tgt.cache.n_layers - 1))
            band = tuple(sorted({centre, min(n_src - 1, centre + (t % 2))}))
            inputs = input_order(route[slot.name], band)
            d_in = sum(src.cache.slot(s).width for _, s in inputs)
            G = groups if slot.heads % groups == 0 and groups > 1 else 1
            layers.append(SlotLayerMap(
                target_layer=t, target_slot=slot.name, inputs=inputs, heads=slot.heads,
                W=torch.randn(d_in, slot.width, generator=g) * (0.6 / d_in ** 0.5),
                x_mean=(torch.randn(G, d_in, generator=g) * 0.1) if centered else None,
                y_mean=(torch.randn(slot.width, generator=g) * 0.1) if centered else None))
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={"map_name": "toy"})


def toy_examples(n: int, *, seed: int, vocab: int = 61, prefix: tuple[int, int] = (6, 14),
                 cont: tuple[int, int] = (3, 9), tag: str = "ex") -> tuple[Example, ...]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        p = int(torch.randint(prefix[0], prefix[1] + 1, (1,), generator=g))
        c = int(torch.randint(cont[0], cont[1] + 1, (1,), generator=g))
        ids = torch.randint(4, vocab, (p + c,), generator=g).tolist()
        out.append(Example(id=f"{tag}{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group=f"d{i}"))
    return tuple(out)


def with_rows(ex: Example, r0: int, r1: int | None = None) -> Example:
    """``ex`` supervising continuation rows [r0, r1) only (r1 None = to the end)."""
    r1 = len(ex.cont) if r1 is None else r1
    return replace(ex, loss_rows=tuple(r0 <= j < r1 for j in range(len(ex.cont))))


def loss_cfg(*, kl: float = 1.0, divergence: str = "forward", teacher_topk: int | None = None, attn_out: float = 0.0,
             attn_map: float = 0.0, hidden: float = 0.0, layer_every: int = 1, reduce: str = "example_mean") -> LossConfig:
    """A LossConfig from the old flat weights (a weight of 0 = the term is absent)."""
    terms: dict[str, object] = {}
    if kl > 0:
        terms["kl"] = KLTerm(weight=kl, divergence=divergence, teacher_topk=teacher_topk)
    for kind, w in (("attn_out", attn_out), ("attn_map", attn_map), ("hidden", hidden)):
        if w > 0:
            terms[kind] = LAYER_TERMS[kind](weight=w, layer_every=layer_every)
    return LossConfig(terms=terms, reduce=reduce)


def adapter_cfg(kind: str = "lowrank"):  # noqa: ANN201
    return {"lowrank": LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=False),
            "mlp": MlpAdapter(hidden=3, activation="gelu_erf", init_std=0.05, train_means=False),
            "full": FullAdapter(train_means=False)}[kind]


def optim_cfg(*, steps: int, eff_batch: int, lr: float, schedule: str, warmup_frac: float = 0.25,
              weight_decay: float = 0.0, grad_clip: float = 1.0) -> OptimConfig:
    """OptimConfig with the old warmup rule written out (max(1, int(warmup_frac * steps)))."""
    return OptimConfig(steps=steps, eff_batch=eff_batch, lr=lr, schedule=schedule,
                       warmup_steps=max(1, int(warmup_frac * steps)), weight_decay=weight_decay, grad_clip=grad_clip)


def stop_cfg(rule: str, patience: int = 2):  # noqa: ANN201
    return EarlyStop(patience=patience, min_delta=0.0) if rule == "early_stop" else FixedBest()


def distill_cfg(*, steps: int = 6, eff_batch: int = 3, rule: str = "fixed_best", eval_every: int = 2,
                patience: int = 2, lr: float = 2e-2, adapter: str = "lowrank", traces: bool = False,
                cont_source: str = "stored", heldout_source: str = "same", length: int = 12,
                **loss: object) -> KLDistillConfig:
    if traces:
        data = TraceData(task="toy", traces_eval="toy_traces", n_train=6, n_heldout=3, context_len=64,
                         trace_tokens=length)
    else:
        data = SelfStudyData(prompts="toy", mapped="context+instruction", n_train=6, n_heldout=3,
                             prompt_cap=64 - length, context_len=64, answers_cap=length)
    return KLDistillConfig(
        data=data, cont=ContinuationConfig(source=cont_source, mode="natural", length=length, supervise="both",
                                           window="turn_prefix", supervise_question=False, on_unclosed="drop"),
        adapter=adapter_cfg(adapter), loss=loss_cfg(**loss),  # type: ignore[arg-type]
        optim=optim_cfg(steps=steps, eff_batch=eff_batch, lr=lr,
                        schedule="cosine" if rule == "fixed_best" else "constant"),
        heldout=HeldoutConfig(every=eval_every, source=heldout_source,
                              path="eval_dtype" if traces else "train_fp32"),
        stop=stop_cfg(rule, patience))


@dataclass
class ScriptedStop:
    """StopSignal that answers ``answer`` from the ``at``-th call on (1-based)."""

    at: int | None = None
    answer: str = "pause"
    calls: int = 0

    def requested(self) -> str:
        self.calls += 1
        return self.answer if self.at is not None and self.calls >= self.at else "none"


@dataclass
class Logs:
    lines: list[str] = field(default_factory=list)

    def __call__(self, s: str) -> None:
        self.lines.append(s)


def make_ctx(src: FakeAdapter, tgt: FakeAdapter, train: Sequence[Example], held: Sequence[Example], *,
             root: Path, speed: SpeedConfig | None = None, stop: ScriptedStop | None = None, seed: int = 0,
             rollout=None, job: str = "job0", disk: bool = True) -> Stage2Context:  # noqa: ANN001
    data = Stage2Data(kind="selfstudy", train=tuple(train), heldout=tuple(held), inputs_key="k", sha="s")
    teacher = TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=(root / "teacher") if disk else None)
    return Stage2Context(pair=None, map_name="toy", method=SimpleNamespace(seed=seed), src=src, tgt=tgt, data=data,
                         teacher=teacher, rollout=rollout or (lambda base, ex: tuple(ex)),
                         ckpt=Checkpoint(job, {"run": 1}, root=root / "resume" / job),
                         speed=speed or SpeedConfig(train_batch=1, heldout_batch=1, heldout_src_cache_gb=0.0,
                                                    recompute=False),
                         stop=stop or ScriptedStop(), log=Logs())
