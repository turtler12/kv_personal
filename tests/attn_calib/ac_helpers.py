"""Shared helpers of tests/attn_calib: the tiny fp32 Qwen3 pair of the golden file (through the real GqaAdapter), its
base SlotMap, corpus / trace Stage2Data, AttnCalibConfig builders and a Stage2Context."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt.config.schema import (
    AttnCalibConfig,
    ContinuationConfig,
    CorpusData,
    EarlyStop,
    FixedBest,
    SpeedConfig,
    TraceData,
)
from kvt.data.base import Example
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods.base import Stage2Context
from kvt.models.base import Placement
from kvt.store.checkpoint import Checkpoint
from kvt.train.base import Stage2Data
from kvt.train.teacher import TeacherCache

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "E-hf-controls" / "old_attn_calib.safetensors"
KV, HD = 2, 16


@lru_cache(maxsize=1)
def golden() -> tuple[dict, dict[str, torch.Tensor]]:
    from safetensors import safe_open

    with safe_open(str(GOLDEN), "pt") as f:
        meta = json.loads(f.metadata()["golden"])
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    return meta, tensors


def _model(tensors: dict[str, torch.Tensor], prefix: str, layers: int, hidden: int, spec, name: str):  # noqa: ANN001, ANN202
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from kvt.models.gqa import GqaAdapter

    cfg = Qwen3Config(vocab_size=97, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=KV, head_dim=HD, max_position_embeddings=256,
                      rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
                      tie_word_embeddings=False, pad_token_id=0, bos_token_id=None, eos_token_id=2)
    m = Qwen3ForCausalLM(cfg).float().eval()
    sd = {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    m.requires_grad_(False)
    spec = replace(spec, name=name, geometry={"layers": layers, "kv_heads": KV, "head_dim": HD})
    return GqaAdapter.from_model(spec, m, {"": "cpu"}, Placement(("cpu",)), train=False)


def pair(tiny_root: Path):  # noqa: ANN201
    """(source, receiver) GqaAdapters with the golden weights (fp32, CPU)."""
    from tests.fixtures.tiny_models import build

    _meta, tensors = golden()
    spec = build("qwen3", tiny_root).spec
    return (_model(tensors, "src.", 3, 48, spec, "gold-src"), _model(tensors, "tgt.", 4, 64, spec, "gold-tgt"))


def base_map(src, tgt) -> SlotMap:  # noqa: ANN001
    meta, tensors = golden()
    layers = []
    for t, band in meta["bands"].items():
        for s in ("k", "v"):
            layers.append(SlotLayerMap(target_layer=int(t), target_slot=s, inputs=tuple((b, s) for b in band),
                                       heads=KV, W=tensors[f"map.L{t}.{s}.W"], x_mean=tensors[f"map.L{t}.{s}.x_mean"],
                                       y_mean=tensors[f"map.L{t}.{s}.y_mean"]))
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={})


def golden_map(base: SlotMap, run: str) -> SlotMap:
    _meta, tensors = golden()
    return replace(base, layers=tuple(replace(m, W=tensors[f"{run}.L{m.target_layer}.{m.target_slot}.W"],
                                              y_mean=tensors[f"{run}.L{m.target_layer}.{m.target_slot}.y_mean"])
                                      for m in base.layers))


def corpus_data(cont: int = 8) -> Stage2Data:
    """docs[2:] train, docs[:2] held out; prefix + cont = the doc, cont = its last ``cont`` tokens."""
    meta, _ = golden()
    docs = meta["docs"]

    def ex(i: int, d: list[int]) -> Example:
        return Example(id=f"d{i}", prefix=tuple(d[:-cont]), cont=tuple(d[-cont:]), thinking=None, group=f"d{i}")

    return Stage2Data(kind="corpus", train=tuple(ex(i, d) for i, d in enumerate(docs) if i >= 2),
                      heldout=tuple(ex(i, d) for i, d in enumerate(docs) if i < 2), inputs_key="k", sha="s")


def trace_data() -> Stage2Data:
    meta, _ = golden()

    def ex(it: dict) -> Example:
        ids, s = it["ids"], it["split"]
        r0, r1 = it["q_len"] - 1, it["q_len"] - 1 + it["t_len"]
        return Example(id=it["id"], prefix=tuple(ids[:s]), cont=tuple(ids[s:]), thinking=True, group=it["doc"],
                       loss_rows=tuple(r0 <= j < r1 for j in range(len(ids) - s)))

    items = meta["trace_items"]
    return Stage2Data(kind="traces", train=tuple(ex(it) for it in items["train"]),
                      heldout=tuple(ex(it) for it in items["val"]), inputs_key="k", sha="s")


def _warmup(frac: float, steps: int) -> int:
    """The old warmup rule written out: max(1, int(frac * steps)), none at 0."""
    return max(1, int(frac * steps)) if frac > 0 else 0


def _cont(source: str, mode: str, length: int) -> ContinuationConfig:
    return ContinuationConfig(source=source, mode=mode, length=length, supervise="both", window="turn_prefix",
                              supervise_question=False, on_unclosed="drop")


def corpus_cfg(rule: str = "early_stop", *, patience: int = 100, eval_every: int = 2, **kw: object) -> AttnCalibConfig:
    """``early_stop`` = e2e snapshots every ``eval_every``; ``fixed_best`` = the old per-layer best epoch
    (layer_attn, snapshots every epoch)."""
    meta, _ = golden()
    c = meta["corpus"]
    n_train = len(meta["docs"]) - 2
    early = rule == "early_stop"
    base = dict(data=CorpusData(source="pool", name="toy", families={}, n_train=n_train, n_heldout=2, context_len=48,
                                scan_limit=0, doc_overlap="allow", prefix_mix=(), pair_shuffle="none"),
                cont=_cont("document", "fixed", 8), queries="native", rank=c["rank"], epochs=c["epochs"],
                item_views=0, tail_window=c["tail_window"], lr=c["lr"], weight_decay=c["weight_decay"],
                grad_clip=c["grad_clip"], init_std=c["init_std"],
                warmup_steps=_warmup(c["warmup_frac"], c["epochs"] * n_train), key_kl_weight=1.0, key_out_weight=1.0,
                value_eps=1e-6, snapshot_every=eval_every if early else n_train,
                select_metric="e2e_kl" if early else "layer_attn",
                stop=EarlyStop(patience=patience, min_delta=0.0) if early else FixedBest())
    return AttnCalibConfig(**{**base, **kw})


def trace_cfg(*, patience: int = 100, **kw: object) -> AttnCalibConfig:
    meta, _ = golden()
    c = meta["traces_cfg"]
    base = dict(data=TraceData(task="toy", traces_eval="toy_traces", n_train=3, n_heldout=2, context_len=64,
                               trace_tokens=c["trace_tokens"]),
                cont=_cont("stored", "natural", c["trace_tokens"]), queries="supervised", rank=c["rank"], epochs=1,
                item_views=c["item_views"], tail_window=None, lr=c["lr"], weight_decay=c["weight_decay"],
                grad_clip=c["grad_clip"], init_std=c["init_std"], warmup_steps=_warmup(c["warmup_frac"],
                                                                                       c["item_views"]),
                key_kl_weight=1.0, key_out_weight=1.0, value_eps=1e-6, snapshot_every=c["es_eval_every"],
                select_metric="e2e_kl", stop=EarlyStop(patience=patience, min_delta=0.0))
    return AttnCalibConfig(**{**base, **kw})


@dataclass
class ScriptedStop:
    """StopSignal answering ``answer`` from the ``at``-th call on (1-based)."""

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


def make_ctx(src, tgt, data: Stage2Data, root: Path, *, seed: int = 123, stop: ScriptedStop | None = None,  # noqa: ANN001
             job: str = "ac0", host_gb: float | str = "auto") -> Stage2Context:
    return Stage2Context(pair=None, map_name="toy", method=SimpleNamespace(seed=seed), src=src, tgt=tgt, data=data,
                         teacher=TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=root / "teacher"),
                         rollout=lambda base, ex: tuple(ex),
                         ckpt=Checkpoint(job, {"run": 1}, root=root / "resume" / job),
                         speed=SpeedConfig(heldout_batch=1, heldout_src_cache_gb=0.0, recompute=False,
                                           calib_host_gb=host_gb),
                         stop=stop or ScriptedStop(), log=Logs())


def max_rel(a: SlotMap, b: SlotMap, names: Sequence[str] = ("W", "y_mean")) -> float:
    worst = 0.0
    for x, y in zip(a.layers, b.layers, strict=True):
        assert (x.target_layer, x.target_slot) == (y.target_layer, y.target_slot)
        for n in names:
            u, v = getattr(x, n).float(), getattr(y, n).float()
            worst = max(worst, float((u - v).abs().max() / v.abs().max().clamp_min(1e-12)))
    return worst
