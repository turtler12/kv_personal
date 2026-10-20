"""Shared helpers of tests/controls: the tiny fp32 Qwen3 pair of the golden file (real GqaAdapter, source in train
mode), trace / target Stage2Data, control configs and a ControlContext whose loader hands out those adapters."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt.config.schema import (
    ContinuationConfig,
    EarlyStop,
    HeldoutConfig,
    LoraKLControl,
    OptimConfig,
    SftControl,
    SpeedConfig,
    TraceData,
)
from kvt.controls.finetune import ControlContext
from kvt.data.base import Example
from kvt.models.base import Placement
from kvt.store.checkpoint import Checkpoint
from kvt.train.base import Stage2Data
from kvt.train.teacher import TeacherCache

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "E-hf-controls" / "old_controls.safetensors"
KV, HD = 2, 16


@lru_cache(maxsize=1)
def golden() -> tuple[dict, dict[str, torch.Tensor]]:
    from safetensors import safe_open

    with safe_open(str(GOLDEN), "pt") as f:
        meta = json.loads(f.metadata()["golden"])
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    return meta, tensors


@lru_cache(maxsize=1)
def _spec(root: str):  # noqa: ANN202
    from tests.fixtures.tiny_models import build

    return build("qwen3", Path(root)).spec


def adapter(which: str, root: Path, *, train: bool):  # noqa: ANN201
    """A fresh GqaAdapter of the golden ``src`` / ``tgt`` weights (fp32, CPU)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from kvt.models.gqa import GqaAdapter

    _meta, tensors = golden()
    layers, hidden = (2, 32) if which == "src" else (3, 48)
    cfg = Qwen3Config(vocab_size=97, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=KV, head_dim=HD, max_position_embeddings=256,
                      rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
                      tie_word_embeddings=False, pad_token_id=0, bos_token_id=None, eos_token_id=2)
    m = Qwen3ForCausalLM(cfg).float().eval()
    sd = {k[len(which) + 1:]: v for k, v in tensors.items() if k.startswith(which + ".")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    m.requires_grad_(False)
    spec = replace(_spec(str(root)), name=f"gold-{which}", geometry={"layers": layers, "kv_heads": KV, "head_dim": HD})
    return GqaAdapter.from_model(spec, m, {"": "cpu"}, Placement(("cpu",)), train=train)


def trace_data() -> Stage2Data:
    meta, _ = golden()

    def ex(it: dict) -> Example:
        ids, s = it["ids"], it["split"]
        r0, r1 = it["q_len"] - 1, it["q_len"] - 1 + it["t_len"]
        return Example(id=it["id"], prefix=tuple(ids[:s]), cont=tuple(ids[s:]), thinking=True, group=it["id"],
                       loss_rows=tuple(r0 <= j < r1 for j in range(len(ids) - s)))

    items = meta["trace_items"]
    return Stage2Data(kind="traces", train=tuple(ex(it) for it in items["train"]),
                      heldout=tuple(ex(it) for it in items["val"]), inputs_key="traces-k", sha="s")


def target_data() -> Stage2Data:
    """Gold targets as the data builder lays them out: the prompt's last token is ``cont[0]`` (its row predicts the
    first answer token), every answer token is a target, the after-end row is not."""
    meta, _ = golden()
    train = tuple(Example(id=i, prefix=tuple(ids[:-n - 1]), cont=tuple(ids[-n - 1:]), thinking=False, group=i,
                          loss_rows=(True,) * n + (False,)) for i, ids, n in meta["sft_data"])
    return Stage2Data(kind="targets", train=train, heldout=(), inputs_key="gold-sha", sha="s")


def lora_cfg(**kw: object) -> LoraKLControl:
    meta, _ = golden()
    c = meta["lora_cfg"]
    base = dict(task="toy", data=TraceData(task="toy", traces_eval="toy_traces", n_train=4, n_heldout=2,
                                           context_len=64, trace_tokens=6),
                cont=ContinuationConfig(source="stored", mode="natural", length=6, supervise="both",
                                        window="turn_prefix", supervise_question=False, on_unclosed="drop"),
                rank=c["rank"], alpha=c["alpha"], init_std=c["init_std"], targets=tuple(meta["targets"]),
                optim=OptimConfig(steps=c["steps"], eff_batch=c["eff_batch"], lr=c["lr"], schedule=c["lr_schedule"],
                                  warmup_steps=max(1, int(c["warmup_frac"] * c["steps"])),
                                  weight_decay=c["weight_decay"], grad_clip=c["grad_clip"]),
                heldout=HeldoutConfig(every=c["eval_every"], source="same", path="train_fp32"),
                stop=EarlyStop(patience=c["patience"], min_delta=0.0), seed=c["seed"])
    return LoraKLControl(**{**base, **kw})


def sft_cfg(mode: str = "full", *, checkpoint_epoch: int = 2, **kw: object) -> SftControl:
    meta, _ = golden()
    c = meta["sft_cfg"]
    if mode == "full":
        m = dict(mode="full", kd=True, kd_weight=c["kd_weight"], rank=0, alpha=0.0, dropout=0.0, targets=(),
                 weight_decay=0.01)
    else:
        m = dict(mode="lora", kd=False, kd_weight=0.0, rank=c["rank"], alpha=c["alpha"], dropout=c["dropout"],
                 targets=tuple(meta["targets"]), weight_decay=0.0)
    base = dict(task="qmsum", prompts_eval="qmsum", n_train=5, target="gold", target_eval=None, supervise="both",
                on_unclosed="drop", finished_only=False,
                lr=c["lr"], epochs=c["epochs"], checkpoint_epoch=checkpoint_epoch, eff_batch=c["eff_batch"],
                grad_clip=1.0, warmup_frac=0.05, schedule="cosine", seed=c["seed"], **m)
    return SftControl(**{**base, **kw})


@dataclass
class ScriptedStop:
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


def make_ctx(cfg, data: Stage2Data, root: Path, *, src=None, stop: ScriptedStop | None = None,  # noqa: ANN001
             job: str = "c0") -> ControlContext:
    """A ControlContext whose loader returns a fresh golden source (or ``src``) and receiver."""
    models = {"gold-src": src if src is not None else adapter("src", root, train=True),
              "gold-tgt": adapter("tgt", root, train=False)}
    out = root / "out" / job
    out.mkdir(parents=True, exist_ok=True)
    source, receiver = models["gold-src"].spec, models["gold-tgt"].spec
    pair = SimpleNamespace(name="gold-src__gold-tgt")
    return ControlContext(pair=pair, name="ctl", source=source, receiver=receiver,  # type: ignore[arg-type]
                          layout=SimpleNamespace(source=(0,), receiver=(0,), first_share=1.0),  # type: ignore[arg-type]
                          data=data, teacher=TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=root / "teacher"),
                          control_key="ck", out_dir=out, ckpt=Checkpoint(job, {"run": 1}, root=root / "resume" / job),
                          speed=SpeedConfig(recompute=False),
                          stop=stop or ScriptedStop(), log=Logs(),
                          loader=lambda spec, placement, train: models[spec.name])
