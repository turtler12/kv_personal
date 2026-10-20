"""Stage 2 ``kl_distill`` (KVLingo): a TrainableMap adapter (``AdapterConfig``) on the stage-1 map, trained by the
``LossConfig`` loss between the receiver over the mapped prefix (student) and the receiver on its own cache (teacher),
in padded batches (``kvt.train.batching``), on ``kvt.train.loop``: held-out checks from step 0 (the stage-1 map),
early stop / fixed best, resume, stop signal. Returns the best checkpoint folded into a SlotMap.

Data: ``ctx.data`` (``Stage2Data``). Student continuations (``cont.source = "student"``: train and held-out;
``heldout_source = "student"``: held-out only) are the base map's own rollouts from ``ctx.rollout`` on the prompt-only
examples, sampled once before training and saved in ``ctx.ckpt`` (name ``rollouts``) so a resumed run trains on the
identical spans (GPU sampling is not bitwise reproducible).

Held-out selection metric (old code paths, kept): generic self-study / corpus data score the TRAINING objective's
forward KL (TrainableMap in fp32, frozen prefix; old ``DocObjective.loss(pure_kl=True)``); task traces score through
the EVAL path (the folded SlotMap applied in the receiver dtype, a plain cache; old ``task_stage2.TraceKL``).

Seed: ``MethodConfig.seed`` seeds the global RNG right before the adapter init (the only random draw).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import ClassVar

import torch

from kvt.config.schema import KLDistillConfig, TraceData
from kvt.data.base import Example
from kvt.maps.artifact import SlotMap
from kvt.maps.trainable import TrainableMap, slotmap_mapper
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability
from kvt.train.batching import PairObjective, plan_batches, resolve_speed, supervised_rows
from kvt.train.loop import train_loop

CKPT_NAME = "stage2"
ROLLOUT_NAME = "rollouts"


def _pack(examples: Sequence[Example]) -> dict[str, torch.Tensor]:
    conts = [list(e.cont) for e in examples]
    lens = torch.tensor([len(c) for c in conts], dtype=torch.long)
    flat = torch.tensor([t for c in conts for t in c], dtype=torch.long)
    return {"lens": lens, "ids": flat}


def _unpack(prompts: Sequence[Example], tensors: dict[str, torch.Tensor], prefix: str) -> tuple[Example, ...] | None:
    lens, ids = tensors.get(f"{prefix}.lens"), tensors.get(f"{prefix}.ids")
    if lens is None or ids is None or len(lens) != len(prompts):
        return None
    out, at = [], 0
    for p, n in zip(prompts, lens.tolist(), strict=True):
        out.append(replace(p, cont=tuple(ids[at:at + n].tolist())))
        at += n
    return tuple(out)


def resolve_examples(cfg: KLDistillConfig, base: SlotMap, ctx: Stage2Context) -> tuple[tuple[Example, ...],
                                                                                       tuple[Example, ...]]:
    """(train, held-out) examples, student rollouts substituted (and saved / restored through ``ctx.ckpt``)."""
    train, held = tuple(ctx.data.train), tuple(ctx.data.heldout)
    roll_train = cfg.cont.source == "student"
    roll_held = roll_train or cfg.cont.heldout_source == "student"
    if not (roll_train or roll_held):
        return train, held
    p_train = tuple(replace(e, cont=()) for e in train)
    p_held = tuple(replace(e, cont=()) for e in held)
    saved = ctx.ckpt.load(ROLLOUT_NAME)
    if saved is not None:
        tensors, _state = saved
        r_train = _unpack(p_train, tensors, "train") if roll_train else train
        r_held = _unpack(p_held, tensors, "heldout")
        if r_train is not None and r_held is not None:
            ctx.log(f"stage 2: student rollouts restored ({len(r_held)} held-out"
                    f"{f', {len(r_train)} train' if roll_train else ''})")
            return r_train, r_held
    r_train = ctx.rollout(base, p_train) if roll_train else train
    r_held = ctx.rollout(base, p_held)
    tensors = {f"heldout.{k}": v for k, v in _pack(r_held).items()}
    if roll_train:
        tensors.update({f"train.{k}": v for k, v in _pack(r_train).items()})
    ctx.ckpt.save(ROLLOUT_NAME, tensors, {"train": roll_train, "heldout": True})
    ctx.log(f"stage 2: student rollouts of the base map sampled ({len(r_held)} held-out"
            f"{f', {len(r_train)} train' if roll_train else ''})")
    return tuple(r_train), tuple(r_held)


def _check_examples(cfg: KLDistillConfig, examples: Sequence[Example]) -> None:
    """Every example has a prefix and at most ``cont.length`` supervised rows (exactly that many in fixed mode); the
    data builder truncates (selfstudy: the stored turn, tail included; traces: the first trace_tokens trace rows)."""
    for e in examples:
        if not e.prefix or not e.cont:
            raise ValueError(f"stage-2 example {e.id}: empty prefix or continuation")
        r0, r1 = supervised_rows(e)
        if r1 - r0 > cfg.cont.length:
            raise ValueError(f"stage-2 example {e.id}: {r1 - r0} supervised rows > cont.length {cfg.cont.length} "
                             "(data/examples truncates)")
        if cfg.cont.mode == "fixed" and r1 - r0 != cfg.cont.length:
            raise ValueError(f"stage-2 example {e.id}: fixed mode needs exactly {cfg.cont.length} supervised rows")


@register_stage2
class KLDistill:
    kind: ClassVar[str] = "kl_distill"
    Config: ClassVar[type] = KLDistillConfig
    requires: ClassVar[Capability] = Capability.NONE   # per-layer loss terms add ATTENTION_PROBS (methods.base)

    def train(self, cfg: KLDistillConfig, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]:
        src, tgt = ctx.src, ctx.tgt
        device = tgt.input_device
        train_ex, held_ex = resolve_examples(cfg, base, ctx)
        _check_examples(cfg, (*train_ex, *held_ex))
        if not held_ex:
            raise ValueError("kl_distill needs held-out examples (step-0 check and selection)")
        slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
        torch.manual_seed(ctx.method.seed)
        tmap = TrainableMap(base, cfg.adapter, slots, device=device)
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=train_ex, heldout=held_ex,
                              eff_batch=cfg.optim.eff_batch, device=device)
        tmap.recompute = speed.recompute
        memo_train = cfg.optim.steps * cfg.optim.eff_batch > len(train_ex)
        obj = PairObjective(src, tgt, ctx.teacher, cfg.loss, speed=speed, device=device, memo_train=memo_train)
        eval_path = isinstance(cfg.data, TraceData)
        n_params = sum(p.numel() for p in tmap.parameters())
        ctx.log(f"kl_distill: adapter {cfg.adapter.kind} on {slots}, {n_params:,} trainable params; "
                f"{len(train_ex)} train / {len(held_ex)} held-out examples; speed {speed.record()}")

        def heldout_kl() -> float:
            if eval_path:
                mapper = slotmap_mapper(tmap.fold().to(device), tgt.dtype)
                return obj.heldout_kl(held_ex, mapper, frozen=False)
            return obj.heldout_kl(held_ex, tmap, frozen=True)

        def step_loss(examples: Sequence[Example]) -> torch.Tensor:
            total = torch.zeros((), device=device)
            for group in plan_batches(examples, max_batch=speed.train_batch, max_tokens=speed.train_tokens):
                chunk = [examples[i] for i in group]
                loss = obj.loss(chunk, tmap) * (len(chunk) / len(examples))
                loss.backward()
                total += loss.detach()
            return total

        with tgt.grad_context():
            result = train_loop(tmap, train_ex, optim=cfg.optim, stop=cfg.stop, step_loss=step_loss,
                                heldout_kl=heldout_kl, ckpt=ctx.ckpt, ckpt_name=CKPT_NAME, stop_signal=ctx.stop,
                                log=ctx.log)
        tmap.load_state_dict(result.best_state)
        folded = tmap.fold()
        record: dict[str, object] = {
            "rule": cfg.stop.rule, "curve": [[s, kl] for s, kl in result.curve], "best_step": result.best_step,
            "best_kl": result.best_kl, "stopped_at": result.stopped_at, "stop_reason": result.stop_reason,
            "steps": cfg.optim.steps, "improved": result.best_step > 0,
            "selection": "eval path (folded map in the receiver dtype)" if eval_path
            else "training path (fp32 map, frozen prefix)",
            "n_train": len(train_ex), "n_heldout": len(held_ex), "trainable_slots": slots,
            "trainable_params": n_params, "speed": speed.record(),
        }
        ctx.log(f"kl_distill: best held-out KL {result.best_kl:.5f} @ step {result.best_step} "
                f"(stopped at {result.stopped_at}, {result.stop_reason})")
        return folded, record
