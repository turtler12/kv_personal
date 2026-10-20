"""Stage 2 ``kl_distill`` (KVLingo): a TrainableMap adapter (``AdapterConfig``) on the stage-1 map, trained by the
``LossConfig`` terms between the receiver over the mapped prefix (student) and the receiver on its own cache (teacher),
in padded batches (``kvt.train.batching``), on ``kvt.train.loop``. Returns the best checkpoint folded into a SlotMap.

Data: ``ctx.data`` (``Stage2Data``; supervised rows = ``Example.mask``). Student continuations (``cont.source =
"student"``: train and held-out; ``heldout.source = "student"``: held-out only) are the base map's own rollouts from
``ctx.rollout`` on the prompt-only examples (which returns them with their masks), sampled once before training and
saved to ``ctx.ckpt`` every :data:`ROLLOUT_CHUNK` examples, so a crash resumes mid-rollout and a resumed run trains on
the identical spans (GPU sampling is not bitwise reproducible).

Held-out check (``HeldoutConfig``): every ``every`` steps; ``path = "train_fp32"`` scores the training objective's
forward KL (TrainableMap in fp32, frozen prefix; old ``DocObjective.loss(pure_kl=True)``), ``"eval_dtype"`` the eval
path (the folded SlotMap applied in the receiver dtype on a plain cache; old ``task_stage2.TraceKL``).

Seed: ``MethodConfig.seed`` seeds the global RNG right before the adapter init (the only random draw).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import ClassVar

import torch

from kvt.config.schema import KLDistillConfig
from kvt.data.base import Example
from kvt.maps.artifact import SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability
from kvt.train.batching import PairObjective, plan_batches, resolve_speed
from kvt.train.loop import ckpt_every_s, stage2_rules, train_loop
from kvt.train.loss_terms import reduce_weights, teacher_topk

CKPT_NAME = "stage2"
ROLLOUT_CHUNK = 64      # rollouts per resume save (ops: crash granularity only)


def _pack(examples: Sequence[Example]) -> dict[str, torch.Tensor]:
    return {"lens": torch.tensor([len(e.cont) for e in examples], dtype=torch.long),
            "ids": torch.tensor([t for e in examples for t in e.cont], dtype=torch.long),
            "mask": torch.tensor([b for e in examples for b in e.mask], dtype=torch.bool),
            "all": torch.tensor([e.loss_rows is None for e in examples], dtype=torch.bool)}


def _unpack(prompts: Sequence[Example], t: dict[str, torch.Tensor]) -> list[Example]:
    out, at = [], 0
    for p, n, every in zip(prompts, t["lens"].tolist(), t["all"].tolist(), strict=False):
        rows = None if every else tuple(t["mask"][at:at + n].tolist())
        out.append(replace(p, cont=tuple(t["ids"][at:at + n].tolist()), loss_rows=rows))
        at += n
    return out


def rollouts(ctx: Stage2Context, base: SlotMap, examples: Sequence[Example], name: str) -> tuple[Example, ...]:
    """``examples`` with ``cont`` = the base map's rollout of each prompt (resumable in chunks under ``name``)."""
    prompts = tuple(replace(e, cont=(), loss_rows=None) for e in examples)
    saved = ctx.ckpt.load(name)
    done = [] if saved is None else _unpack(prompts, saved[0])
    if done:
        ctx.log(f"stage 2: {len(done)}/{len(prompts)} {name} restored")
    for i in range(len(done), len(prompts), ROLLOUT_CHUNK):
        done.extend(ctx.rollout(base, prompts[i:i + ROLLOUT_CHUNK]))
        ctx.ckpt.save(name, _pack(done), {"n": len(done)})
        ctx.log(f"stage 2: {len(done)}/{len(prompts)} {name} sampled from the base map")
    return tuple(done)


def resolve_examples(cfg: KLDistillConfig, base: SlotMap, ctx: Stage2Context) -> tuple[tuple[Example, ...],
                                                                                       tuple[Example, ...]]:
    """(train, held-out) examples, student rollouts substituted."""
    train, held = tuple(ctx.data.train), tuple(ctx.data.heldout)
    student = cfg.cont.source == "student"
    if student:
        train = rollouts(ctx, base, train, "rollouts.train")
    if student or cfg.heldout.source == "student":
        held = rollouts(ctx, base, held, "rollouts.heldout")
    return train, held


def _check_examples(cfg: KLDistillConfig, examples: Sequence[Example]) -> None:
    """Every example has a prefix and at most ``cont.length`` supervised rows (exactly that many in fixed mode); the
    data builder truncates (selfstudy: the stored turn, tail included; traces: the first trace_tokens trace rows)."""
    for e in examples:
        if not e.prefix or not e.cont:
            raise ValueError(f"stage-2 example {e.id}: empty prefix or continuation")
        n = sum(e.mask)
        if n > cfg.cont.length or (cfg.cont.mode == "fixed" and n != cfg.cont.length):
            raise ValueError(f"stage-2 example {e.id}: {n} supervised rows vs cont.length {cfg.cont.length} "
                             f"({cfg.cont.mode}; data/examples truncates)")


@register_stage2
class KLDistill:
    kind: ClassVar[str] = "kl_distill"
    Config: ClassVar[type] = KLDistillConfig
    requires: ClassVar[Capability] = Capability.NONE   # per-layer loss terms add ATTENTION_PROBS (methods.base)

    def train(self, cfg: KLDistillConfig, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]:
        src, tgt = ctx.src, ctx.tgt
        device = tgt.input_device
        rules = stage2_rules()
        train_ex, held_ex = resolve_examples(cfg, base, ctx)
        _check_examples(cfg, (*train_ex, *held_ex))
        if not held_ex:
            raise ValueError("kl_distill needs held-out examples (checkpoint selection)")
        slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
        torch.manual_seed(ctx.method.seed)
        tmap = TrainableMap(base, cfg.adapter, slots, device=device)
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=train_ex, heldout=held_ex,
                              eff_batch=cfg.optim.eff_batch, device=device)
        tmap.recompute = speed.recompute
        obj = PairObjective(src, tgt, ctx.teacher, teacher_topk=teacher_topk(cfg.loss), speed=speed, device=device,
                            memo_train=cfg.optim.steps * cfg.optim.eff_batch > len(train_ex))
        n_params = sum(p.numel() for p in tmap.parameters())
        ctx.log(f"kl_distill: adapter {cfg.adapter.kind} on {slots}, {n_params:,} trainable params; "
                f"{len(train_ex)} train / {len(held_ex)} held-out examples; speed {speed.record()}")

        def heldout_kl() -> float:
            if cfg.heldout.path == "eval_dtype":
                return obj.heldout_kl(held_ex, tmap.fold().to(device), map_dtype=tgt.dtype)
            return obj.heldout_kl(held_ex, tmap)

        def step_loss(examples: Sequence[Example]) -> torch.Tensor:
            weights = reduce_weights(cfg.loss.reduce, examples)
            total = torch.zeros((), device=device)
            for group in plan_batches(examples, max_batch=speed.train_batch, max_tokens=speed.train_tokens):
                values = obj.loss([examples[i] for i in group], tmap, cfg.loss)
                loss = (values * torch.tensor([weights[i] for i in group], device=values.device)).sum()
                loss.backward()
                total += loss.detach().to(device)
            return total

        with tgt.grad_context():
            result = train_loop(tmap, train_ex, optim=cfg.optim, every=cfg.heldout.every, stop=cfg.stop, rules=rules,
                                step_loss=step_loss, heldout_kl=heldout_kl, ckpt=ctx.ckpt, ckpt_name=CKPT_NAME,
                                stop_signal=ctx.stop, log=ctx.log, save_every_s=ckpt_every_s(ctx.speed))
        tmap.load_state_dict(result.best_state)
        record: dict[str, object] = {
            "rule": cfg.stop.kind, "curve": [[s, kl] for s, kl in result.curve], "best_step": result.best_step,
            "best_kl": result.best_kl, "stopped_at": result.stopped_at, "stop_reason": result.stop_reason,
            "steps": cfg.optim.steps, "improved": result.best_step > 0, "selection": cfg.heldout.path,
            "n_train": len(train_ex), "n_heldout": len(held_ex), "trainable_slots": slots,
            "trainable_params": n_params, "speed": speed.record(),
        }
        ctx.log(f"kl_distill: best held-out KL {result.best_kl:.5f} @ step {result.best_step} "
                f"(stopped at {result.stopped_at}, {result.stop_reason})")
        return tmap.fold(), record
