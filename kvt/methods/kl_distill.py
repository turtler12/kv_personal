"""Stage 2 ``kl_distill`` (KVLingo): a TrainableMap adapter (``AdapterConfig``) on the stage-1 map, trained by the
``LossConfig`` terms between the receiver over the mapped prefix (student) and the receiver on its own cache (teacher),
one example or one pack of short examples per forward (``kvt.train.batching``), on ``kvt.train.loop``. Returns the best checkpoint folded into a SlotMap.

Data: ``ctx.data`` (``Stage2Data``; supervised rows = ``Example.mask``). Student continuations (``cont.source =
"student"``: train and held-out; ``heldout.source = "student"``: held-out only) are the base map's own rollouts from
``ctx.rollout`` on the prompt-only examples (which returns them with their masks), sampled once before training and
saved to ``ctx.ckpt`` every :data:`ROLLOUT_CHUNK` examples, so a crash resumes mid-rollout and a resumed run trains on
the identical spans (GPU sampling is not bitwise reproducible).

Held-out check (``HeldoutConfig``): every ``every`` steps; ``path = "train_fp32"`` scores the training objective's
forward KL (TrainableMap in fp32, frozen prefix; old ``DocObjective.loss(pure_kl=True)``), ``"eval_dtype"`` the eval
path (the folded SlotMap applied in the receiver dtype on a plain cache; old ``task_stage2.TraceKL``).

Step 0: the untrained adapter IS the base map (lowrank ``B = 0``, mlp ``V = 0``: a residual of exactly zero; full
``W = W0``), so the step-0 held-out KL is a function of the base map, the held-out examples, the check path, the
adapter, the top-K setting, the two models and globals ``stage2`` only. With ``SpeedConfig.heldout_teacher_disk`` it
is kept on hot disk under that key (:func:`step0_key`, ``_hot/teacher/<receiver>/step0-<key>.json``), so a run that
changes only other stage-2 knobs (lr, steps, loss weights, ...) reads it instead of running the whole check again
(exact: the same deterministic forwards).

Seed: ``MethodConfig.seed`` seeds the global RNG right before the adapter init (the only random draw).

Tensor parallelism (``docs/TP.md``): on a head-sharded receiver (``tgt.tp``) each rank trains the TrainableMap of its
OUTPUT heads (``TrainableMap(..., tp=plan)``: the input-side parameters are drawn exactly as at TP 1 on every rank),
the student / teacher forwards run sharded with identical logits on every rank, the loop all-reduces the shared
gradients (``kvt.train.parallel``) and the returned map is every rank's heads gathered (``fold(gather=True)``), the
same SlotMap as TP 1 up to float noise. The step-0 file is read when every rank can and written by rank 0.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import torch

from kvt import paths
from kvt.config.keys import h16, plain
from kvt.config.schema import KLDistillConfig
from kvt.data.base import Example
from kvt.dist import tp
from kvt.maps.artifact import SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.base import Record, Stage2Context, register_stage2
from kvt.models.base import Capability
from kvt.store import atomic
from kvt.train.batching import PairObjective, resolve_speed, trace_bytes
from kvt.train.loop import ckpt_every_s, stage2_rules, train_loop
from kvt.train.loss_terms import kl_copy, reduce_weights, teacher_topk, traced
from kvt.train.memtrace import MemTrace
from kvt.train.parallel import agree, agree_flag, full_numel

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


def step0_key(cfg: KLDistillConfig, base: SlotMap, held: Sequence[Example], ctx: Stage2Context,
              rules: object) -> str:
    """What the step-0 held-out KL is a function of (module doc)."""
    examples = [[e.id, list(e.prefix), list(e.cont), list(e.mask), list(e.source_ids)] for e in held]
    digest = ctx.ckpt.fields.get("base") or base.digest()     # kvt.fit pins the stage-2 checkpoint to the base digest
    payload = {"format": "kvt-step0-kl-v2", "base": digest, "heldout": h16(examples),
               "path": cfg.heldout.path, "adapter": plain(cfg.adapter), "teacher_topk": teacher_topk(cfg.loss),
               "source": plain(ctx.src.spec.identity()), "receiver": plain(ctx.tgt.spec.identity()),
               "globals": plain(rules)}
    weight, ngram = kl_copy(cfg.loss)
    if weight > 0:                  # the copy-weighted selection KL (KLTerm.copy_weight); absent = every old key
        payload["copy"] = [weight, ngram]
    return h16(payload)


def cached_kl0(path: Path, compute: Callable[[], float], log: Callable[[str], None]) -> Callable[[], float]:
    """``compute`` served from / stored to the JSON file ``path`` (tensor parallel: read when every rank read it, rank
    0's value; written by rank 0)."""
    def kl0() -> float:
        stored = None
        if path.is_file():
            try:
                stored = float(atomic.read_json(path)["kl"])  # type: ignore[index]
            except (OSError, ValueError, KeyError, TypeError):
                pass                                   # torn / unreadable: recompute and rewrite
        if agree_flag(stored is not None):
            log(f"stage 2 step 0 held-out KL from {path.name}")
            return agree(stored)
        kl = compute()
        if tp.is_main:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_json_atomic(path, {"kl": kl}, allow_nan=True)
        return kl
    return kl0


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
        tmap = TrainableMap(base, cfg.adapter, slots, device=device, tp=getattr(tgt, "tp", None))
        # a per-layer term (attn_map / attn_out / hidden): one training example per forward, planned with its trace
        per_layer = bool(traced(cfg.loss))
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=train_ex, heldout=held_ex, device=device,
                              trace=trace_bytes(tgt, cfg.loss))
        copy_weight, copy_ngram = kl_copy(cfg.loss)    # copy-weighted KL: training AND held-out selection (one knob)
        obj = PairObjective(src, tgt, ctx.teacher, teacher_topk=teacher_topk(cfg.loss), speed=speed, device=device,
                            memo_train=True,     # hidden-state entries are small: every teacher is kept (and on disk)
                            copy_weight=copy_weight, copy_ngram=copy_ngram)
        n_params = full_numel(tmap)                     # the whole map's (tensor parallel: not this rank's share)
        ctx.log(f"kl_distill: adapter {cfg.adapter.kind} on {slots}, {n_params:,} trainable params; "
                f"{len(train_ex)} train / {len(held_ex)} held-out examples; speed {speed.record()}")
        copy_frac = None
        if copy_weight > 0:
            flags = [f for e in (*train_ex, *held_ex) for f in obj.copy_flags(e)]
            copy_frac = sum(flags) / max(1, len(flags))
            ctx.log(f"kl_distill: copy-weighted KL x{1 + copy_weight:g} on copy rows ({copy_ngram}-gram in the mapped "
                    f"prefix): {copy_frac:.4f} of {len(flags):,} supervised rows")

        warm = getattr(tgt, "warm_kernels", None)   # length-bucketed kernel autotunes now, not at a backward's peak
        if callable(warm) and train_ex:
            t0 = time.perf_counter()
            ran = warm(max(len(e.prefix) + len(e.cont) for e in (*train_ex, *held_ex)))
            if ran:
                ctx.log(f"kl_distill: kernels warmed at {len(ran)} lengths up to {max(ran)} tokens "
                        f"({time.perf_counter() - t0:.1f} s)")
        mem = MemTrace(device, ctx.log)                 # KVT_MEM_TRACE / KVT_MEM_HISTORY (off by default)

        def heldout_kl() -> float:
            if cfg.heldout.path == "eval_dtype":
                return obj.heldout_kl(held_ex, tmap.fold().to(device), map_dtype=tgt.dtype)
            return obj.heldout_kl(held_ex, tmap)

        def step_loss(examples: Sequence[Example]) -> torch.Tensor:
            total = torch.zeros((), device=device)
            weights = reduce_weights(cfg.loss.reduce, examples)
            packs = [[i] for i in range(len(examples))] if per_layer else obj.packs(examples)  # traces: unpacked
            obj.schedule([[examples[i] for i in pack] for pack in packs])   # tensor parallel: ranks split sources
            for pack in packs:                          # one forward + backward per pack of examples
                with mem.pack(sum(len(examples[i].prefix) for i in pack),
                              sum(len(examples[i].cont) for i in pack)) as forward_done:
                    values = obj.losses([examples[i] for i in pack], tmap, cfg.loss).unbind(0)
                    loss = sum(v * weights[i] for i, v in zip(pack, values, strict=True))
                    forward_done()
                    loss.backward()                     # type: ignore[union-attr]
                total += loss.detach().to(device)       # type: ignore[union-attr]
            return total

        kl0 = heldout_kl
        if ctx.speed.heldout_teacher_disk:
            key = step0_key(cfg, base, held_ex, ctx, rules)
            kl0 = cached_kl0(paths.teacher_path(tgt.spec.name, f"step0-{key}").with_suffix(".json"), heldout_kl,
                             ctx.log)
        with tgt.grad_context():
            result = train_loop(tmap, train_ex, optim=cfg.optim, every=cfg.heldout.every, stop=cfg.stop, rules=rules,
                                step_loss=step_loss, heldout_kl=heldout_kl, ckpt=ctx.ckpt, ckpt_name=CKPT_NAME,
                                stop_signal=ctx.stop, log=ctx.log, save_every_s=ckpt_every_s(ctx.speed),
                                heldout_kl0=kl0)
        ctx.teacher.flush()
        tmap.load_state_dict(result.best_state)
        record: dict[str, object] = {
            "rule": cfg.stop.kind, "curve": [[s, kl] for s, kl in result.curve], "best_step": result.best_step,
            "best_kl": result.best_kl, "stopped_at": result.stopped_at, "stop_reason": result.stop_reason,
            "steps": cfg.optim.steps, "improved": result.best_step > 0, "selection": cfg.heldout.path,
            "n_train": len(train_ex), "n_heldout": len(held_ex), "trainable_slots": slots,
            "trainable_params": n_params, "speed": speed.record(),
        }
        if copy_frac is not None:
            record["copy_row_frac"] = copy_frac
        ctx.log(f"kl_distill: best held-out KL {result.best_kl:.5f} @ step {result.best_step} "
                f"(stopped at {result.stopped_at}, {result.stop_reason})")
        return tmap.fold(gather=tmap.tp is not None), record
