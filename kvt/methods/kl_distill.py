"""Stage 2 ``kl_distill`` (KVLingo): train a TrainableMap adapter on the stage-1 map by the ``LossConfig`` terms between
the receiver over the mapped prefix (student) and on its own cache (teacher); returns the best checkpoint folded.

Student rollouts are sampled once and saved in chunks, so a resumed run trains on identical spans. The untrained
adapter IS the base map, so the step-0 held-out KL can be cached by :func:`step0_key`. Under TP each rank trains its
output heads and the returned map is gathered (same as TP 1 up to float noise).
"""

from __future__ import annotations

import os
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
from kvt.train.loss_terms import kl_copy, reduce_weights, teacher_topk, term_values, traced
from kvt.train.memtrace import MemTrace
from kvt.train.parallel import agree, agree_flag, full_numel

CKPT_NAME = "stage2"
ROLLOUT_CHUNK = 64      # rollouts per resume save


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
    """``examples`` with ``cont`` = the base map's rollout of each prompt, resumable in chunks."""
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
    """Refuse examples without a prefix or with more than ``cont.length`` supervised rows (exactly that in fixed)."""
    for e in examples:
        if not e.prefix or not e.cont:
            raise ValueError(f"stage-2 example {e.id}: empty prefix or continuation")
        n = sum(e.mask)
        if n > cfg.cont.length or (cfg.cont.mode == "fixed" and n != cfg.cont.length):
            raise ValueError(f"stage-2 example {e.id}: {n} supervised rows vs cont.length {cfg.cont.length} "
                             f"({cfg.cont.mode}; data/examples truncates)")


def step0_key(cfg: KLDistillConfig, base: SlotMap, held: Sequence[Example], ctx: Stage2Context,
              rules: object) -> str:
    """Key of everything the step-0 held-out KL depends on."""
    examples = [[e.id, list(e.prefix), list(e.cont), list(e.mask), list(e.source_ids)] + ([e.head] if e.head else [])
                for e in held]  # head 0 keeps older keys unchanged
    digest = ctx.ckpt.fields.get("base") or base.digest()
    payload = {"format": "kvt-step0-kl-v2", "base": digest, "heldout": h16(examples),
               "path": cfg.heldout.path, "adapter": plain(cfg.adapter), "teacher_topk": teacher_topk(cfg.loss),
               "source": plain(ctx.src.spec.identity()), "receiver": plain(ctx.tgt.spec.identity()),
               "globals": plain(rules)}
    weight, ngram = kl_copy(cfg.loss)
    if weight > 0:                  # absent keeps older keys unchanged
        payload["copy"] = [weight, ngram]
    return h16(payload)


def cached_kl0(path: Path, compute: Callable[[], float], log: Callable[[str], None]) -> Callable[[], float]:
    """``compute`` cached in the JSON file ``path`` (read only when every rank can; written by rank 0)."""
    def kl0() -> float:
        stored = None
        if path.is_file():
            try:
                stored = float(atomic.read_json(path)["kl"])  # type: ignore[index]
            except (OSError, ValueError, KeyError, TypeError):
                pass                                   # torn: recompute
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
    requires: ClassVar[Capability] = Capability.NONE   # per-layer loss terms add ATTENTION_PROBS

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
        ov = cfg.adapter_overrides
        overrides = {} if ov is None else {s: ov.adapter for s in ov.slots}
        if set(overrides) - set(slots):
            raise ValueError(f"stage2.adapter_overrides slots {sorted(set(overrides) - set(slots))} are not trainable "
                             f"target slots of the map ({slots})")
        tmap = TrainableMap(base, cfg.adapter, slots, device=device, tp=getattr(tgt, "tp", None), overrides=overrides)
        # a per-layer term: one training example per forward
        per_layer = bool(traced(cfg.loss))
        speed = resolve_speed(ctx.speed, src=src, tgt=tgt, train=train_ex, heldout=held_ex, device=device,
                              trace=trace_bytes(tgt, cfg.loss), map_extra=tmap.extra_bytes())
        copy_weight, copy_ngram = kl_copy(cfg.loss)    # applies to training AND held-out selection
        obj = PairObjective(src, tgt, ctx.teacher, teacher_topk=teacher_topk(cfg.loss), speed=speed, device=device,
                            memo_train=True,     # hidden-state entries are small
                            copy_weight=copy_weight, copy_ngram=copy_ngram)
        n_params = full_numel(tmap)                     # the whole map's, not this rank's share
        tapped = sorted({m.target_slot for m in base.layers if m.target_slot in slots and m.proj is not None})
        ctx.log(f"kl_distill: adapter {cfg.adapter.kind} on {[s for s in slots if s not in overrides]}"
                + ("" if ov is None else f", {plain(ov.adapter)} on {list(ov.slots)}")
                + (f", context taps on {tapped}" if tapped else "") + f"; {n_params:,} trainable params; "
                f"{len(train_ex)} train / {len(held_ex)} held-out examples; speed {speed.record()}")
        copy_frac = None
        if copy_weight > 0:
            flags = [f for e in (*train_ex, *held_ex) for f in obj.copy_flags(e)]
            copy_frac = sum(flags) / max(1, len(flags))
            ctx.log(f"kl_distill: copy-weighted KL x{1 + copy_weight:g} on copy rows ({copy_ngram}-gram in the mapped "
                    f"prefix): {copy_frac:.4f} of {len(flags):,} supervised rows")

        warm = getattr(tgt, "warm_kernels", None)   # autotune now, not at a backward's memory peak
        if callable(warm) and train_ex:
            t0 = time.perf_counter()
            ran = warm(max(len(e.prefix) + len(e.cont) for e in (*train_ex, *held_ex)))
            if ran:
                ctx.log(f"kl_distill: kernels warmed at {len(ran)} lengths up to {max(ran)} tokens "
                        f"({time.perf_counter() - t0:.1f} s)")
        mem = MemTrace(device, ctx.log)

        def heldout_kl() -> float:
            if cfg.heldout.path == "eval_dtype":
                return obj.heldout_kl(held_ex, tmap.fold().to(device), map_dtype=tgt.dtype)
            return obj.heldout_kl(held_ex, tmap)

        smoke = os.environ.get("KVT_SLOT_SMOKE", "") == "1"   # fixq R5: one measured step, then exit (no map)
        n_steps = [0]

        def step_loss(examples: Sequence[Example]) -> torch.Tensor:
            total = torch.zeros((), device=device)
            weights = reduce_weights(cfg.loss.reduce, examples)
            packs = [[i] for i in range(len(examples))] if per_layer else obj.packs(examples)
            if smoke and n_steps[0] == 0:
                slot_smoke(ctx, cfg, obj, tmap, [examples[i] for i in range(len(examples))])
            obj.schedule([[examples[i] for i in pack] for pack in packs])   # tensor parallel: ranks split sources
            t_step = time.perf_counter()
            terms: dict[str, float] = {}
            for pack in packs:
                with mem.pack(sum(len(examples[i].prefix) for i in pack),
                              sum(len(examples[i].cont) for i in pack)) as forward_done:
                    if per_layer:     # per-term values logged (same sum as compute_loss)
                        tv = term_values(cfg.loss, *obj.outs([examples[i] for i in pack], tmap, cfg.loss))
                        for k, v in tv.items():
                            terms[k] = terms.get(k, 0.0) + sum(float(x) * weights[i]
                                                               for i, x in zip(pack, v.detach().unbind(0), strict=True))
                        values = sum(cfg.loss.terms[k].weight * v for k, v in tv.items()).unbind(0)  # type: ignore[union-attr]
                    else:
                        values = obj.losses([examples[i] for i in pack], tmap, cfg.loss).unbind(0)
                    loss = sum(v * weights[i] for i, v in zip(pack, values, strict=True))
                    forward_done()
                    loss.backward()                     # type: ignore[union-attr]
                total += loss.detach().to(device)       # type: ignore[union-attr]
            n_steps[0] += 1
            if per_layer:
                ctx.log(f"kl_distill: step {n_steps[0]} train terms (unweighted, batch mean) "
                        + " ".join(f"{k} {v:.5f}" for k, v in terms.items()))
            if smoke:
                torch.cuda.synchronize(device)
                ctx.log(f"SLOT_SMOKE step forward+backward {time.perf_counter() - t_step:.2f}s for {len(examples)} "
                        f"examples; exiting (smoke)")
                raise SystemExit(0)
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
            "rows_seen": min(len(train_ex), result.stopped_at * cfg.optim.eff_batch),
            "trainable_params": n_params, "speed": speed.record(),
        }
        if copy_frac is not None:
            record["copy_row_frac"] = copy_frac
        ctx.log(f"kl_distill: best held-out KL {result.best_kl:.5f} @ step {result.best_step} "
                f"(stopped at {result.stopped_at}, {result.stop_reason})")
        return tmap.fold(gather=tmap.tp is not None), record


def slot_smoke(ctx: Stage2Context, cfg: KLDistillConfig, obj: PairObjective, tmap: TrainableMap,
               examples: Sequence[Example]) -> None:
    """fixq R5 weight smoke (``KVT_SLOT_SMOKE=1``): per example of the first step, each term's unweighted value (slot_mse
    also over k / v alone) and the global gradient norm of each term alone (all params; k / v-slot params), from the
    untrained adapter. Grads are zeroed afterwards."""
    from kvt.train.loss_terms import LOSS_TERMS, slot_mse_parts
    from kvt.train.parallel import grad_sync

    sync = grad_sync(tmap)
    named = [(n, p) for n, p in tmap.named_parameters() if p.requires_grad]

    def norms() -> tuple[float, float]:
        if sync is not None:
            sync.reduce()
        sq_all = torch.zeros(1, device=named[0][1].device)
        sq_kv = torch.zeros(1, device=named[0][1].device)
        for n, p in named:
            if p.grad is None:
                continue
            g = p.grad.float().square().sum().to(sq_all.device)
            sq_all += g
            if n.split("__")[1:2] in (["k"], ["v"]):
                sq_kv += g
        both = torch.cat([sq_all, sq_kv])
        if tp.active and tp.world > 1:
            both = tp.all_reduce(both)      # shared params counted per rank: an upper bound, same for every term
        return float(both[0].sqrt()), float(both[1].sqrt())

    for j, ex in enumerate(examples):
        t0 = time.perf_counter()
        student, teacher = obj.outs([ex], tmap, cfg.loss)
        vals = term_values(cfg.loss, student, teacher)
        line = [f"SLOT_SMOKE ex {j} prefix {len(ex.prefix)} head {ex.head} cont {len(ex.cont)}"]
        for k, v in vals.items():
            line.append(f"{k} {float(v[0]):.5f}")
            if LOSS_TERMS[k].trace == "slot_kv":
                parts = slot_mse_parts(cfg.loss.terms[k], student, teacher)
                line.append(f"(k {parts['slot_k']:.5f} v {parts['slot_v']:.5f})")
        keys = list(vals)
        for n, k in enumerate(keys):
            for _, p in named:
                p.grad = None
            vals[k][0].backward(retain_graph=n < len(keys) - 1)
            g_all, g_kv = norms()
            line.append(f"|grad {k}| all {g_all:.4g} kv {g_kv:.4g}")
        for _, p in named:
            p.grad = None
        line.append(f"{time.perf_counter() - t0:.1f}s")
        ctx.log(" ".join(line))
        del student, teacher, vals
