"""The one stage-2 optimizer loop (kl_distill; the lora_kl control): deterministic example order from the step, lr
schedule, held-out checks, the stop rule (``kvt.train.stopping``), the best snapshot, Checkpoint resume and the
runner's stop signal. Port of the old ``distill.distill_artifact`` loop.

Step ``s`` (0-based: ``s`` optimizer steps done before it) trains on examples ``(s * eff_batch + j) % n_train`` for
``j < eff_batch`` (``GlobalsConfig.stage2.order = "cyclic"``) at lr :func:`lr_at` ``(s)``, clips the global grad norm
to ``grad_clip`` and takes one AdamW step (betas / eps: ``GlobalsConfig.stage2``). Held-out checks run before training
(keyed 0, when ``stage2.heldout_at_step0``: the untrained start, e.g. the stage-1 map, is a candidate) and after every
``HeldoutConfig.every``-th step and the last one (keyed by the steps done); a new best is snapshotted. The result holds
the best snapshot.

Resume (``ckpt.save(ckpt_name, ...)`` at a check at most every ``ckpt_every_s`` seconds (0 = every check), and when
pausing): the parameters, the AdamW state, the best snapshot, the stopper and the steps done (floats as
``float.hex``). A resumed run continues at the saved step and is the uninterrupted run up to float noise (the order
and the schedule are functions of the step).

Stop signal (checked after every step): ``finalize`` = stop now and return the best so far; ``pause`` = save the state
and raise :class:`TrainingPaused` (the step exits; a re-run resumes).

Tensor parallelism (``kvt.train.parallel``; a TrainableMap of a head-sharded receiver, ``params.tp``): after backward
the shared gradients are all-reduced and the clip uses the whole map's norm (:class:`~kvt.train.parallel.GradSync`);
held-out values, the stop signal and save decisions are rank 0's on every rank; each rank saves and resumes its own
columns under :func:`~kvt.train.parallel.rank_name` (a resume needs every rank's state at the same step). At TP 1 none
of this runs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kvt.config.load import load_globals
from kvt.config.schema import OptimConfig, SpeedConfig, Stage2Rules, StopConfig
from kvt.data.base import Example
from kvt.store.checkpoint import Checkpoint
from kvt.train.base import StopSignal
from kvt.train.parallel import agree, agree_flag, agreed_signal, grad_sync, rank_name
from kvt.train.stopping import PatienceTracker, stopper


class TrainingPaused(RuntimeError):
    """``kvt stop --pause`` reached the loop: the state is saved; re-running the step resumes it."""


def stage2_rules() -> Stage2Rules:
    """``GlobalsConfig.stage2`` (``load_globals()``, the root the run keys hash) after refusing a rule value this code
    does not implement (the single-value rules are Literals so a new value fails here, not silently)."""
    r = load_globals().stage2
    if (r.rows, r.order, r.heldout_metric) != ("after_token", "cyclic", "forward_kl"):
        raise NotImplementedError(f"stage 2 implements rows after_token, order cyclic, heldout_metric forward_kl; got "
                                  f"{r.rows}, {r.order}, {r.heldout_metric}")
    return r


def ckpt_every_s(speed: SpeedConfig) -> float:
    """Seconds between resume saves (``SpeedConfig.ckpt_every_s``; ``auto`` = 0: every held-out check)."""
    return 0.0 if speed.ckpt_every_s == "auto" else float(speed.ckpt_every_s)


def lr_at(step: int, optim: OptimConfig) -> float:
    """lr of optimizer step ``step`` (0-based): linear warmup over ``warmup_steps`` steps, then constant or cosine to 0
    at ``steps`` (old ``distill._cosine_lr``)."""
    warmup = optim.warmup_steps
    if step < warmup:
        return optim.lr * (step + 1) / warmup
    if optim.schedule == "constant":
        return optim.lr
    progress = (step - warmup) / max(1, optim.steps - warmup)
    return optim.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def step_examples(step: int, n_train: int, eff_batch: int) -> list[int]:
    """Train indices of optimizer step ``step`` (0-based)."""
    return [(step * eff_batch + j) % n_train for j in range(eff_batch)]


@dataclass
class LoopResult:
    best_step: int
    best_kl: float
    stopped_at: int
    curve: list[tuple[int, float]]
    best_state: dict[str, Tensor]
    stop_reason: str = "steps"          # steps | early_stop | finalize


def optim_tensors(named: Sequence[tuple[str, nn.Parameter]], opt: torch.optim.Optimizer) -> dict[str, Tensor]:
    """Resume tensors of the parameters (``p.<name>``) and their optimizer state (``o.<i>.<key>``), on CPU."""
    tensors = {f"p.{n}": p.detach().to("cpu") for n, p in named}
    for i, (_n, p) in enumerate(named):
        for k, v in opt.state.get(p, {}).items():
            t = v if torch.is_tensor(v) else torch.tensor(float(v))
            tensors[f"o.{i}.{k}"] = (t.reshape(-1) if t.ndim == 0 else t).detach().to("cpu")
    return tensors


def load_optim_tensors(tensors: dict[str, Tensor], named: Sequence[tuple[str, nn.Parameter]],
                       opt: torch.optim.Optimizer) -> None:
    """Inverse of :func:`optim_tensors` (into the live parameters and optimizer)."""
    with torch.no_grad():
        for n, p in named:
            p.copy_(tensors[f"p.{n}"].to(p.device, p.dtype))
    state = {}
    for i, (_n, p) in enumerate(named):
        st = {k.split(".", 2)[2]: v for k, v in tensors.items() if k.startswith(f"o.{i}.")}
        if st:
            state[i] = {k: (v.reshape(()) if k == "step" else v.to(p.device)) for k, v in st.items()}
    opt.load_state_dict({"state": state, "param_groups": opt.state_dict()["param_groups"]})


def _save(ckpt: Checkpoint, name: str, done: int, named: list[tuple[str, nn.Parameter]],
          opt: torch.optim.Optimizer, best: dict[str, Tensor], tracker: PatienceTracker) -> None:
    tensors = optim_tensors(named, opt) | {f"best.{n}": t.to("cpu") for n, t in best.items()}
    ckpt.save(name, tensors, {"done": done, "tracker": tracker.state(), "names": [n for n, _ in named]})


def _load(ckpt: Checkpoint, name: str, named: list[tuple[str, nn.Parameter]], opt: torch.optim.Optimizer,
          tracker: PatienceTracker) -> tuple[int, dict[str, Tensor]] | None:
    got = ckpt.load(name)
    done = None if got is None else got[1].get("done")
    same = agree_flag(agree(done) == done)           # tensor parallel: every rank's state at one step (or none)
    if got is None or not same:
        return None
    tensors, state = got
    if list(state.get("names", [])) != [n for n, _ in named]:
        raise ValueError(f"checkpoint {name}: parameter names differ from this run's (same job_key and fields)")
    load_optim_tensors(tensors, named, opt)
    tracker.load(state["tracker"])  # type: ignore[arg-type]
    return int(state["done"]), {n: tensors[f"best.{n}"].to(p.device, p.dtype) for n, p in named}  # type: ignore[arg-type]


def train_loop(params: nn.Module, train: Sequence[Example], *, optim: OptimConfig, every: int, stop: StopConfig,
               rules: Stage2Rules, step_loss: Callable[[Sequence[Example]], Tensor],
               heldout_kl: Callable[[], float], ckpt: Checkpoint, ckpt_name: str, stop_signal: StopSignal,
               log: Callable[[str], None], save_every_s: float = 0.0,
               heldout_kl0: Callable[[], float] | None = None) -> LoopResult:
    """Train the trainable parameters of ``params`` to the stop rule (module doc).

    ``step_loss(examples)`` gets one step's ``eff_batch`` examples and returns the step loss. It may backpropagate it
    itself, e.g. in padded micro-batches, and return it detached; a returned loss that still requires grad is
    backpropagated here. ``heldout_kl()`` = the selection metric of the CURRENT parameters (no grad);
    ``heldout_kl0()`` = the step-0 one (default ``heldout_kl``; a caller may serve it from a cache). Resume state
    goes through ``ckpt`` (whose ``job_key`` / ``fields`` pin the run) under ``ckpt_name``."""
    named = [(n, p) for n, p in params.named_parameters() if p.requires_grad]
    if not named:
        raise ValueError("train_loop: nothing to train")
    if not train:
        raise ValueError("train_loop: no training examples")
    plist = [p for _, p in named]
    opt = torch.optim.AdamW(plist, lr=optim.lr, betas=tuple(rules.betas), eps=rules.eps,  # type: ignore[arg-type]
                            weight_decay=optim.weight_decay)
    tracker = stopper(stop)
    sync = grad_sync(params)                 # tensor parallel only (module doc)
    ckpt_name = rank_name(ckpt_name)

    def snapshot() -> dict[str, Tensor]:
        return {n: p.detach().clone() for n, p in named}

    loaded = _load(ckpt, ckpt_name, named, opt, tracker)
    if loaded is not None:
        start, best = loaded
        log(f"stage 2 resumed after step {start}/{optim.steps} (best held-out KL {tracker.best:.5f} @ "
            f"{tracker.best_step}, {tracker.bad} checks without a new best)")
    else:
        start, best = 0, snapshot()
        if rules.heldout_at_step0:
            kl0 = agree((heldout_kl if heldout_kl0 is None else heldout_kl0)())
            tracker.update(0, kl0)
            log(f"stage 2 step 0 (untrained) held-out KL {kl0:.5f}")
        _save(ckpt, ckpt_name, 0, named, opt, best, tracker)
    last_save = time.monotonic()
    done, reason = start, "steps"
    t0 = time.perf_counter()
    for step in range(start, optim.steps):
        if tracker.should_stop:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, optim)
        opt.zero_grad(set_to_none=True)
        loss = step_loss([train[i] for i in step_examples(step, len(train), optim.eff_batch)])
        if loss.requires_grad:
            loss.backward()
        if sync is None:
            torch.nn.utils.clip_grad_norm_(plist, optim.grad_clip)
        else:
            sync.reduce()
            sync.clip(optim.grad_clip)
        opt.step()
        done = step + 1
        saved = False
        if done % every == 0 or done == optim.steps:
            kl = agree(heldout_kl())
            if tracker.update(done, kl):
                best = snapshot()
            if agree(time.monotonic() - last_save >= save_every_s):
                _save(ckpt, ckpt_name, done, named, opt, best, tracker)
                saved, last_save = True, time.monotonic()
            log(f"stage 2 step {done}/{optim.steps}: train loss {float(loss.detach()):.5f}, held-out KL {kl:.5f} (best "
                f"{tracker.best:.5f} @ {tracker.best_step}), {(time.perf_counter() - t0) / (done - start):.2f}s/step")
            if tracker.should_stop:
                log(f"stage 2 early stop at step {done}")
                break
        signal = agreed_signal(stop_signal)
        if signal == "finalize":
            reason = "finalize"
            log(f"stage 2 finalized by the stop signal at step {done}: best held-out KL {tracker.best:.5f} @ "
                f"{tracker.best_step}")
            break
        if signal == "pause":
            if not saved:
                _save(ckpt, ckpt_name, done, named, opt, best, tracker)
            log(f"stage 2 paused at step {done} (state saved)")
            raise TrainingPaused(f"paused at step {done}")
    if reason != "finalize" and tracker.should_stop:
        reason = "early_stop"
    return LoopResult(best_step=int(tracker.best_step or 0), best_kl=tracker.best, stopped_at=done,
                      curve=sorted(tracker.curve.items()), best_state=best, stop_reason=reason)
