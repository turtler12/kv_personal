"""The one stage-2 optimizer loop (kl_distill; the lora_kl control): deterministic example order from the step, lr
schedule, held-out checks (step 0 = the untrained start, e.g. the stage-1 map), the patience rule, the best snapshot,
Checkpoint resume and the runner's stop signal. Port of the old ``distill.distill_artifact`` loop (and the GLM
``glm5_map._distill`` copy of it).

Step ``s`` (0-based: ``s`` optimizer steps done before it) trains on examples ``(s * eff_batch + j) % n_train`` for
``j < eff_batch`` at lr :func:`lr_at` ``(s)``, clips the global grad norm to ``grad_clip`` and takes one AdamW step.
Held-out checks run before training (keyed 0) and after every ``eval_every``-th step and the last one (keyed by the
steps done). A check is a new best iff ``kl < best * (1 - min_delta)`` (NaN never is): the best parameters are
snapshotted. ``early_stop`` stops after ``patience`` checks without a new best; ``fixed_best`` runs every step. The
result holds the best snapshot (step 0 = the untrained parameters can win).

Resume (``ckpt.save(ckpt_name, ...)`` at every check, and when pausing): the parameters, the AdamW state, the best
snapshot, the tracker and the steps done (floats as ``float.hex``). A resumed run continues at the saved step and is
the uninterrupted run up to float noise (the order and the schedule are functions of the step).

Stop signal (checked after every step): ``finalize`` = stop now and return the best so far; ``pause`` = save the state
and raise :class:`TrainingPaused` (the step exits; a re-run resumes).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from kvt.config.schema import OptimConfig, StopConfig
from kvt.data.base import Example
from kvt.store.checkpoint import Checkpoint, hexf, unhexf
from kvt.train.base import StopSignal


class TrainingPaused(RuntimeError):
    """``kvt stop --pause`` reached the loop: the state is saved; re-running the step resumes it."""


@dataclass
class PatienceTracker:
    """The early-stopping rule over checks ``(step, value)``, lower is better (old ``early_stop.PatienceTracker``).

    ``update`` returns True for a new best (``value < best * (1 - min_delta)``; NaN never is); any other check adds
    one to ``bad``; ``should_stop`` once ``bad >= patience``. ``curve`` = every check. Shared with attn_calib."""

    patience: int
    min_delta: float
    best: float = math.inf
    best_step: int | None = None
    bad: int = 0
    curve: dict[int, float] = field(default_factory=dict)

    def update(self, step: int, value: float) -> bool:
        """Record a check; True when it is a new best."""
        self.curve[int(step)] = float(value)
        if value == value and value < self.best * (1.0 - self.min_delta):
            self.best, self.best_step, self.bad = float(value), int(step), 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience

    def state(self) -> dict[str, object]:
        """JSON state, floats bit-exact (``float.hex``)."""
        return {"best": hexf(self.best), "best_step": self.best_step, "bad": self.bad,
                "curve": [[k, hexf(v)] for k, v in sorted(self.curve.items())]}

    def load(self, state: Mapping[str, object]) -> None:
        self.best = unhexf(str(state["best"]))
        bs = state["best_step"]
        self.best_step = None if bs is None else int(bs)  # type: ignore[arg-type]
        self.bad = int(state["bad"])  # type: ignore[arg-type]
        self.curve = {int(k): unhexf(v) for k, v in state["curve"]}  # type: ignore[union-attr]


def lr_at(step: int, optim: OptimConfig) -> float:
    """lr of optimizer step ``step`` (0-based): linear warmup over ``max(1, int(warmup_frac * steps))`` steps, then
    constant or cosine to 0 at ``steps`` (old ``distill._cosine_lr``)."""
    warmup = max(1, int(optim.warmup_frac * optim.steps))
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


def _trainable(params: nn.Module) -> list[tuple[str, nn.Parameter]]:
    named = [(n, p) for n, p in params.named_parameters() if p.requires_grad]
    if not named:
        raise ValueError("train_loop: nothing to train")
    return named


def _save(ckpt: Checkpoint, name: str, done: int, named: list[tuple[str, nn.Parameter]],
          opt: torch.optim.Optimizer, best: dict[str, Tensor], tracker: PatienceTracker) -> None:
    tensors: dict[str, Tensor] = {}
    for i, (n, p) in enumerate(named):
        tensors[f"p.{n}"] = p.detach()
        for k, v in opt.state.get(p, {}).items():
            t = v if torch.is_tensor(v) else torch.tensor(float(v))
            tensors[f"o.{i}.{k}"] = t.detach().reshape(-1) if t.ndim == 0 else t.detach()
    tensors.update({f"best.{n}": t for n, t in best.items()})
    ckpt.save(name, {k: v.to("cpu") for k, v in tensors.items()},
              {"done": done, "tracker": tracker.state(), "names": [n for n, _ in named]})


def _load(ckpt: Checkpoint, name: str, named: list[tuple[str, nn.Parameter]], opt: torch.optim.Optimizer,
          tracker: PatienceTracker) -> tuple[int, dict[str, Tensor]] | None:
    got = ckpt.load(name)
    if got is None:
        return None
    tensors, state = got
    if list(state.get("names", [])) != [n for n, _ in named]:
        raise ValueError(f"checkpoint {name}: parameter names differ from this run's (same job_key and fields)")
    with torch.no_grad():
        for n, p in named:
            p.copy_(tensors[f"p.{n}"].to(p.device, p.dtype))
    opt_state = {}
    for i, (_n, p) in enumerate(named):
        st = {k.split(".", 2)[2]: v for k, v in tensors.items() if k.startswith(f"o.{i}.")}
        if st:
            opt_state[i] = {k: (v.reshape(()) if k == "step" else v.to(p.device)) for k, v in st.items()}
    opt.load_state_dict({"state": opt_state, "param_groups": opt.state_dict()["param_groups"]})
    best = {n: tensors[f"best.{n}"].to(p.device, p.dtype) for n, p in named}
    tracker.load(state["tracker"])  # type: ignore[arg-type]
    return int(state["done"]), best  # type: ignore[arg-type]


def train_loop(params: nn.Module, train: Sequence[Example], *, optim: OptimConfig, stop: StopConfig,
               step_loss: Callable[[Sequence[Example]], Tensor], heldout_kl: Callable[[], float],
               ckpt: Checkpoint, ckpt_name: str, stop_signal: StopSignal, log: Callable[[str], None]) -> LoopResult:
    """Train the trainable parameters of ``params`` to the stop rule (module doc).

    ``step_loss(examples)`` gets one step's ``eff_batch`` examples and returns the step loss (mean over them). It may
    backpropagate it itself, e.g. in padded micro-batches, and return it detached; a returned loss that still requires
    grad is backpropagated here. ``heldout_kl()`` = the selection metric of the CURRENT parameters (no grad). Resume
    state goes through ``ckpt`` (whose ``job_key`` / ``fields`` pin the run) under ``ckpt_name``."""
    named = _trainable(params)
    plist = [p for _, p in named]
    opt = torch.optim.AdamW(plist, lr=optim.lr, weight_decay=optim.weight_decay)
    tracker = PatienceTracker(stop.patience, stop.min_delta)
    early = stop.rule == "early_stop"
    n_train = len(train)
    if n_train == 0:
        raise ValueError("train_loop: no training examples")

    def snapshot() -> dict[str, Tensor]:
        return {n: p.detach().clone() for n, p in named}

    loaded = _load(ckpt, ckpt_name, named, opt, tracker)
    if loaded is not None:
        start, best = loaded
        log(f"stage 2 resumed after step {start}/{optim.steps} (best held-out KL {tracker.best:.5f} @ "
            f"{tracker.best_step}, {tracker.bad} checks without a new best)")
    else:
        kl0 = heldout_kl()
        tracker.update(0, kl0)
        best = snapshot()
        start = 0
        _save(ckpt, ckpt_name, 0, named, opt, best, tracker)
        log(f"stage 2 step 0 (untrained) held-out KL {kl0:.5f}")
    done, reason = start, "steps"
    t0 = time.perf_counter()
    for step in range(start, optim.steps):
        if early and tracker.should_stop:
            reason = "early_stop"
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, optim)
        opt.zero_grad(set_to_none=True)
        loss = step_loss([train[i] for i in step_examples(step, n_train, optim.eff_batch)])
        if loss.requires_grad:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(plist, optim.grad_clip)
        opt.step()
        done = step + 1
        saved = False
        if done % stop.eval_every == 0 or done == optim.steps:
            kl = heldout_kl()
            if tracker.update(done, kl):
                best = snapshot()
            _save(ckpt, ckpt_name, done, named, opt, best, tracker)
            saved = True
            log(f"stage 2 step {done}/{optim.steps}: train loss {float(loss.detach()):.5f}, held-out KL {kl:.5f} (best "
                f"{tracker.best:.5f} @ {tracker.best_step}), {(time.perf_counter() - t0) / (done - start):.2f}s/step")
            if early and tracker.should_stop:
                reason = "early_stop"
                log(f"stage 2 early stop at step {done} (patience {stop.patience})")
                break
        signal = stop_signal.requested()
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
    if early and tracker.should_stop:
        reason = "early_stop"
    return LoopResult(best_step=int(tracker.best_step or 0), best_kl=tracker.best, stopped_at=done,
                      curve=sorted(tracker.curve.items()), best_state=best, stop_reason=reason)
