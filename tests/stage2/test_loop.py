"""train_loop: schedule, stop rules (step 0 can win), stop signal, resume."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from kvt.config.schema import FixedBest, OptimConfig
from kvt.store.checkpoint import Checkpoint
from kvt.train.loop import TrainingPaused, lr_at, stage2_rules, step_examples, train_loop
from kvt.train.stopping import STOPPERS, PatienceTracker, stopper
from tests.stage2.conftest import Logs, ScriptedStop, optim_cfg, stop_cfg, toy_examples


def _optim(**kw: object) -> OptimConfig:
    return optim_cfg(**{**dict(steps=10, eff_batch=2, lr=1.0, schedule="cosine", warmup_frac=0.2), **kw})


def test_lr_schedule_old_formula() -> None:
    o = _optim()
    assert [lr_at(s, o) for s in range(3)] == [0.5, 1.0, 1.0]
    assert lr_at(9, o) == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))
    c = _optim(schedule="constant", warmup_frac=0.0)
    assert [lr_at(s, c) for s in (0, 5, 9)] == [1.0, 1.0, 1.0]       # warmup = max(1, 0) = 1 step at lr * 1 / 1
    assert step_examples(3, 5, 2) == [1, 2]


def test_patience_tracker() -> None:
    t = PatienceTracker(patience=2, min_delta=0.1)
    assert t.update(0, 1.0) and not t.update(1, 0.95) and t.update(2, 0.85)
    assert not t.update(3, float("nan")) and not t.should_stop and not t.update(4, 0.9) and t.should_stop
    u = PatienceTracker(2, 0.1)
    u.load(t.state())
    assert (u.best, u.best_step, u.bad, u.curve.keys()) == (t.best, t.best_step, t.bad, t.curve.keys())
    assert set(STOPPERS) == {"early_stop", "fixed_best"}
    f = stopper(FixedBest())
    assert f.update(0, 1.0) and not f.update(1, 1.0) and f.update(2, 0.99) and not f.should_stop


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(3))


def _run(kls: list[float], *, rule: str, patience: int = 2, steps: int = 8, stop: ScriptedStop | None = None,
         root: Path, module: _Toy | None = None, at_step0: bool = True):  # noqa: ANN202
    m = module or _Toy()
    it = iter(kls)
    ex = toy_examples(4, seed=0)

    def step_loss(batch):  # noqa: ANN001, ANN202
        return (m.w - torch.ones(3)).square().sum()

    res = train_loop(m, ex, optim=_optim(steps=steps, schedule="constant" if rule == "early_stop" else "cosine"),
                     every=1, stop=stop_cfg(rule, patience),
                     rules=replace(stage2_rules(), heldout_at_step0=at_step0), step_loss=step_loss, heldout_kl=lambda: next(it), ckpt=Checkpoint("j", {"a": 1}, root=root),
                     ckpt_name="s2", stop_signal=stop or ScriptedStop(), log=Logs())
    return res, m


def test_early_stop_selects_best(tmp_path: Path) -> None:
    res, _ = _run([1.0, 0.9, 0.8, 0.85, 0.86, 0.1], rule="early_stop", root=tmp_path)
    assert (res.best_step, res.stopped_at, res.stop_reason) == (2, 4, "early_stop")
    assert [s for s, _ in res.curve] == [0, 1, 2, 3, 4]


def test_step_zero_can_win(tmp_path: Path) -> None:
    res, m = _run([0.5, 0.6, 0.7, 0.4], rule="early_stop", root=tmp_path)
    assert res.best_step == 0 and res.stopped_at == 2
    assert torch.equal(res.best_state["w"], torch.zeros(3)) and not torch.equal(m.w.detach(), torch.zeros(3))


def test_step0_not_a_candidate(tmp_path: Path) -> None:
    res, _ = _run([0.9, 0.95, 0.97], rule="fixed_best", steps=3, root=tmp_path, at_step0=False)
    assert [s for s, _ in res.curve] == [1, 2, 3] and res.best_step == 1


def test_fixed_best_runs_all_steps(tmp_path: Path) -> None:
    res, _ = _run([1.0, 0.9, 0.95, 0.97, 0.99, 0.98, 0.97, 0.96, 0.95], rule="fixed_best", root=tmp_path)
    assert (res.best_step, res.stopped_at, res.stop_reason) == (1, 8, "steps")


def test_finalize_and_pause(tmp_path: Path) -> None:
    res, _ = _run([1.0, 0.9, 0.8, 0.7, 0.6], rule="fixed_best", stop=ScriptedStop(at=3, answer="finalize"),
                  root=tmp_path / "f")
    assert (res.stopped_at, res.stop_reason, res.best_step) == (3, "finalize", 3)
    with pytest.raises(TrainingPaused):
        _run([1.0, 0.9, 0.8, 0.7], rule="fixed_best", stop=ScriptedStop(at=2), root=tmp_path / "p")
    # resume: continues at step 2 (no new step-0 check), same tracker
    res2, _ = _run([0.75, 0.5, 0.6, 0.65, 0.7, 0.71], rule="fixed_best", root=tmp_path / "p")
    assert [s for s, _ in res2.curve] == list(range(9)) and res2.best_step == 4


def test_resumed_checkpoint_can_finalize_before_another_step(tmp_path: Path) -> None:
    root = tmp_path / "resume-finalize"
    with pytest.raises(TrainingPaused):
        _run([1.0, 0.9, 0.8], rule="fixed_best", stop=ScriptedStop(at=2), root=root)

    res, _ = _run(
        [999.0],
        rule="fixed_best",
        stop=ScriptedStop(at=1, answer="finalize"),
        root=root,
    )

    assert (res.stopped_at, res.stop_reason, res.best_step) == (2, "finalize", 2)
    assert [step for step, _ in res.curve] == [0, 1, 2]


def test_resume_bitwise_toy(tmp_path: Path) -> None:
    kls = [1.0, 0.9, 0.8, 0.85, 0.7, 0.75, 0.72, 0.71, 0.69]
    ref, m_ref = _run(kls, rule="fixed_best", root=tmp_path / "a")
    with pytest.raises(TrainingPaused):
        _run(kls, rule="fixed_best", stop=ScriptedStop(at=5), root=tmp_path / "b")
    res, m = _run(kls[6:], rule="fixed_best", root=tmp_path / "b")
    assert res.curve == ref.curve and res.best_step == ref.best_step
    assert torch.allclose(m.w, m_ref.w, atol=1e-6, rtol=0)
