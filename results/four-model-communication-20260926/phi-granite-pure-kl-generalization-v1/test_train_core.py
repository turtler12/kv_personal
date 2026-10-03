from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).parent
for n in ("objective_switch",):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
    assert s is not None and s.loader is not None
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.modules[n] = m
s = importlib.util.spec_from_file_location("continuation_train", HERE / "train_core.py")
assert s is not None and s.loader is not None
core = importlib.util.module_from_spec(s)
s.loader.exec_module(core)


def schedule():
    ids = [f"case-{i}" for i in range(128)]
    return [
        {
            "continuation_step": s,
            "cumulative_step": 128 + s,
            "epoch": 1 + (s - 1) // 128,
            "case_id": ids[(s - 1) % 128],
        }
        for s in range(1, 2049)
    ]


def test_train_2048_exact_schedule_and_fixed_checkpoint(monkeypatch):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = []
    checkpoints = []
    summary = core.train_2048(
        object(),
        object(),
        schedule(),
        lambda _r: (object(), object(), {}),
        object(),
        object(),
        rows.append,
        "pure_kl",
        checkpoints.append,
    )
    assert (
        len(rows) == 2048
        and rows[0]["cumulative_step"] == 129
        and rows[-1]["epoch"] == 16
    )
    assert checkpoints == [2048]
    assert (
        summary["updates"] == 2048
        and summary["continuation_epochs"] == 16
        and summary["cumulative_endpoint_step"] == 2176
    )


@pytest.mark.parametrize(
    "field,value", [("cumulative_step", 999), ("epoch", 17), ("case_id", "")]
)
def test_schedule_mutations_fail(monkeypatch, field, value):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = schedule()
    rows[0][field] = value
    with pytest.raises(core.TrainingCoreError, match="schedule identity"):
        core.train_2048(
            object(),
            object(),
            rows,
            lambda _r: (object(), object(), {}),
            object(),
            object(),
            lambda _r: None,
            "pure_kl",
            lambda _s: None,
        )
