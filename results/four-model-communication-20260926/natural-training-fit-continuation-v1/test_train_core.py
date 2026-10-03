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
    ids = [f"case-{i}" for i in range(16)]
    return [
        {
            "continuation_step": s,
            "cumulative_step": 512 + s,
            "epoch": 33 + (s - 1) // 16,
            "case_id": ids[(s - 1) % 16],
        }
        for s in range(1, 1537)
    ]


def test_train_1536_exact_schedule_and_fixed_checkpoint(monkeypatch):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = []
    checkpoints = []
    summary = core.train_1536(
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
        len(rows) == 1536
        and rows[0]["cumulative_step"] == 513
        and rows[-1]["epoch"] == 128
    )
    assert checkpoints == [2048]
    assert (
        summary["updates"] == 1536
        and summary["continuation_epochs"] == 96
        and summary["cumulative_endpoint_step"] == 2048
    )


@pytest.mark.parametrize(
    "field,value", [("cumulative_step", 999), ("epoch", 32), ("case_id", "")]
)
def test_schedule_mutations_fail(monkeypatch, field, value):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = schedule()
    rows[0][field] = value
    with pytest.raises(core.TrainingCoreError, match="schedule identity"):
        core.train_1536(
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
