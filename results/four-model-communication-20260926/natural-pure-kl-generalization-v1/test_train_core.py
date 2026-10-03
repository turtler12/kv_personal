from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).parent
s = importlib.util.spec_from_file_location(
    "objective_switch", HERE / "objective_switch.py"
)
assert s and s.loader
o = importlib.util.module_from_spec(s)
s.loader.exec_module(o)
sys.modules["objective_switch"] = o
s = importlib.util.spec_from_file_location("core", HERE / "train_core.py")
assert s and s.loader
core = importlib.util.module_from_spec(s)
s.loader.exec_module(core)


def schedule():
    return [
        {
            "continuation_step": i,
            "cumulative_step": i,
            "epoch": 1,
            "case_id": f"case-{i:04d}",
        }
        for i in range(1, 2049)
    ]


def test_exact_unique_2048_loop(monkeypatch):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = []
    check = []
    summary = core.train_2048(
        object(),
        object(),
        schedule(),
        lambda _r: (object(), object(), {}),
        object(),
        object(),
        rows.append,
        "pure_kl",
        check.append,
    )
    assert (
        len(rows) == 2048
        and check == [2048]
        and summary["updates"] == 2048
        and summary["unique_cases"] == 2048
    )


@pytest.mark.parametrize("mutation", ["duplicate", "step", "epoch"])
def test_schedule_mutations_fail(monkeypatch, mutation):
    monkeypatch.setattr(
        core, "train_step", lambda *_a, **_k: {"loss": 0.5, "pre_clip_grad_norm": 1.0}
    )
    rows = schedule()
    if mutation == "duplicate":
        rows[-1]["case_id"] = rows[0]["case_id"]
    elif mutation == "step":
        rows[0]["cumulative_step"] = 2
    else:
        rows[0]["epoch"] = 2
    with pytest.raises(core.TrainingCoreError):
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
