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
    ids = [f"case-{i:04d}" for i in range(8192)]
    return [
        {
            "continuation_step": i,
            "cumulative_step": 2048 + i,
            "epoch": 1,
            "case_id": ids[i - 1],
        }
        for i in range(1, 8193)
    ]


def test_exact_one_epoch_8192_unique_loop_and_descriptive_kl(monkeypatch):
    monkeypatch.setattr(
        core,
        "train_step",
        lambda *_a, **_k: {
            "loss": 0.5,
            "pre_clip_grad_norm": 1.0,
            "kl_native_to_mapped": 0.25,
        },
    )
    rows = []
    check = []
    summary = core.train_8192(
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
        len(rows) == 8192
        and check == [8192]
        and summary["updates"] == 8192
        and summary["unique_cases"] == 8192
    )
    assert [row["epoch"] for row in summary["epoch_kl_summaries"]] == [1]
    assert summary["starting_cumulative_step"] == 2048
    assert summary["cumulative_endpoint_step"] == 10240
    assert all(row["descriptive_only"] for row in summary["epoch_kl_summaries"])
    assert summary["early_stopping_used"] is False
    assert summary["winner_selected"] is False


@pytest.mark.parametrize("mutation", ["duplicate", "step", "epoch"])
def test_schedule_mutations_fail(monkeypatch, mutation):
    monkeypatch.setattr(
        core,
        "train_step",
        lambda *_a, **_k: {
            "loss": 0.5,
            "pre_clip_grad_norm": 1.0,
            "kl_native_to_mapped": 0.25,
        },
    )
    rows = schedule()
    if mutation == "duplicate":
        rows[2048]["case_id"] = rows[0]["case_id"]
    elif mutation == "step":
        rows[0]["cumulative_step"] = 2
    else:
        rows[0]["epoch"] = 2
    with pytest.raises(core.TrainingCoreError):
        core.train_8192(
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
