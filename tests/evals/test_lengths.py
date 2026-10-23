"""fair-evals: the one context-window rule (kvt.evals.lengths): need = prompt + the eval's largest decode; a window is
the model's context_max (capped by runner.eval_window when set), an arm's also its source's; a pipeline step is sized
for the longest item it runs (dag._Builder.eval_tokens)."""

from __future__ import annotations

from dataclasses import replace

from kvt.config.load import load_evals, load_globals, load_models
from kvt.evals.base import ArmId, BackendId
from kvt.evals.lengths import ItemLength, arm_window, item_length, model_window
from kvt.evals.protocol import Prompt


def test_need_counts_the_largest_decode() -> None:
    reg = load_evals().evals
    p = Prompt(ids=tuple(range(100)), context_len=80, options=((1,), (2, 3, 4)))
    assert item_length(reg["quality@off"], p) == ItemLength(context=80, prompt=100, need=103)   # longest option
    on = reg["quality@on"]
    assert item_length(on, replace(p, options=())) == ItemLength(80, 100, 100 + on.budget_retry)  # retry budget
    tr = reg["quality@traces"]
    assert item_length(tr, replace(p, options=())).need == 100 + tr.budget_first                # no retry


def test_windows() -> None:
    models, g = load_models(), load_globals()
    assert g.runner.eval_window is None                                                     # pair-dependent windows
    assert model_window(models["qwen3-8b"], g) == 32768                                     # native windows
    assert model_window(models["qwen3.5-27b"], g) == model_window(models["mistral-128b"], g) == 262144
    capped = replace(g, runner=replace(g.runner, eval_window=32768))
    assert model_window(models["qwen3.5-27b"], capped) == 32768
    big = g
    hf = BackendId.parse("hf", {})
    mapped = ArmId(kind="mapped", label="map:x", model="qwen3.5-27b", backend=hf, source="qwen3-8b", pair="p",
                   map_digest="d" * 16, map_dtype="bf16", map_run_key="r" * 16)
    assert arm_window(mapped, models, big) == 32768                                          # the source's window
