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


def test_pair_walk_answers_n_items_in_both_tokenizers() -> None:
    """D29: walk the canonical order, skip every item beyond the pair window in EITHER model's own tokenizer, stop at
    n answered (k = items walked past); the screen is the full set's prefix; a dataset that runs out gives n < target."""
    from kvt.evals.lengths import pair_walk

    ids = [f"i{j}" for j in range(10)]
    src = {i: ItemLength(0, 0, 50 if i in ("i1", "i4") else 10) for i in ids}       # too long for the source
    rcv = {i: ItemLength(0, 0, 50 if i == "i2" else 10) for i in ids}               # ... and for the receiver
    full, k = pair_walk(ids, 5, 40, [src, rcv])
    assert full == ["i0", "i3", "i5", "i6", "i7"] and k == 3
    screen, k2 = pair_walk(ids, 2, 40, [src, rcv])
    assert screen == full[:2] and k2 == 2
    every, k3 = pair_walk(ids, 500, 40, [src, rcv])
    assert len(every) == 7 and k3 == 3                                              # ran out: 7 < 500, reported
    assert pair_walk(ids, 5, 60, [src, rcv]) == (ids[:5], 0)                        # a larger window: nothing skipped


def test_item_lengths_in_forked_workers_match_serial(monkeypatch, tmp_path) -> None:
    """A first plan builds every prompt in forked workers: same rows, in item order, as one by one."""
    import kvt.evals.benches.sources as sources
    import kvt.evals.protocol as protocol
    from kvt import paths
    from kvt.evals.base import BenchItem
    from kvt.evals.lengths import item_lengths

    spec = load_evals().evals["quality@off"]
    model = load_models()["qwen3-8b"]
    items = [BenchItem(id=f"i{j}", doc=f"d{j}", context="x" * j, question="q", options=("a", "bb"), gold="A")
             for j in range(80)]
    monkeypatch.setattr(protocol, "build_prompt",
                        lambda spec, it, model, tok, qonly=False: Prompt(ids=tuple(range(len(it.context) + 3)),
                                                                         context_len=len(it.context), options=((1,),)))
    monkeypatch.setattr(sources, "tokenizer_digest", lambda tok: "t")
    monkeypatch.setattr(paths, "tokcache_dir", lambda: tmp_path)
    got = item_lengths(spec, items, model, None, bench_version="v")             # 80 items: 5 forked workers
    assert got == {f"i{j}": ItemLength(j, j + 3, j + 4) for j in range(80)}
