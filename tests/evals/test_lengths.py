"""fair-evals: the one context-window rule (kvt.evals.lengths): need = prompt + the eval's largest decode; a window is
the model's context_max (capped by runner.eval_window when set), an arm's also its source's; a pipeline step is sized
for the longest item it runs (dag._Builder.eval_tokens)."""

from __future__ import annotations

from dataclasses import replace

import pytest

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


def test_pair_walk_strata_keeps_n_per_stratum() -> None:
    """With strata, n is per stratum; full strata build no lengths; a smaller n keeps a subset; a short stratum ran
    out."""
    from kvt.evals.lengths import pair_walk

    ids = [f"i{j}" for j in range(12)]
    strata = {i: "ab"[j % 2] if j < 10 else "c" for j, i in enumerate(ids)}     # a: even, b: odd, c: i10, i11
    lens = {i: ItemLength(0, 0, 50 if i in ("i2", "i11") else 10) for i in ids}

    class Tracked(dict):
        seen: set[str] = set()

        def __getitem__(self, k: str) -> ItemLength:
            self.seen.add(k)
            return super().__getitem__(k)

    t = Tracked(lens)
    full, k = pair_walk(ids, 3, 40, [t], strata=strata)
    assert full == ["i0", "i1", "i3", "i4", "i5", "i6", "i10"] and k == 2        # c ran out at 1 (i11 too long)
    assert "i7" not in t.seen and "i9" not in t.seen                              # b was full: no lengths
    screen, _ = pair_walk(ids, 1, 40, [lens], strata=strata)
    assert screen == ["i0", "i1", "i10"] and set(screen) <= set(full)
    assert pair_walk(ids, 2, 40, [], strata={i: "a" for i in ids})[0] == ids[:2]  # no lengths: stratified prefix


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
    monkeypatch.setattr(paths, "token_table", lambda name: tmp_path / name)
    got = item_lengths(spec, items, model, None, bench_version="v")             # 80 items: 5 forked workers
    assert got == {f"i{j}": ItemLength(j, j + 3, j + 4) for j in range(80)}


def test_lengths_cache_misses_when_the_prompt_builder_changes(monkeypatch, tmp_path) -> None:
    import kvt.evals.benches.sources as sources
    import kvt.fit as fit
    from kvt import paths
    from kvt.evals.lengths import _cache_path

    spec, model = load_evals().evals["quality@off"], load_models()["qwen3-8b"]
    monkeypatch.setattr(sources, "tokenizer_digest", lambda tok: "t")
    monkeypatch.setattr(paths, "token_table", lambda name: tmp_path / name)
    seen = []
    monkeypatch.setattr(fit, "_code_digest", lambda *mods: (seen.append(mods), "a")[1])
    one = _cache_path(spec, model, None, bench_version="v", qonly=False)
    monkeypatch.setattr(fit, "_code_digest", lambda *mods: "b")
    assert _cache_path(spec, model, None, bench_version="v", qonly=False) != one
    assert seen[0][:2] == ("kvt.evals.protocol", "kvt.models.chat") and seen[0][2].startswith("kvt.evals.benches")


def _long_items(*sizes: int) -> list:
    from kvt.evals.base import BenchItem

    return [BenchItem(id=f"i{j}", doc=f"d{j}", context="x" * n, question="q", options=(), gold="[]")
            for j, n in enumerate(sizes)]


def test_an_item_the_native_endpoint_refuses_is_skipped_for_every_arm() -> None:
    """OpenRouter refuses a request whose OWN estimate (message chars / chars_per_token + the largest decode) exceeds
    the endpoint's context, though our ids (= the provider's count) fit (MRCR on qwen3.8-27b, 2026-10-24): the D29 walk
    skips and counts such an item for every arm of the pair, so no native request is refused."""
    from kvt.config.load import load_endpoints, load_pair
    from kvt.evals.lengths import endpoint_refused, pair_refused, pair_walk

    reg, eps = load_evals().evals, load_endpoints()
    ep = eps["qwen3.8-27b-deepinfra-bf16"]
    assert (ep.context, ep.chars_per_token) == (262144, 3.8)
    spec = reg["ruler@off"]
    items = _long_items(900_000, 1_000_000, 10)
    orr = BackendId.parse("openrouter:qwen3.8-27b-deepinfra-bf16", eps)
    assert endpoint_refused(spec, items, orr) == {"i1"}                    # 1.0M chars / 3.8 > 262144; 0.9M fits
    assert endpoint_refused(spec, items, BackendId.parse("hf", {})) == frozenset()          # local: no gate
    assert endpoint_refused(reg["quality@off"], items, orr) == frozenset()                   # choice: scored locally
    pair = load_pair("qwen3.5-4b__qwen3.8-27b")
    assert pair.backends.natives[pair.receiver] == "openrouter:qwen3.8-27b-deepinfra-bf16"
    refused = pair_refused(spec, items, pair, eps)
    assert refused.fixed == {"i1"} and not refused.gates
    fits = {it.id: ItemLength(0, 0, 10) for it in items}                   # within the token window in both models
    assert pair_walk([it.id for it in items], 2, 262144, [fits, fits], refused) == (["i0", "i2"], 1)


def test_within_window_leaves_out_what_the_arm_endpoint_refuses(monkeypatch) -> None:
    import kvt.evals.lengths as lengths
    from kvt.config.load import load_endpoints

    spec, models, g = load_evals().evals["ruler@off"], load_models(), load_globals()
    items = _long_items(900_000, 1_000_000)
    monkeypatch.setattr(lengths, "item_lengths", lambda *a, **k: {it.id: ItemLength(0, 0, 10) for it in items})
    orr = BackendId.parse("openrouter:qwen3.8-27b-deepinfra-bf16", load_endpoints())
    native = ArmId(kind="native", label="native:qwen3.8-27b", model="qwen3.8-27b", backend=orr)
    got = lengths.within_window(spec, items, native, models=models, rules=g, tok=None, bench_version="v")
    assert [it.id for it in got] == ["i0"]
    local = replace(native, backend=BackendId.parse("hf", {}))
    assert len(lengths.within_window(spec, items, local, models=models, rules=g, tok=None, bench_version="v")) == 2


def test_a_token_gated_endpoint_refuses_on_real_tokens() -> None:
    """Hy3 on GMICloud fails prompts over ~200k REAL tokens; its gate (context, no chars_per_token) reads the native
    render's ``need``, not a char estimate (LongBench ~2.6 chars / token got through, MRCR ~4.7 was over-refused)."""
    from kvt.config.load import load_endpoints, load_pair
    from kvt.evals.lengths import endpoint_refused, pair_refused, pair_walk

    reg, eps = load_evals().evals, load_endpoints()
    assert (eps["hy3-gmicloud-bf16"].context, eps["hy3-gmicloud-bf16"].chars_per_token) == (200000, None)
    spec = reg["ruler@off"]
    items = _long_items(10, 10, 10, 10)                                    # chars say nothing here
    need = {"i0": 150_000, "i1": 200_001, "i2": 200_000, "i3": 120_000}
    lens = {i: ItemLength(0, 0, v) for i, v in need.items()}
    orr = BackendId.parse("openrouter:hy3-gmicloud-bf16", eps)
    assert endpoint_refused(spec, items, orr, lengths=lens) == {"i1"}
    with pytest.raises(ValueError, match="real tokens"):
        endpoint_refused(spec, items, orr)
    pair = load_pair("hy-1.8b__hy3")
    asked: list[str] = []
    refused = pair_refused(spec, items, pair, eps, lambda m: asked.append(m) or lens)
    assert asked == ["hy3"] and "i1" in refused and "i0" not in refused and "i2" not in refused
    fits = {i: ItemLength(0, 0, 10) for i in need}
    assert pair_walk(list(need), 2, 262144, [fits, fits], refused) == (["i0", "i2"], 1)


def test_listed_refused_items_are_skipped_for_every_arm() -> None:
    """Items an endpoint fails on every retry (``refused``) leave the pair walk and the arm's items, like its gate."""
    from kvt.config.load import load_endpoints, load_pair
    from kvt.evals.lengths import endpoint_refused, pair_refused

    reg, eps = load_evals().evals, load_endpoints()
    ep = eps["hy3-gmicloud-bf16"]
    bad = ep.refused["deveval@off"][0]
    spec = reg["deveval@off"]
    items = _long_items(10, 10)
    items = [replace(items[0], id=bad), items[1]]
    lens = {it.id: ItemLength(0, 0, 10) for it in items}
    orr = BackendId.parse("openrouter:hy3-gmicloud-bf16", eps)
    assert endpoint_refused(spec, items, orr, lengths=lens) == {bad}
    refused = pair_refused(spec, items, load_pair("hy-1.8b__hy3"), eps, lambda m: lens)
    assert bad in refused and items[1].id not in refused
    assert endpoint_refused(spec, items, BackendId.parse("hf", {})) == frozenset()
