"""The canonical generic map per SOURCE adapter (user decisions 2026-10-23 / 2026-10-24 D42: token features only;
docs/CANONICAL_RECIPE.md; the header block of configs/recipes.toml): every production pipeline's generic map (the first
map of each job) is the canonical TOKEN recipe of its pair's source adapter, and no production pipeline lists a plain
(non-token) twin. CPU only, config files only."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.load import (
    load_model,
    load_pipeline,
    load_recipes,
    pipeline_path,
)

# source adapter -> canonical generic map (D42: the token recipe of every adapter).
CANONICAL = {"gqa": "sup1k_tok", "qwen3_5": "sup1k_s2_tok", "mla_dsa": "sup1k_tok"}
PAIR_CANONICAL = {"ministral-3b__mistral-128b": "sup1k_nu16_tok",    # user F1: its nu-16 twin (one knob: the features)
                  # gemma4_kv: per PAIR (E2B: nu 15 = every own-KV layer)
                  "gemma-4-e2b__gemma-4-31b": "sup1k_nu15_tok",
                  "gemma-4-e4b__gemma-4-31b": "sup1k_tad_nu4_p128_tok",   # user 2026-10-24: type bands at nu 4
                  # Qwen3.8 / Arete have exact cache geometry; both ridge variants exceeded the 2 TiB RAM envelope.
                  "qwen3.8-27b__arete-27b": "identity_s2_mem1280",
                  "arete-27b__qwen3.8-27b": "identity_s2_mem1280"}
PLAIN_TWINS = {"sup1k", "sup1k_nu16", "sup1k_s2", "sup1k_nu15_p128"}   # legacy, never in a production pipeline
TOKEN_RECIPES = {"sup1k_tok", "sup1k_nu1_tok", "sup1k_nu4_tok", "sup1k_nu16_tok", "sup1k_s2_tok", "smoke_tok",
                 "sup1k_nu15_p128_tok", "sup1k_nu15_tok"}

# The live map pipelines (configs/pipelines/archive holds finished ones; smoke checks code paths, not recipes).
PRODUCTION = ("example", "gemma4", "gemma4-e4b-tok", "qwen3-32b-tok", "qwen3.5-4b-q38-tok", "qwen3.5-2b-q38-tok",
              "glm-tok", "mistral-tok", "arete-q38-bidirectional", "arete-q38-bench3")


def _canonical(pair: str) -> str:
    if pair in PAIR_CANONICAL:
        return PAIR_CANONICAL[pair]
    adapter = load_model(pair.split("__")[0]).adapter
    assert adapter in CANONICAL, f"{pair}: no canonical recipe for source adapter {adapter!r}"
    return CANONICAL[adapter]


@pytest.mark.parametrize("name", PRODUCTION)
def test_generic_map_is_the_canonical_recipe(name: str) -> None:
    pipe = load_pipeline(pipeline_path(name))
    for job in pipe.jobs:
        want = _canonical(job.pair)
        assert job.maps[0] == want, f"{name}: {job.pair} runs generic map {job.maps[0]!r}, canonical is {want!r}"
        assert f"map:{want}" in job.arms or "map:*" in job.arms, (name, job.pair)
        assert not PLAIN_TWINS & set(job.maps), f"{name}: {job.pair} lists a plain recipe {PLAIN_TWINS & set(job.maps)}"


def test_canonical_recipes_differ_only_by_token_features() -> None:
    maps, _ = load_recipes()
    for tok, base in (("sup1k_tok", "sup1k"), ("sup1k_nu16_tok", "sup1k_nu16"), ("sup1k_s2_tok", "sup1k_s2"),
                      ("smoke_tok", "smoke"), ("sup1k_nu15_p128_tok", "sup1k_nu15_p128"), ("sup1k_nu15_tok", "sup1k_nu15"),
                      *((f"s1_tad_tok_nu{n}", f"s1_tad_nu{n}") for n in ("2", "4", "8", "all")),
                      ("sup1k_tad_nu4_p128_tok", "sup1k_tad_nu4_p128")):
        a, b = maps[tok].method, maps[base].method
        assert a.stage1.token_features == "embed_t_tm1" and b.stage1.token_features == "none", tok
        assert replace(a, stage1=replace(a.stage1, token_features="none")) == b, tok


def test_token_recipes_exist() -> None:
    maps, _ = load_recipes()
    assert TOKEN_RECIPES <= set(maps)


def test_identity_s2_memory_fallbacks_are_targeted() -> None:
    maps, _ = load_recipes()
    base = maps["identity_s2"].method
    prompt_only_cases = (
        ("identity_s2_mem", 7168, 8192),
        ("identity_s2_mem4k", 3072, 4096),
        ("identity_s2_mem2k", 1024, 2048),
    )
    for name, prompt_cap, context_len in prompt_only_cases:
        fallback = maps[name].method
        assert fallback.stage2 is not None and base.stage2 is not None
        assert fallback.stage2.data.prompt_cap == prompt_cap
        assert fallback.stage2.data.context_len == context_len
        assert fallback.stage2.cont.length == 1024
        restored = replace(fallback.stage2.data, prompt_cap=8192, context_len=9216)
        assert restored == base.stage2.data
        assert replace(fallback, stage2=replace(fallback.stage2, data=base.stage2.data)) == base

    fallback = maps["identity_s2_mem1280"].method
    assert fallback.stage2 is not None and base.stage2 is not None
    assert fallback.stage2.data.prompt_cap == 1024
    assert fallback.stage2.data.context_len == 1280
    assert fallback.stage2.cont.length == 256
    restored_data = replace(fallback.stage2.data, prompt_cap=8192, context_len=9216)
    restored_cont = replace(fallback.stage2.cont, length=1024)
    assert restored_data == base.stage2.data
    assert restored_cont == base.stage2.cont
    assert replace(fallback, stage2=replace(fallback.stage2, data=base.stage2.data, cont=base.stage2.cont)) == base


def test_type_band_recipes_differ_only_by_the_band() -> None:
    """s1_tad_nu<N> / sup1k_tad_nu4_p128 = their relative-band twins + stage1.band "type_abs_depth" (one knob)."""
    maps, _ = load_recipes()
    cases = [(f"s1_tad_nu{nu}", "s1_nu8", n) for nu, n in (("2", 2), ("4", 4), ("8", 8), ("all", 35))]
    for name, base, n in [*cases, ("sup1k_tad_nu4_p128", "sup1k_nu15_p128", 4)]:
        a, b = maps[name].method, maps[base].method
        assert a.stage1.band == "type_abs_depth" and b.stage1.band == "relative" and a.stage1.nu == n, name
        assert replace(a, stage1=replace(a.stage1, band="relative", nu=b.stage1.nu)) == b, name
