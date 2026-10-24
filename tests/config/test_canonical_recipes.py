"""The canonical generic map per SOURCE adapter (user decisions 2026-10-23 / 2026-10-24 D42: token features only;
docs/CANONICAL_RECIPE.md; the header block of configs/recipes.toml): every production pipeline's generic map (the first
map of each job) is the canonical TOKEN recipe of its pair's source adapter, and no production pipeline lists a plain
(non-token) twin. CPU only, config files only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from kvt.config.load import load_model, load_pipeline, load_recipes

PIPELINES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"

# source adapter -> canonical generic map (D42: the token recipe of every adapter).
CANONICAL = {"gqa": "sup1k_tok", "qwen3_5": "sup1k_s2_tok", "mla_dsa": "sup1k_tok"}
PAIR_CANONICAL = {"ministral-3b__mistral-128b": "sup1k_nu16_tok",    # user F1: its nu-16 twin (one knob: the features)
                  # gemma4_kv: per PAIR, nu 15 = every E2B own-KV layer (an E4B has 24: none yet)
                  "gemma-4-e2b__gemma-4-31b": "sup1k_nu15_tok"}
PLAIN_TWINS = {"sup1k", "sup1k_nu16", "sup1k_s2", "sup1k_nu15_p128"}   # legacy, never in a production pipeline
TOKEN_RECIPES = {"sup1k_tok", "sup1k_nu16_tok", "sup1k_s2_tok", "smoke_tok", "sup1k_nu15_p128_tok", "sup1k_nu15_tok"}

# The production pipelines (experiment pipelines stay unchanged as records; smoke checks code paths, not recipes).
PRODUCTION = ("ladder-qwen1.7b", "ladder-qwen1.7b-longctx", "mistral", "mistral-longctx", "glm", "qwen8b-task",
              "qwen3.5", "qwen3.5-2b-ladder", "qwen3.5-2b-ladder-q38", "qwen3.5-2b-q38", "example", "gemma4",
              "qwen3-32b-tok", "qwen3.5-4b-q38-tok", "qwen3.5-2b-q38-tok")


def _canonical(pair: str) -> str:
    if pair in PAIR_CANONICAL:
        return PAIR_CANONICAL[pair]
    adapter = load_model(pair.split("__")[0]).adapter
    assert adapter in CANONICAL, f"{pair}: no canonical recipe for source adapter {adapter!r}"
    return CANONICAL[adapter]


@pytest.mark.parametrize("name", PRODUCTION)
def test_generic_map_is_the_canonical_recipe(name: str) -> None:
    pipe = load_pipeline(PIPELINES / f"{name}.toml")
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
                      *((f"sup1k_tad_nu{n}_p128_tok", f"sup1k_tad_nu{n}_p128") for n in ("2", "4", "8", "all"))):
        a, b = maps[tok].method, maps[base].method
        assert a.stage1.token_features == "embed_t_tm1" and b.stage1.token_features == "none", tok
        assert replace(a, stage1=replace(a.stage1, token_features="none")) == b, tok


def test_token_recipes_exist() -> None:
    maps, _ = load_recipes()
    assert TOKEN_RECIPES <= set(maps)


def test_type_band_recipes_differ_only_by_the_band() -> None:
    """s1_tad_nu<N> / sup1k_tad_nu<N>_p128 = their relative-band twins + stage1.band "type_abs_depth" (one knob)."""
    maps, _ = load_recipes()
    for nu, n in (("2", 2), ("4", 4), ("8", 8), ("all", 35)):
        for name, base in ((f"s1_tad_nu{nu}", "s1_nu8"), (f"sup1k_tad_nu{nu}_p128", "sup1k_nu15_p128")):
            a, b = maps[name].method, maps[base].method
            assert a.stage1.band == "type_abs_depth" and b.stage1.band == "relative" and a.stage1.nu == n, name
            assert replace(a, stage1=replace(a.stage1, band="relative", nu=b.stage1.nu)) == b, name
