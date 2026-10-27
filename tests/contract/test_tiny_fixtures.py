"""The tiny fixtures themselves (``tests/fixtures/tiny_models.py``): fast, deterministic, faithful to the real layouts,
and sensitive enough that the contract's bf16 tolerance separates a correct adapter from a position bug."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tests.fixtures.tiny_models import (
    CONTINUOUS,
    DSA_DENSE_TOPK,
    DSA_SPARSE_TOPK,
    N_SPECIAL,
    RECIPES,
    REL_TOL,
    TINY,
    VOCAB,
    TinyModel,
    build,
    rel_err,
)

BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: build(n, root) for n in TINY}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", TINY)
def test_build_is_small_fast_and_deterministic(name: str, tmp_path: Path, built: dict[str, TinyModel]) -> None:
    t0 = time.perf_counter()
    fx = build(name, tmp_path)                       # modules already imported by `built`
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"{name}: build took {elapsed:.2f}s (target < 1 s)"
    assert _sha(fx.path / "model.safetensors") == _sha(built[name].path / "model.safetensors"), "seeded weights"
    assert fx.spec.identity() == {**built[name].spec.identity(), "hf_id": str(fx.path),
                                  "tokenizer_id": str(fx.path)}
    with safe_open(str(fx.path / "model.safetensors"), "pt") as f:
        n = sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
        dtypes = {f.get_slice(k).get_dtype() for k in f.keys()}
    assert n < 500_000 and dtypes <= {"BF16", "F32"}, (n, dtypes)


@pytest.mark.parametrize("name", TINY)
def test_spec_and_tokenizer(name: str, built: dict[str, TinyModel]) -> None:
    fx = built[name]
    r, spec = fx.recipe, fx.spec
    assert spec.adapter == r.adapter and spec.weights == "bf16" and len(spec.revision) == 40
    assert set(spec.rope) == set(fx.expected.slot_names)
    assert spec.geometry["layers"] == fx.expected.n_layers
    tok = fx.tokenizer()
    assert tok.pad_token_id == r.pad and tok.eos_token_id == r.eos[0]
    assert list(tok.convert_tokens_to_ids(list(spec.seq_prefix))) == list(fx.start_ids)
    assert tok.encode("t20 t21", add_special_tokens=False) == [20, 21]
    ids = fx.ids(500, 0)
    assert int(ids.min()) >= N_SPECIAL and int(ids.max()) < VOCAB
    assert torch.equal(ids, fx.ids(500, 0)) and not torch.equal(ids, fx.ids(500, 1))


def test_mistral3_mirrors_the_128b_checkpoint(built: dict[str, TinyModel]) -> None:
    fx = built["mistral3"]
    with safe_open(str(fx.path / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert any(k.startswith("model.language_model.layers.") for k in keys)
    assert any(k.startswith("model.vision_tower.") for k in keys) and "lm_head.weight" in keys
    rp = fx.text_config().rope_parameters
    assert rp["rope_type"] == "yarn" and rp["llama_4_scaling_beta"] > 0
    assert rp["original_max_position_embeddings"] < 40, "the Llama-4 query scale must act inside a test sequence"
    assert fx.expected.slot("k").rope.attention_scaling == pytest.approx(1.4158883083359672, rel=1e-9)
    fx.reference(BF16)                                   # raises unless the remap yields exactly the text model


def test_dsa_selection_modes(built: dict[str, TinyModel]) -> None:
    dense, sparse = built["glm_moe_dsa"].text_config(), built["glm_moe_dsa_sparse"].text_config()
    assert dense.index_topk == DSA_DENSE_TOPK >= 64 and sparse.index_topk == DSA_SPARSE_TOPK < 16
    assert built["glm_moe_dsa"].expected.slot("index").layers == (0, 2)
    assert not built["glm_moe_dsa"].expected.slot("index").trainable
    assert sparse.num_experts_per_tok < sparse.n_routed_experts == dense.num_experts_per_tok
    assert set(CONTINUOUS) == set(TINY) - {"glm_moe_dsa_sparse", "hy_v3_sparse"}


@pytest.mark.parametrize("name", CONTINUOUS)
def test_tolerance_separates_noise_from_position_errors(name: str, built: dict[str, TinyModel]) -> None:
    """bf16 vs fp32 of the same weights stays well inside REL_TOL[bf16]; feeding the last tokens one position late
    (an off-by-one RoPE / position bug) moves the logits by at least twice REL_TOL[bf16]."""
    fx = built[name]
    T, k = 40, 8
    ids = fx.ids(T, 0)[None]
    m32, m16 = fx.reference(torch.float32), fx.reference(BF16)
    with torch.no_grad():
        full = m16(input_ids=ids).logits[0, -k:].float()
        noise = rel_err(full, m32(input_ids=ids).logits[0, -k:])
        pre = m16(input_ids=ids[:, :-k], use_cache=True)
        late = m16(input_ids=ids[:, -k:], past_key_values=pre.past_key_values,
                   position_ids=torch.arange(T - k + 1, T + 1)[None]).logits[0].float()
    assert noise < REL_TOL[BF16] / 2, f"{name}: bf16 noise {noise:.3g}"
    assert rel_err(late, full) > 2 * REL_TOL[BF16], f"{name}: off-by-one moves logits only {rel_err(late, full):.3g}"


def test_recipes_cover_both_adapters() -> None:
    assert {RECIPES[n].adapter for n in TINY} == {"gqa", "mla_dsa"}   # (tests/e2e adds a test-only recipe later)
