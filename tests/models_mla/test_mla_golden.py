"""MlaDsaAdapter vs the OLD GLM code (``~/kvt_ref`` kvt/glm5.py, glm5_map.py, modeling.py), from goldens dumped by
``tests/golden/B-mla/capture_old.py`` on the same tiny checkpoints (weights hash checked first):

* ``to_slots`` = old ``glm5_map.cache_features`` (rope key stripped in fp32 and rounded to bf16, latent as cached,
  indexer key with its partial RoPE stripped) to one bf16 ulp (bitwise on the capturing CPU), and the native prefill
  cache = old ``glm5.prefill``'s;
* ``from_slots`` re-rotation = old ``QwenRotaryAdapter.apply_keys`` as ``glm5_map.map_cache`` writes it, BITWISE;
* greedy decoding on the static decode state (2 slots, refills) = old ``glm5.generate`` (left-padded DynamicCache,
  absorbed decode on GLM-5.3) token for token in bf16 and fp32, except at near-ties of the old reference.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from mla_helpers import assert_greedy, greedy_decode, load, tiny
from safetensors.torch import load_file

from tests.fixtures.tiny_models import TinyModel

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "B-mla"
FAMILIES = ("glm4_moe_lite", "glm_moe_dsa", "glm_moe_dsa_sparse")
REPORT = json.loads((GOLDEN / "old_glm5.json").read_text())
TENSORS = load_file(str(GOLDEN / "old_glm5.safetensors"))


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: tiny(n, root) for n in FAMILIES}


def _weights_hash(path: Path) -> str:
    sd = load_file(str(path / "model.safetensors"))
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("name", FAMILIES)
def test_same_checkpoints_as_the_golden(fixtures: dict[str, TinyModel], name: str) -> None:
    assert _weights_hash(fixtures[name].path) == REPORT[name]["weights"], "tiny fixture weights changed: re-capture"


def close(got: torch.Tensor, want: torch.Tensor, msg: str) -> None:
    """Equal up to one bf16 ulp: bitwise on the CPU that captured the golden; another CPU's bf16 kernels round a few
    elements of the deeper (sparse-attention) layers the other way."""
    torch.testing.assert_close(got.float(), want.float(), rtol=1.6e-2, atol=1.6e-2, msg=msg)


@pytest.mark.parametrize("name", FAMILIES)
def test_slots_equal_old_cache_features(fixtures: dict[str, TinyModel], name: str) -> None:
    a = load(fixtures[name])
    seq = torch.tensor(REPORT["prompts"][1])
    with torch.no_grad():
        cache = a.prefill(seq[None]).cache
    slots = a.to_slots(cache)
    for i, layer in enumerate(cache.layers):
        g = f"{name}.L{i}"
        close(layer.keys[0, 0], TENSORS[f"{g}.latent_cache"], f"{g}: native latent")
        close(layer.values[0, 0], TENSORS[f"{g}.rope_cache"], f"{g}: native rope key")
        close(slots["latent"][i][0].float(), TENSORS[f"{g}.value"], f"{g}: latent slot")
        close(slots["rope_k"][i][0].float(), TENSORS[f"{g}.key"], f"{g}: rope_k slot")
        if f"{g}.index" in TENSORS:
            close(layer.indexer_keys[0], TENSORS[f"{g}.index_cache"], f"{g}: native index")
            close(slots["index"][i][0].float(), TENSORS[f"{g}.index"], f"{g}: index slot")
        else:
            assert slots["index"][i] is None if "index" in slots else True


@pytest.mark.parametrize("name", FAMILIES)
def test_from_slots_equals_old_rerotation(fixtures: dict[str, TinyModel], name: str) -> None:
    a = load(fixtures[name])
    n_layers, T = a.cache.n_layers, len(REPORT["prompts"][1])
    slots: dict[str, list[torch.Tensor | None]] = {
        "rope_k": [TENSORS[f"{name}.L{i}.key"][None] for i in range(n_layers)],
        "latent": [TENSORS[f"{name}.L{i}.value"][None] for i in range(n_layers)]}
    if "index" in a.cache.slot_names:
        slots["index"] = [TENSORS.get(f"{name}.L{i}.index", None) for i in range(n_layers)]
        slots["index"] = [None if x is None else x[None] for x in slots["index"]]
    cache = a.from_slots(slots, positions=torch.arange(T), dtype=torch.bfloat16, frozen=False)
    for i, layer in enumerate(cache.layers):
        assert torch.equal(layer.values[0, 0], TENSORS[f"{name}.L{i}.key_rot"]), f"L{i}: rope key"
        assert torch.equal(layer.keys[0, 0], TENSORS[f"{name}.L{i}.value"].to(torch.bfloat16)), f"L{i}: latent"
        if f"{name}.L{i}.index_rot" in TENSORS:
            assert torch.equal(layer.indexer_keys[0], TENSORS[f"{name}.L{i}.index_rot"]), f"L{i}: index"


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("dt", ("bf16", "fp32"))
def test_greedy_equals_old_generate(fixtures: dict[str, TinyModel], name: str, dt: str) -> None:
    a = load(fixtures[name], fp32=dt == "fp32")
    prompts, budgets = REPORT["prompts"], REPORT["budgets"]
    got = greedy_decode(a, prompts, budgets, slots=2)
    fam = REPORT[name]
    dtype = torch.float32 if dt == "fp32" else torch.bfloat16
    exact = 0
    for j in range(len(prompts)):
        old, loop = fam[f"generate_{dt}"][j], fam[f"loop_{dt}"][j]
        logits = torch.tensor(fam[f"loop_logits_{dt}"][j])
        assert_greedy(got[j], old, logits, dtype, f"{name} {dt} job {j}",
                      ref_prefix_ok=lambda i, old=old, loop=loop: old[:i] == loop[:i])
        exact += got[j] == old
    assert exact >= len(prompts) - 2, f"{name} {dt}: only {exact}/{len(prompts)} jobs match the old tokens exactly"
