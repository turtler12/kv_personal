"""kvt.models.placement: the byte-balanced map equals the old ``glm5.balanced_device_map`` on fake layer-byte lists
(tests/golden/P1-models/placement.json), is contiguous, and the meta-device byte count reproduces the old GLM-5.3 map
and the Mistral 3-GPU split; layout roles -> Placement (the layout rule itself: test_layout.py); module / layer
device lookup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt.config.load import load_model
from kvt.models import placement as P
from kvt.models import registry
from kvt.models.base import Placement

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-models"


def test_balanced_map_equals_old() -> None:
    cases = json.loads((GOLDEN / "placement.json").read_text())["cases"]
    assert len(cases) == 96
    for c in cases:
        got = P.balanced_map(c["sizes"], c["devices"], first_share=c["first_share"], first_bytes=c["embed_bytes"],
                             last_bytes=c["head_bytes"])
        assert got == c["map"], c


@pytest.mark.parametrize("share", [1.0, 0.6, 0.3])
@pytest.mark.parametrize("n_dev", [1, 2, 3, 7])
def test_contiguous_and_balanced(n_dev: int, share: float) -> None:
    sizes = [1.0, 4.0, 2.0, 2.0, 7.0, 1.0, 3.0, 3.0, 3.0, 5.0, 2.0, 1.0, 6.0, 2.0] * 3
    devs = [f"cuda:{i}" for i in range(n_dev)]
    dmap = P.balanced_map(sizes, devs, first_share=share, first_bytes=4.0, last_bytes=4.0)
    order = [devs.index(dmap[f"model.layers.{j}"]) for j in range(len(sizes))]
    assert order == sorted(order)                       # contiguous blocks, in device order
    assert dmap["model.embed_tokens"] == devs[0] and dmap["lm_head"] == devs[-1]
    loads = [0.0] * n_dev
    for j, b in enumerate(sizes):
        loads[order[j]] += b
    loads[0] += 4.0
    loads[-1] += 4.0
    total, weights = sum(loads), [share if (i == 0 and n_dev > 1) else 1.0 for i in range(n_dev)]
    for i in range(n_dev):   # each device within one layer of its budget
        assert abs(loads[i] - total * weights[i] / sum(weights)) <= max(sizes) + 1e-9


def test_errors() -> None:
    with pytest.raises(ValueError):
        P.balanced_map([1.0], [])
    with pytest.raises(ValueError):
        P.balanced_map([1.0], ["cuda:0"], first_share=0.0)


def test_balanced_map_can_bias_first_device_for_opt_in_cpu_offload() -> None:
    equal = P.balanced_map([1.0] * 8, ["cuda:0", "cpu"])
    biased = P.balanced_map([1.0] * 8, ["cuda:0", "cpu"], first_share=3.0)
    assert sum(device == "cuda:0" for device in equal.values()) < sum(
        device == "cuda:0" for device in biased.values()
    )


def test_layout_roles_to_placement() -> None:
    mistral = P.Layout(gpus=3, source=(0,), receiver=(0, 1, 2), first_share=0.6, note="")
    assert mistral.placement("receiver") == Placement(("cuda:0", "cuda:1", "cuda:2"), 0.6)
    assert mistral.placement("source") == Placement(("cuda:0",), 1.0)
    glm = P.Layout(gpus=8, source=(0,), receiver=tuple(range(1, 8)), first_share=1.0, note="")
    assert glm.placement("receiver").devices == tuple(f"cuda:{i}" for i in range(1, 8))
    assert glm.placement("source", device_type="cpu").devices == ("cpu:0",)


def test_module_and_layer_devices() -> None:
    dmap = P.balanced_map([1.0] * 4, ["cuda:0", "cuda:1"])
    assert P.module_device(dmap, "model.layers.3.mlp.up_proj.weight") == "cuda:1"
    assert P.module_device(dmap, "model.layers.1") == "cuda:0"
    assert P.module_device({"": "cpu"}, "lm_head.weight") == "cpu"
    assert P.layer_devices(dmap, 4) == ("cuda:0", "cuda:0", "cuda:1", "cuda:1")
    with pytest.raises(KeyError):
        P.module_device(dmap, "vision_tower.x")
    P.sync_all(("cpu",))   # CPU-only: a no-op


def test_module_bytes_tiny_models() -> None:
    """Meta-device builds: tied embeddings count once (lm_head 0 bytes), fp8_native layers at 1 byte."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    for tied in (True, False):
        cfg = Qwen3Config(vocab_size=100, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=tied)
        with torch.device("meta"):
            m = Qwen3ForCausalLM(cfg)
        mb = P.module_bytes(m, "bf16")
        per_layer = sum(p.numel() for p in m.model.layers[0].parameters()) * 2.0
        assert mb.layers_prefix == "model.layers" and mb.layers == (per_layer,) * 3
        assert dict(mb.first) == {"model.embed_tokens": 100 * 16 * 2.0, "model.rotary_emb": 0.0}
        assert dict(mb.last) == {"model.norm": 16 * 2.0, "lm_head": 0.0 if tied else 100 * 16 * 2.0}
        assert P.module_bytes(m, "fp8_native").layers == (per_layer / 2,) * 3
        spec = load_model("qwen3-0.6b")
        dmap = P.device_map(spec, Placement(("cuda:0", "cuda:1")), cfg)
        assert set(dmap) == {"model.embed_tokens", "model.rotary_emb", "model.layers.0", "model.layers.1",
                             "model.layers.2", "model.norm", "lm_head"}


def _real_config(name: str):
    from huggingface_hub import constants

    spec = load_model(name)
    try:
        return spec, registry.hf_config(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"config.json of {name} not in the local HF cache")


def test_glm5_map_equals_old() -> None:
    old = json.loads((GOLDEN / "placement_glm5.json").read_text())
    spec, cfg = _real_config("glm5.3")
    assert P.device_map(spec, Placement(tuple(old["devices"])), cfg) == old["map"]


def test_mistral_receiver_split() -> None:
    """The byte split reproduces the recorded Mistral-128B placements: 20/34/34 layers on 3 GPUs at share 0.6 (the
    3xH200 fit) and 44/44 on 2 GPUs at share 1.0 (the B200 evals)."""
    spec, cfg = _real_config("mistral-128b")
    for devs, share, want in ((3, 0.6, [20, 34, 34]), (2, 1.0, [44, 44])):
        dmap = P.device_map(spec, Placement(tuple(f"cuda:{i}" for i in range(devs)), share), cfg)
        layers = P.layer_devices(dmap, 88)
        assert [layers.count(f"cuda:{i}") for i in range(devs)] == want


def test_free_bytes() -> None:
    """The one free-memory probe: the host's MemAvailable for cpu (positive here), 0 for CUDA without CUDA."""
    import torch

    from kvt.models.placement import free_bytes

    host = free_bytes("cpu")
    assert isinstance(host, int) and host > 0
    assert free_bytes(torch.device("cpu")) > 0
    if not torch.cuda.is_available():
        assert free_bytes("cuda:0") == 0
    with pytest.raises(ValueError):
        free_bytes("meta")


@pytest.mark.parametrize("tied", [True, False])
def test_device_map_keeps_a_tied_lm_head_with_its_embeddings(tied: bool) -> None:
    from types import SimpleNamespace

    from transformers import LlamaConfig

    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256, tie_word_embeddings=tied)
    dmap = P.device_map(SimpleNamespace(weights="bf16"), Placement(devices=("cuda:0", "cuda:1")), cfg)
    assert dmap["model.embed_tokens"] == "cuda:0" and dmap["model.layers.3"] == "cuda:1"
    assert dmap["lm_head"] == ("cuda:0" if tied else "cuda:1")
