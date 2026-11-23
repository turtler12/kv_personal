"""Regression coverage for Qwen3.5 low-memory loads with meta RoPE buffers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.models_qwen35.q35_tiny import tiny_adapter


def test_from_model_materializes_meta_rotary_before_selfcheck(tmp_path: Path) -> None:
    adapter = tiny_adapter(tmp_path, blocks=1, name="meta-rotary", meta_rotary=True)

    rot = adapter.model.model.rotary_emb
    assert rot.inv_freq.device.type != "meta"
    assert rot.original_inv_freq.device.type != "meta"
    assert rot.inv_freq.device.type == "cpu"
    assert rot.inv_freq.dtype == torch.float32
    assert adapter.rope_provenance["slots"]["k"]["shift_err"] <= 2e-2


def test_rope_selfcheck_materializes_cpu_offloaded_fold_weights(tmp_path: Path) -> None:
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    adapter = tiny_adapter(tmp_path, blocks=1, name="meta-fold")
    for layer in adapter.delta_layers:
        block = adapter.model.model.layers[layer]
        la = block.linear_attn
        weights = {name: value.detach().cpu().clone() for name, value in block.named_parameters()}
        buffers = {name: value.detach().cpu().clone() for name, value in block.named_buffers()}
        add_hook_to_module(block, AlignDevicesHook(execution_device="cpu", offload=True, weights_map=weights,
                                                  place_submodules=True))
        for name, value in buffers.items():
            if "." not in name:
                setattr(block, name, value)
        la.dt_bias = torch.nn.Parameter(weights["linear_attn.dt_bias"].clone(), requires_grad=False)
        assert la.conv1d.weight.device.type == "meta"
        assert la.dt_bias.device.type == "cpu"

    report = adapter.rope_selfcheck()

    assert report["slots"]["k"]["round_trip_err"] <= 2e-2
    assert all(adapter.model.model.layers[i].linear_attn.conv1d.weight.device.type == "meta"
               for i in adapter.delta_layers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed cuda:0/cpu placement requires CUDA")
def test_rope_selfcheck_with_mixed_receiver_cuda_cpu_placement(tmp_path: Path) -> None:
    from accelerate import dispatch_model

    adapter = tiny_adapter(tmp_path, blocks=1, name="mixed-fold")
    dmap = {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "model.layers.2": "cpu",
        "model.layers.3": "cuda:0",
        "model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }
    dispatch_model(adapter.model, device_map=dmap, main_device=torch.device("cuda:0"), force_hooks=True)
    adapter.layer_devices = (torch.device("cpu"), torch.device("cpu"), torch.device("cpu"), torch.device("cuda:0"))
    la = adapter.model.model.layers[0].linear_attn
    hook = adapter.model.model.layers[0]._hf_hook
    la.dt_bias = torch.nn.Parameter(hook.weights_map["linear_attn.dt_bias"].clone(), requires_grad=False)
    assert la.conv1d.weight.device.type == "meta"
    assert la.dt_bias.device.type == "cpu"

    report = adapter.rope_selfcheck()

    assert report["slots"]["k"]["round_trip_err"] <= 2e-2
