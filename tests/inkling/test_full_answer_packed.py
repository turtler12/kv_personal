"""Packed frozen experts preserve native outputs and input/cache gradients."""
import copy
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from kvt_vllm.inkling_full_answer_packed import PackedMatrix, _PackedLinear, load_packed_receiver
from tests.inkling.test_checkpoint_convert import backend, build_source, packed_bank


def packed_source(path):
    path.mkdir(parents=True, exist_ok=True)
    tensors = build_source(path, role="small")
    tensors["model.llm.unembed.weight"] = torch.randn(32, 32) * 0.02
    save_file(tensors, path / "source.safetensors")
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "source.safetensors")}))
    return path


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("interleave", [True, False])
def test_packed_linear_matches_dense_forward_backward_without_saved_weight(nvfp4, interleave):
    backend()
    tensors = packed_bank((2, 64, 32), nvfp4=nvfp4)
    packed = PackedMatrix(tensors, interleave=interleave)
    source = torch.randn(7, 32, dtype=torch.bfloat16)
    actual_x, expected_x = source.clone().requires_grad_(), source.clone().requires_grad_()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: saved.append(x) or x, lambda x: x):
        actual = _PackedLinear.apply(actual_x, packed, 1)
    assert saved == []
    expected = F.linear(expected_x, packed.dequantize(1, "cpu"))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(actual_x.grad, expected_x.grad, rtol=0, atol=0)
    assert packed.weight.dtype == (torch.uint8 if nvfp4 else torch.float8_e4m3fn)


def dense_copy(model):
    from transformers.models.inkling2.modeling_inkling2 import Inkling2Experts
    dense = copy.deepcopy(model)
    for layer in dense.model.layers:
        packed = layer.mlp.experts
        expert = Inkling2Experts(dense.config).to(dtype=torch.bfloat16)
        expert.gate_up_proj = torch.nn.Parameter(torch.stack([
            packed.gate_up.dequantize(i, "cpu") for i in range(packed.num_experts)]), requires_grad=False)
        expert.down_proj = torch.nn.Parameter(torch.stack([
            packed.down.dequantize(i, "cpu") for i in range(packed.num_experts)]), requires_grad=False)
        layer.mlp.experts = expert
    return dense.eval().requires_grad_(False)


@pytest.mark.parametrize("storage", ["cpu", "device"])
def test_real_native_receiver_logits_cache_gradients_and_budget(tmp_path, storage):
    backend()
    from kvt_vllm.inkling_full_answer_receiver import NativeAnswerReceiver
    source = packed_source(tmp_path / "source")
    model = load_packed_receiver(source, devices=("cpu",), expert_storage=storage, reserve_bytes=0)
    assert all(not p.requires_grad for p in model.parameters())
    assert model.model.layers[0].mlp.gate.weight.dtype == torch.float32
    assert not any(x.device.type == "meta" for x in [*model.parameters(), *model.buffers()])
    packed, dense = NativeAnswerReceiver(model), NativeAnswerReceiver(dense_copy(model))
    prefix, suffix = [1, 3, 4, 7, 9, 6], [5, 6, 8]
    pstate, dstate = packed.capture(prefix), dense.capture(prefix)
    pglobal = packed.globals_from(pstate, device="cpu").detach().requires_grad_()
    dglobal = dense.globals_from(dstate, device="cpu").detach().requires_grad_()
    torch.testing.assert_close(pglobal, dglobal, rtol=0, atol=0)
    plogits = packed.logits(pstate, suffix, global_kv=pglobal)
    dlogits = dense.logits(dstate, suffix, global_kv=dglobal)
    torch.testing.assert_close(plogits, dlogits, rtol=0, atol=0)
    plogits.float().square().sum().backward()
    dlogits.float().square().sum().backward()
    torch.testing.assert_close(pglobal.grad, dglobal.grad, rtol=0, atol=0)
    assert torch.isfinite(pglobal.grad).all() and pglobal.grad.abs().sum() > 0
    report = model.packed_load_report
    assert report["dense_expert_weight_bytes_saved_for_backward"] == 0
    assert report["packed_expert_bytes"] > 0
    with pytest.raises(ValueError, match="weight budget"):
        load_packed_receiver(source, devices=("cpu",), max_memory={"cpu": 1}, reserve_bytes=0)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_cross_device_native_cache_gradient(tmp_path):
    backend()
    from kvt_vllm.inkling_full_answer_receiver import NativeAnswerReceiver
    source = packed_source(tmp_path / "source")
    model = load_packed_receiver(source, devices=("cuda:0", "cuda:1"), reserve_bytes=0)
    receiver = NativeAnswerReceiver(model)
    snapshot = receiver.capture([1, 3, 4, 5, 6])
    cache = receiver.globals_from(snapshot, device="cuda:0").detach().requires_grad_()
    logits = receiver.logits(snapshot, [7, 8, 9], global_kv=cache)
    assert logits.device == torch.device("cuda:1")
    logits.float().square().sum().backward()
    assert torch.isfinite(cache.grad).all() and cache.grad.abs().sum() > 0


def test_packed_loader_matches_upstream_checkpoint_conversion(tmp_path):
    backend()
    from transformers import AutoConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM

    from scripts import inkling_checkpoint_convert as conversion
    source = packed_source(tmp_path / "source")
    converted = tmp_path / "tiny-dense-reference"
    conversion.convert(source, converted, model="fixture-small", revision="a" * 40)
    config = AutoConfig.from_pretrained(converted).get_text_config()
    native = Inkling2ForCausalLM.from_pretrained(converted, config=config, dtype=torch.bfloat16,
                                                attn_implementation="eager").eval()
    packed = load_packed_receiver(source, devices=("cpu",), reserve_bytes=0)
    dense = dense_copy(packed)
    for name, value in native.state_dict().items():
        torch.testing.assert_close(value, dense.state_dict()[name], rtol=0, atol=0)
        assert value.dtype == dense.state_dict()[name].dtype
    tokens = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.no_grad():
        torch.testing.assert_close(native(tokens).logits, packed(tokens).logits, rtol=0, atol=0)


def test_balanced_contiguous_ranges_include_fixed_endpoints_and_reserve():
    from kvt_vllm.inkling_full_answer_packed import balanced_layer_ranges
    devices = ("cuda:0", "cuda:1")
    layers, fixed = [4, 4, 4, 8, 8, 8], {"cuda:0": 2, "cuda:1": 6}
    ranges = balanced_layer_ranges(layers, fixed, devices, dict.fromkeys(devices, 26), 2)
    assert ranges == {"cuda:0": (0, 4), "cuda:1": (4, 6)}
    assert max(fixed[d] + sum(layers[slice(*ranges[d])]) for d in devices) == 22
    with pytest.raises(ValueError, match="weight budget"):
        balanced_layer_ranges(layers, fixed, devices, dict.fromkeys(devices, 23), 2)


def test_balanced_ranges_match_bruteforce_optimum():
    import itertools
    import random

    from kvt_vllm.inkling_full_answer_packed import balanced_layer_ranges
    rng = random.Random(9)
    devices = ("cuda:0", "cuda:1", "cuda:2")
    for _ in range(25):
        layers = [rng.randint(1, 9) for _ in range(7)]
        fixed = {device: rng.randint(0, 12) for device in devices}
        limits = {device: rng.randint(16, 30) for device in devices}
        feasible = []
        for middle in itertools.combinations(range(1, len(layers)), 2):
            cuts = (0, *middle, len(layers))
            loads = [fixed[d] + sum(layers[cuts[i]:cuts[i + 1]]) for i, d in enumerate(devices)]
            if all(load + 2 <= limits[d] for load, d in zip(loads, devices, strict=True)):
                feasible.append(max(loads))
        if not feasible:
            with pytest.raises(ValueError, match="weight budget"):
                balanced_layer_ranges(layers, fixed, devices, limits, 2)
        else:
            ranges = balanced_layer_ranges(layers, fixed, devices, limits, 2)
            assert [index for d in devices for index in range(*ranges[d])] == list(range(len(layers)))
            peak = max(fixed[d] + sum(layers[slice(*ranges[d])]) for d in devices)
            assert peak == min(feasible)
