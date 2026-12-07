"""CPU conversion tests against the real upstream mixed-expert dequantizer."""
import importlib
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from scripts import inkling_checkpoint_convert as conversion
from scripts import inkling_ridge_capture as capture


def backend():
    try:
        return importlib.import_module("transformers.core_model_loading").Inkling2LoopDequantizeExperts
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"native Inkling conversion runtime missing: {exc}")


def packed_bank(shape, *, nvfp4, seed=1):
    rng = torch.Generator().manual_seed(seed)
    experts, rows, columns = shape
    if nvfp4:
        return {"": torch.randint(0, 256, (experts, rows, columns // 2), dtype=torch.uint8, generator=rng),
                "_scale": torch.randint(1, 8, (experts, rows, columns // 16), generator=rng).to(torch.float8_e4m3fn),
                "_amax": torch.linspace(0.2417, 0.4289, experts), "_outer_scale_denominator": torch.tensor([2688.])}
    return {"": torch.randint(-8, 9, shape, generator=rng).to(torch.float8_e4m3fn),
            "_scale": torch.randint(120, 128, (experts, rows, columns // 32), dtype=torch.uint8, generator=rng)}


def build_source(path, role="mini"):
    backend()
    family, prefix = ("inkling2_loop", "Inkling2Loop") if role == "mini" else ("inkling2", "Inkling2")
    models = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    configs = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    params = dict(vocab_size=32, unpadded_vocab_size=32, hidden_size=32, num_hidden_layers=4,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                  swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=16,
                  sliding_window_size=4, d_rel=2, rel_extent=4, conv_kernel_size=3,
                  n_layers_per_attn_res_block=1, moe_intermediate_size=32,
                  n_routed_experts=2, num_experts_per_tok=1, eos_token_id=2,
                  layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"])
    if role == "mini":
        params.update(loop_layer_index_start=1, loop_layer_index_end=3, loop_num_passes=2, loop_gate_rank=4)
    config = getattr(configs, f"{prefix}TextConfig")(**params)
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    model = getattr(models, f"{prefix}TextModel")(config).eval()
    model.save_pretrained(path / "native")
    native = load_file(path / "native" / "model.safetensors")
    tensors = {f"model.llm.{key}": value for key, value in native.items()}
    for key, value in list(tensors.items()):
        if conversion.EXPERT.fullmatch(key):
            layer = int(key.split(".")[3])
            tensors.pop(key)
            tensors.update({key + suffix: tensor for suffix, tensor in packed_bank(value.shape, nvfp4=layer < 2).items()})
    # Verify irrelevant multimodal tensors are excluded and dense scalars work.
    tensors["model.visual.unused"] = torch.tensor([9.])
    save_file(tensors, path / "source.safetensors")
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(x.numel() * x.element_size() for x in tensors.values())},
                                                                           "weight_map": dict.fromkeys(tensors, "source.safetensors")}))
    outer = getattr(configs, f"{prefix}Config")(text_config=config.to_dict(), vision_config={"text_hidden_size": 32})
    config_dict = outer.to_dict()
    config_dict["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (path / "config.json").write_text(json.dumps(config_dict))
    (path / "tokenizer.json").write_text('{"fixture":"unchanged source"}')
    return tensors


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("role", ["mini", "small"])
def test_streamed_checkpoint_loads_exact_mixed_weights_and_forwards(role, tmp_path):
    source, output = tmp_path / "source", tmp_path / "bf16"
    source.mkdir()
    tensors = build_source(source, role)
    result = conversion.convert(source, output, model=f"fixture-{role}", revision="a" * 40)
    assert result["complete"]
    assert (output / "tokenizer.json").read_bytes() == (source / "tokenizer.json").read_bytes()
    assert "quantization_config" not in json.loads((output / "config.json").read_text())
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert all(key.startswith("model.llm.") and not key.endswith("_scale") for key in index)
    for key, path in index.items():
        actual = load_file(output / path)[key]
        if conversion.EXPERT.fullmatch(key):
            inputs = {key + suffix: tensors[key + suffix].to(torch.bfloat16)
                      for suffix in conversion.SUFFIXES if key + suffix in tensors}
            expected = backend()().convert(inputs, [key + s for s in conversion.SUFFIXES], [key])[key]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, tensors[key], rtol=0, atol=0)
    model = capture.load_model(str(output), revision="b" * 40, role=role, dtype="bfloat16")
    if role == "mini":
        reference = capture.load_model(str(source), revision="a" * 40, role=role, dtype="bfloat16")
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
    rows = capture.capture_states(model, torch.tensor([1, 2, 3, 4, 5]), stride=2, chunk_size=2)
    assert all(torch.isfinite(x).all() for x in rows["states"].values())
    # Check final native gate/up ordering against the actual official interleave.
    w13 = load_file(output / index["model.llm.layers.0.mlp.experts.w13_weight"])["model.llm.layers.0.mlp.experts.w13_weight"]
    expected = w13.view(2, 32, 2, 32).transpose(1, 2).reshape(2, 64, 32)
    torch.testing.assert_close(model.layers[0].mlp.experts.gate_up_proj, expected, rtol=0, atol=0)
    assert conversion.convert(source, output, model=f"fixture-{role}", revision="a" * 40) == result
    shard = output / next(iter(index.values()))
    with shard.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="tensor hash"):
        conversion.convert(source, output, model=f"fixture-{role}", revision="a" * 40)


def test_scalar_writer_and_byte_count_guard(tmp_path):
    item = {"key": "scalar", "dtype": "F32", "shape": [], "bytes": 4}
    path = tmp_path / "scalar.safetensors"
    conversion.write_tensor(path, item, [torch.tensor(1.25)])
    with safe_open(path, framework="pt") as stream:
        assert float(stream.get_tensor("scalar")) == 1.25
    with pytest.raises(ValueError, match="byte count"):
        conversion.write_tensor(tmp_path / "bad.safetensors", item, [])
    assert not (tmp_path / "bad.safetensors").exists()


def test_header_only_plan_and_bad_scale_geometry(tmp_path):
    build_source(tmp_path)
    mapping, items = conversion.plan(tmp_path)
    assert {x["encoding"] for x in items if x["expert"]} == {"NVFP4", "MXFP8"}
    assert all(x["bytes"] > 0 for x in items)
    key = next(k for k in mapping if k.endswith("w13_weight_scale"))
    path = tmp_path / "source.safetensors"
    tensors = load_file(path)
    tensors[key] = tensors[key][:, :, :-1].contiguous()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="scale geometry"):
        conversion.plan(tmp_path)


def test_nvfp4_nibble_order_matches_independent_formula():
    op = backend()()
    weight = torch.tensor([[[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]]], dtype=torch.uint8)
    inputs = {"w": weight.to(torch.bfloat16), "s": torch.tensor([[[2.]]], dtype=torch.bfloat16),
              "a": torch.tensor([1.], dtype=torch.bfloat16), "d": torch.tensor([2.], dtype=torch.bfloat16)}
    result = op.convert(inputs, ["w", "s", "a", "d"], ["out"])["out"]
    torch.testing.assert_close(result.flatten(), torch.tensor(op.E2M1_VALUES, dtype=torch.bfloat16), rtol=0, atol=0)


def test_mxfp8_exponent_blocks_match_independent_formula():
    op = backend()()
    weight = torch.ones(1, 1, 64, dtype=torch.bfloat16)
    result = op.convert({"w": weight, "s": torch.tensor([[[126, 128]]], dtype=torch.bfloat16)},
                        ["w", "s", "a", "d"], ["out"])["out"]
    torch.testing.assert_close(result.flatten(), torch.tensor([0.5] * 32 + [2.] * 32, dtype=torch.bfloat16))
