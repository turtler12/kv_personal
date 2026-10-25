"""kvt/models/fp8_dequant.py: dequant equals the old ``mistral3.dequantize_fp8`` bit for bit; key remap rules; the
streaming reader over a sharded FP8 checkpoint; an FP8 Mistral3 checkpoint loads into the same bf16 parameters as
its pre-dequantized twin."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from kvt.models.fp8_dequant import CheckpointIndex, block_of, dequantize, remap_key, stream_state_dict
from tests.models_gqa.conftest import CPU, GOLDEN, MISTRAL_REMAP, VLM_SKIP, ministral3_spec

FP8 = torch.float8_e4m3fn


def test_dequantize_matches_old_bitwise() -> None:
    g = load_file(str(GOLDEN / "fp8_old.safetensors"))
    w = g["w"]
    assert torch.equal(dequantize(w, g["s_tensor"], block=None), g["per_tensor"])
    assert torch.equal(dequantize(w, g["s_tensor"].float(), block=None, dtype=torch.float32), g["per_tensor_fp32"])
    blk = block_of(tuple(w.shape), g["s_block"])
    assert blk == (4, 4)
    assert torch.equal(dequantize(w, g["s_block"], block=blk), g["per_block"])


def test_dequantize_refuses_bad_scales() -> None:
    w = torch.zeros(8, 12).to(FP8)
    with pytest.raises(ValueError):
        dequantize(w, torch.ones(2, 3), block=None)
    with pytest.raises(ValueError):
        dequantize(w, torch.ones(2, 2), block=(4, 4))
    with pytest.raises(ValueError):
        block_of((8, 12), torch.ones(3, 5))


def test_remap_key_rules() -> None:
    remap = {"model.language_model.": "model.", "model.": "zzz.", "lm_head.": "lm_head."}
    assert remap_key("model.language_model.layers.0.q.weight", remap, VLM_SKIP) == "model.layers.0.q.weight"  # longest
    assert remap_key("model.norm.weight", remap, VLM_SKIP) == "zzz.norm.weight"
    assert remap_key("model.vision_tower.x.weight", remap, VLM_SKIP) is None
    assert remap_key("model.multi_modal_projector.w", remap, VLM_SKIP) is None
    assert remap_key("model.language_model.layers.0.q.weight_scale_inv", remap, VLM_SKIP) is None
    assert remap_key("model.language_model.layers.0.q.activation_scale", remap, VLM_SKIP) is None
    assert remap_key("anything.weight", {}, ()) == "anything.weight"
    with pytest.raises(KeyError):
        remap_key("other.weight", MISTRAL_REMAP, VLM_SKIP)


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 e4m3 + float32 weight_scale_inv (as the 128B checkpoint)."""
    scale = (w.float().abs().max() / 448.0).clamp_min(1e-12).reshape(())
    return (w.float() / scale).to(FP8), scale


def _fp8_twins(src: Path, tmp: Path) -> tuple[Path, Path]:
    """Two checkpoints of the golden Mistral3: ``fp8/`` (text linears FP8 + per-tensor scale + activation_scale, two
    shards, a scale in the other shard) and ``ref/`` (the same weights dequantized to bf16 up front)."""
    sd = load_file(str(src / "model.safetensors"))
    fp8_sd, ref_sd = {}, {}
    for k, v in sd.items():
        linear = k.startswith("model.language_model.layers.") and k.endswith("proj.weight")
        if linear:
            q, s = _quantize(v)
            fp8_sd[k], fp8_sd[k + "_scale_inv"] = q, s
            fp8_sd[k.removesuffix("weight") + "activation_scale"] = torch.tensor(1.0)
            ref_sd[k] = dequantize(q, s, block=None)
        else:
            fp8_sd[k], ref_sd[k] = v, v
    out = []
    for name, state in (("fp8", fp8_sd), ("ref", ref_sd)):
        d = tmp / name
        d.mkdir()
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(src / f, d / f)
        keys = sorted(state)
        half = len(keys) // 2
        shards = {"model-00001-of-00002.safetensors": keys[:half], "model-00002-of-00002.safetensors": keys[half:]}
        weight_map = {}
        for shard, names in shards.items():
            save_file({n: state[n].contiguous() for n in names}, str(d / shard), metadata={"format": "pt"})
            weight_map.update({n: shard for n in names})
        (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
        out.append(d)
    return out[0], out[1]


def test_stream_state_dict_dequantizes_across_shards(tmp_path: Path) -> None:
    fp8_dir, ref_dir = _fp8_twins(GOLDEN / "ministral3", tmp_path)
    idx = CheckpointIndex.of(fp8_dir)
    scale_shards = {idx.weight_map[k] for k in idx.weight_map if k.endswith("_scale_inv")}
    weight_shards = {idx.weight_map[k.removesuffix("_scale_inv")] for k in idx.weight_map if k.endswith("_scale_inv")}
    assert len(scale_shards | weight_shards) == 2, "the fixture must put some scales in the other shard"
    got = dict(stream_state_dict(idx, MISTRAL_REMAP, VLM_SKIP))
    ref = dict(stream_state_dict(CheckpointIndex.of(ref_dir), MISTRAL_REMAP, VLM_SKIP))
    assert set(got) == set(ref) and not any("vision" in k or "scale" in k for k in got)
    assert all(k.startswith(("model.", "lm_head.")) for k in got)
    for k in ref:
        assert got[k].dtype == torch.bfloat16 and torch.equal(got[k], ref[k]), k
    broken = {k: v for k, v in idx.weight_map.items() if not k.endswith("q_proj.weight_scale_inv")}
    with pytest.raises(KeyError, match="_scale_inv is missing"):
        dict(stream_state_dict(CheckpointIndex(root=fp8_dir, weight_map=broken), MISTRAL_REMAP, VLM_SKIP))


def test_stream_state_dict_cut_equals_full_then_cut(tmp_path: Path) -> None:
    """``cut_of`` (a TP rank's slice): bf16, per-tensor FP8 (read as the slice) and block-scaled FP8 (read whole, then
    cut) tensors equal the full dequantized tensor cut afterwards, bit for bit, on both dims."""
    torch.manual_seed(0)
    w = torch.randn(16, 24)
    q, s = _quantize(w)
    qb = (w / 0.01).clamp(-448, 448).to(FP8)
    sb = torch.rand(4, 6) * 0.02 + 0.001                               # 4 x 4 blocks
    state = {"a.weight": q, "a.weight_scale_inv": s, "b.weight": qb, "b.weight_scale_inv": sb,
             "c.weight": w.to(torch.bfloat16), "d.weight": w.to(torch.bfloat16)}
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    idx = CheckpointIndex(root=tmp_path, weight_map={k: "model.safetensors" for k in state})
    cuts = {"a.weight": (0, slice(4, 12)), "b.weight": (1, slice(8, 16)), "c.weight": (1, slice(3, 7))}
    full = dict(stream_state_dict(idx, {}, ()))
    got = dict(stream_state_dict(idx, {}, (), cut_of=cuts.get))
    assert set(got) == set(full) == {"a.weight", "b.weight", "c.weight", "d.weight"}
    for k, t in full.items():
        ref = t if k not in cuts else t.narrow(cuts[k][0], cuts[k][1].start, cuts[k][1].stop - cuts[k][1].start)
        assert got[k].is_contiguous() and got[k].dtype == torch.bfloat16 and torch.equal(got[k], ref), k


def test_fp8_checkpoint_loads_dequantized(tmp_path: Path) -> None:
    from kvt.models.gqa import GqaAdapter

    fp8_dir, ref_dir = _fp8_twins(GOLDEN / "ministral3", tmp_path)
    a = GqaAdapter.load(ministral3_spec(fp8_dir, weights="fp8_dequant"), CPU)
    b = GqaAdapter.load(ministral3_spec(ref_dir), CPU)
    pa, pb = dict(a.model.named_parameters()), dict(b.model.named_parameters())
    assert set(pa) == set(pb)
    for n in pb:
        assert pa[n].dtype == torch.bfloat16 and torch.equal(pa[n], pb[n]), n
    ids = torch.arange(20, 40)[None]
    la = a.prefill(ids, logits_to_keep=3).logits
    assert torch.equal(la, b.prefill(ids, logits_to_keep=3).logits)
