"""DeepSeek-V4 FP4 / FP8 backward and the tensor-parallel plan on the CPU: packed e2m1 + ue8m0 dequantisation against
the code table, input gradients through frozen FP4 experts (sentinel rows included) and FP8 grouped linears against
autograd through the dequantised weights, the DeepSeek -> transformers key map over the pinned checkpoints' key lists,
and the real Flash / Pro configs sharded on the meta device (cuts on FP8 block edges, per-rank bytes)."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pytest
import torch
from torch import nn

from kvt.config.load import load_model
from kvt.models.fp8_grad import (
    E2M1,
    dequant_fp4,
    dequant_fp8_block,
    expert_weights,
    fp8_input_grads,
    scale_f32,
)
from tests.models_dsv4.quant import BLOCK, quant_fp4, quant_fp8

DATA = Path(__file__).parent / "data"


# ------------------------------------------------------------------------------------------------- dequantisation
def test_fp4_decode_table_and_nibble_order() -> None:
    """Every byte decodes to (E2M1[low nibble], E2M1[high nibble]) along K, times the group's 2^(e - 127)."""
    b = torch.arange(256, dtype=torch.uint8).view(torch.int8).reshape(4, 64)           # [N 4, K/2 64] -> K 128
    codes = torch.tensor([127, 124, 130, 127], dtype=torch.uint8)                     # scales 1, 1/8, 8, 1
    s = codes.repeat_interleave(4).reshape(4, 4).view(torch.float8_e8m0fnu)
    got = dequant_fp4(b, s)
    t = torch.tensor(E2M1)
    flat = torch.arange(256).reshape(4, 64)
    want = torch.stack((t[flat & 0xF], t[flat >> 4]), dim=-1).reshape(4, 128) * scale_f32(s).repeat_interleave(32, 1)
    assert torch.equal(got, want)
    assert scale_f32(s)[:, 0].tolist() == [1.0, 0.125, 8.0, 1.0]
    assert torch.equal(scale_f32(codes), scale_f32(codes.view(torch.float8_e8m0fnu)))
    with pytest.raises(ValueError, match="groups of 32"):
        dequant_fp4(b, s[:, :2])


def test_quantisers_round_trip() -> None:
    """The test quantisers (tests/models_dsv4/quant.py) store values the dequantisers give back within the formats'
    rounding, and exactly when re-quantised."""
    w = torch.randn(48, 96, generator=torch.Generator().manual_seed(0))
    q, s = quant_fp4(w)
    back = dequant_fp4(q, s)
    assert q.dtype == torch.int8 and q.shape == (48, 48) and s.shape == (48, 3)
    assert float((back - w).abs().max() / w.abs().max()) < 0.35
    assert torch.equal(dequant_fp4(*quant_fp4(back)), back)
    q8, s8 = quant_fp8(w)
    back8 = dequant_fp8_block(q8, s8, (BLOCK, BLOCK))
    assert float((back8 - w).abs().max() / w.abs().max()) < 0.07
    assert torch.equal(dequant_fp8_block(*quant_fp8(back8), (BLOCK, BLOCK)), back8)


# ------------------------------------------------------------------------------------------------- backward
def _v4_text(experts: int = 4, hidden: int = 64, inter: int = 32):  # noqa: ANN202 - a DeepseekV4Config
    from transformers import DeepseekV4Config

    return DeepseekV4Config(hidden_size=hidden, moe_intermediate_size=inter, n_routed_experts=experts,
                            num_experts_per_tok=2, expert_dtype="fp4", swiglu_limit=10.0, num_hidden_layers=1,
                            num_attention_heads=4, head_dim=32, layer_types=["sliding_attention"])


def _fp4_experts(seed: int = 0) -> nn.Module:
    """transformers' FP8Experts with packed-FP4 storage (as ``expert_dtype = "fp4"`` loads it), random weights."""
    from transformers.integrations.finegrained_fp8 import FP8Experts

    m = FP8Experts(_v4_text(), block_size=None, scale_fmt="ue8m0")
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in ("gate_up_proj", "down_proj"):
            w = getattr(m, name)
            full = torch.randn(w.shape[0], w.shape[1], 2 * w.shape[2], generator=g) * 0.2
            q, s = zip(*(quant_fp4(full[e]) for e in range(w.shape[0])), strict=True)
            setattr(m, name, nn.Parameter(torch.stack(q), requires_grad=False))
            setattr(m, f"{name}_scale_inv", nn.Parameter(torch.stack(s), requires_grad=False))
    return m


def _reference_forward(m: nn.Module, hidden: torch.Tensor, index: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The experts' forward through dequantised fp32 weights (the CPU stand-in for the FP4 Triton kernel); sentinel
    ids (>= num_experts) contribute nothing."""
    out = torch.zeros(hidden.shape, dtype=torch.float32)
    for r in range(hidden.shape[0]):
        for j in range(index.shape[1]):
            e = int(index[r, j])
            if e >= m.num_experts:
                continue
            gu, dn = expert_weights(m, e, torch.float32)
            out[r] = out[r] + weights[r, j].float() * (m._apply_gate(hidden[r].float() @ gu.T) @ dn.T)
    return out.to(hidden.dtype)


@pytest.mark.parametrize(("bwd", "tol"), [("fp32", 1e-5), ("bf16", 2e-2)])
def test_fp4_experts_input_grads_match_dequantised_autograd(bwd: str, tol: float) -> None:
    """``fp8_input_grads``: d hidden and d routing weights through frozen FP4 experts (one expert dequantised at a time)
    equal autograd through the dequantised weights; the forward is the module's own; sentinel picks get no gradient."""
    m = _fp4_experts()
    m.forward = lambda h, i, w, _m=m: _reference_forward(_m, h, i, w)    # the kernel's CPU stand-in
    holder = nn.Module()
    holder.experts = m
    g = torch.Generator().manual_seed(1)
    h = torch.randn(7, 64, generator=g)
    idx = torch.stack([torch.randperm(4, generator=g)[:2] for _ in range(7)])
    idx[2, 1] = 4                                                        # an expert-parallel sentinel
    w = torch.rand(7, 2, generator=g)
    w[2, 1] = 0.0
    ha, wa = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    with fp8_input_grads(holder, bwd):
        out = m(ha, idx, wa)
        assert out.grad_fn is not None and "ExpertsGrad" in type(out.grad_fn).__name__
        gy = torch.randn(out.shape, generator=g)
        (out * gy).sum().backward()
    hr, wr = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    (_reference_forward(m, hr, idx, wr) * gy).sum().backward()
    for got, ref in ((ha.grad, hr.grad), (wa.grad, wr.grad)):
        assert float((got - ref).abs().max() / ref.abs().max()) < tol
    assert float(wa.grad[2, 1]) == 0.0
    assert torch.equal(out.detach(), _reference_forward(m, h, idx, w))   # forward unchanged


def test_fp8_grouped_linear_input_grads() -> None:
    """``fp8_input_grads`` gives transformers' FP8 grouped linear (the V4 ``o_a_proj``; its forward calls the grouped
    Triton kernel directly, outside ``fp8_linear``) the per-group input gradient of the dequantised weight."""
    from transformers.integrations.finegrained_fp8 import FP8GroupedLinear

    groups, d_in, d_out = 4, 32, 16
    lin = FP8GroupedLinear(d_in, groups * d_out, groups, block_size=(BLOCK, BLOCK), scale_fmt="ue8m0")
    q, s = quant_fp8(torch.randn(groups * d_out, d_in, generator=torch.Generator().manual_seed(2)))
    lin.weight, lin.weight_scale_inv = nn.Parameter(q, requires_grad=False), nn.Parameter(s, requires_grad=False)
    deq = dequant_fp8_block(q, s, (BLOCK, BLOCK)).view(groups, d_out, d_in)
    lin.forward = lambda x: torch.einsum("...gi,goi->...go", x.float(), deq)      # the kernel's CPU stand-in
    x = torch.randn(3, 5, groups, d_in, generator=torch.Generator().manual_seed(3))
    gy = torch.randn(3, 5, groups, d_out, generator=torch.Generator().manual_seed(4))
    xa = x.clone().requires_grad_(True)
    holder = nn.Module()
    holder.o_a_proj = lin
    with fp8_input_grads(holder, "fp32"):
        (lin(xa) * gy).sum().backward()
    assert lin.__dict__.get("forward") is not None                       # restored to the stand-in afterwards
    xr = x.clone().requires_grad_(True)
    (torch.einsum("...gi,goi->...go", xr, deq) * gy).sum().backward()
    assert float((xa.grad - xr.grad).abs().max() / xr.grad.abs().max()) < 1e-5


# ------------------------------------------------------------------------------------------------- real checkpoints
def _real(name: str):  # noqa: ANN202 - (spec, config)
    from transformers import DeepseekV4Config

    return load_model(name), DeepseekV4Config.from_dict(json.loads((DATA / f"{name}.config.json").read_text()))


@pytest.mark.parametrize("name", ["deepseek-v4-flash", "deepseek-v4-pro"])
def test_checkpoint_keys_map_onto_the_quantised_model(name: str) -> None:
    """Every key of the pinned checkpoint (its index, experts >= 1 left out of the data file) maps to a distinct model
    tensor of the FP8 / FP4 meta build, per-expert keys to the fused experts, MTP keys to the ignored ones; every
    model tensor is covered."""
    from kvt.dist.dsv4 import hf_key
    from kvt.dist.mla import EXPERT_KEY, meta_model

    spec, cfg = _real(name)
    model = meta_model(cfg, dtype=torch.bfloat16, attn="eager")
    expected = set(model.state_dict())
    ignore = [re.compile(p) for p in model._keys_to_ignore_on_load_unexpected]
    keys = gzip.decompress((DATA / f"{name}.keys.txt.gz").read_bytes()).decode().split()
    plain, fused, mtp = {}, set(), 0
    for k in keys:
        n = hf_key(k)
        if any(p.search(n) for p in ignore):
            mtp += 1
            continue
        e = EXPERT_KEY.match(n)
        if e is not None:
            target = f"{e['prefix']}.{'down_proj' if e['proj'] == 'down_proj' else 'gate_up_proj'}"
            fused.add(target + ("" if e["leaf"] == "weight" else "_scale_inv"))
            continue
        assert n not in plain, (k, plain.get(n))
        plain[n] = k
    assert mtp and not set(plain) - expected, sorted(set(plain) - expected)[:5]
    assert fused <= expected and expected == set(plain) | fused, sorted(expected - set(plain) - fused)[:5]
    q = model.model.layers[3].mlp.experts
    assert q.gate_up_proj.dtype == torch.int8 and q.gate_up_proj_scale_inv.dtype == torch.float8_e8m0fnu


@pytest.mark.parametrize(("name", "world"), [("deepseek-v4-flash", 2), ("deepseek-v4-flash", 4),
                                             ("deepseek-v4-pro", 4), ("deepseek-v4-pro", 8)])
def test_real_configs_shard_on_block_edges(name: str, world: int) -> None:
    """``shard_model`` on the meta build of the pinned config: local heads / groups / indexer heads / experts,
    every FP8 cut on a 128 block edge (else it raises), and the rank's bytes within 2% of the planner's ``tp_dims``."""
    from kvt.dist.dsv4 import shard_model
    from kvt.dist.mla import meta_model
    from kvt.models.placement import GB, tp_dims

    spec, cfg = _real(name)
    full = meta_model(cfg, dtype=torch.bfloat16, attn="eager")
    total = sum(t.numel() * t.element_size() for t in full.state_dict().values())
    for rank in sorted({0, world - 1}):
        model = meta_model(cfg, dtype=torch.bfloat16, attn="eager")
        plan = shard_model(model, rank=rank, world=world)
        assert plan is not None and plan.n_kv == 1 and plan.n_q_local == cfg.num_attention_heads // world
        attn = model.model.layers[3].self_attn
        assert attn.q_b_proj.weight.shape[0] == plan.n_q_local * cfg.head_dim
        assert attn.o_a_proj.n_groups == attn.config.o_groups == cfg.o_groups // world != model.config.o_groups
        assert attn.sinks.shape[0] == plan.n_q_local and attn.kv_proj.weight.shape[0] == cfg.head_dim
        ix = next(lay.self_attn.compressor.indexer for lay in model.model.layers
                  if getattr(lay.self_attn.compressor, "indexer", None) is not None)
        assert ix.q_b_proj.weight.shape[0] == cfg.index_n_heads // world * cfg.index_head_dim
        assert model.model.layers[3].mlp.experts.num_experts == cfg.n_routed_experts // world
        got = sum(t.numel() * t.element_size() for t in model.state_dict().values())
        want = tp_dims(cfg, spec.weights).rank_bytes(total, world)
        assert abs(got - want) <= 0.02 * want, (got / GB, want / GB)


def test_pow2_is_exact_over_the_float32_range() -> None:
    """``fp8_grad.pow2`` (the jiterator-free ``exp2`` of the ue8m0 decode) equals ``2.0 ** e`` bitwise, subnormals
    and overflow included."""
    from kvt.models.fp8_grad import pow2, scale_f32

    e = torch.arange(-160, 140)
    want = torch.tensor([2.0 ** int(i) if i < 128 else float("inf") for i in e], dtype=torch.float32)
    assert torch.equal(pow2(e), want)
    codes = torch.arange(0, 255, dtype=torch.uint8)
    assert torch.equal(scale_f32(codes), torch.exp2(codes.float() - 127))
