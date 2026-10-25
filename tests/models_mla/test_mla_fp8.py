"""FP8 pieces of the MLA adapter on CPU (agent B-mla). The fine-grained FP8 Triton / DeepGEMM kernel has no CPU path,
so the kernel is replaced by a CPU stand-in computing the same function (``F.linear(x, dequant(W))``); what is
tested is the code around it (ported from the old tests/kvt/test_fp8_grad.py and test_glm5_absorb.py):

* ``dequant_fp8_block`` (exact blocks, ragged edges, per-tensor scale);
* the ``fp8_linear`` input-gradient wrapper (forward = the kernel, backward = autograd of the dequantised linear,
  no weight grads, bf16 backward close to fp32) and ``fp8_input_grads`` patching / restoring transformers' module
  global so ``FP8Linear`` picks it up;
* the experts recompute backward on a real tiny GLM-5.3 experts module and through the whole model;
* FP8 row chunking (split below the limit, equal result, composes with input grads);
* absorbed decode with an FP8-like ``kv_b_proj`` (activation fake-quant) = the expanded path;
* the FP8 config fix-up and the bf16-module check.
The real-kernel checks (``mla_dsa.fp8_selfcheck``) run in the pod smoke.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mla_helpers import custom_fixture, load, tiny
from transformers.integrations import finegrained_fp8 as f8

from kvt.models import fp8_grad
from kvt.models.fp8_grad import dequant_fp8_block, fp8_input_grads, install_fp8_row_chunking, wrap_fp8_linear
from kvt.models.mla_absorb import fake_quant
from kvt.models.mla_dsa import VARIANTS, check_bf16_modules, decode_selfcheck, fix_fp8_config


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _quantized(n: int, k: int, block: int = 128, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g)
    sn, sk = -(-n // block), -(-k // block)
    scale = torch.rand(sn, sk, generator=g) * 0.02 + 0.005
    full = scale.repeat_interleave(block, 0)[:n].repeat_interleave(block, 1)[:, :k]
    q = (w / full).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale, q.float() * full


def _cpu_kernel(input, weight, weight_scale_inv, block_size=None, bias=None,  # noqa: ANN001,ANN201
                activation_scale=None, allow_deepgemm=True):
    out = torch.nn.functional.linear(input, dequant_fp8_block(weight, weight_scale_inv, block_size, input.dtype))
    return out if bias is None else out + bias


# ------------------------------------------------------------------------------------------------- dequant
def test_dequant_blockwise() -> None:
    for n, k in ((256, 384), (200, 130)):   # exact blocks and ragged edges
        q, s, ref = _quantized(n, k)
        assert torch.equal(dequant_fp8_block(q, s, (128, 128)), ref)
    q, _s, _ = _quantized(64, 64)
    assert torch.equal(dequant_fp8_block(q, torch.tensor(0.5), None), q.float() * 0.5)
    assert dequant_fp8_block(q, torch.tensor(0.5), None, torch.bfloat16).dtype == torch.bfloat16


# ------------------------------------------------------------------------------------------------- linear grads
def test_wrapper_forward_and_input_grad() -> None:
    q, s, ref_w = _quantized(256, 384, seed=1)
    wrapped = wrap_fp8_linear(_cpu_kernel, "fp32")
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(5, 7, 384, generator=torch.Generator().manual_seed(2)).to(dtype).requires_grad_(True)
        y = wrapped(x, q, s, [128, 128])
        assert torch.equal(y, _cpu_kernel(x.detach(), q, s, [128, 128]))          # forward = the kernel
        g = torch.randn(y.shape, generator=torch.Generator().manual_seed(3)).to(dtype)
        (y * g).sum().backward()
        x2 = x.detach().clone().requires_grad_(True)
        (torch.nn.functional.linear(x2.float(), ref_w) * g.float()).sum().backward()
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(x.grad.float(), x2.grad.float(), rtol=tol, atol=tol)
    with torch.no_grad():
        assert torch.equal(wrapped(x.detach(), q, s, [128, 128]), _cpu_kernel(x.detach(), q, s, [128, 128]))


def test_bf16_backward_close_to_fp32() -> None:
    q, s, _ = _quantized(256, 384, seed=8)
    grads = {}
    for dt in ("fp32", "bf16"):
        x = torch.randn(6, 384, generator=torch.Generator().manual_seed(9)).requires_grad_(True)
        wrap_fp8_linear(_cpu_kernel, dt)(x, q, s, [128, 128]).square().sum().backward()
        grads[dt] = x.grad
    assert float((grads["bf16"] - grads["fp32"]).norm() / grads["fp32"].norm()) < 1e-2
    with pytest.raises(ValueError):
        wrap_fp8_linear(_cpu_kernel, "fp16")  # type: ignore[arg-type]


def test_context_patches_fp8linear_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    q, s, ref_w = _quantized(256, 384, seed=4)
    lin = f8.FP8Linear(384, 256, block_size=(128, 128))
    with torch.no_grad():
        lin.weight = torch.nn.Parameter(q, requires_grad=False)
        lin.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
    monkeypatch.setattr(f8, "fp8_linear", _cpu_kernel)
    with fp8_input_grads(None, "fp32"):
        assert f8.fp8_linear is not _cpu_kernel
        with fp8_input_grads(None, "fp32"):                                         # nested: no-op
            x = torch.randn(3, 384, generator=torch.Generator().manual_seed(5), requires_grad=True)
            lin(x).square().sum().backward()
    assert f8.fp8_linear is _cpu_kernel
    x2 = x.detach().clone().requires_grad_(True)
    torch.nn.functional.linear(x2, ref_w).square().sum().backward()
    torch.testing.assert_close(x.grad, x2.grad, rtol=1e-4, atol=1e-4)
    assert lin.weight.grad is None


# ------------------------------------------------------------------------------------------------- experts grads
def test_experts_recompute_backward(tiny_root: Path) -> None:
    """``fp8_grad_check``'s experts part on a real (bf16 -> fp32) GLM-5.3 experts module: the recompute backward =
    autograd of the per-expert SwiGLU sum, for d hidden and d routing weights."""
    a = load(tiny("glm_moe_dsa", tiny_root), fp32=True)
    out = fp8_grad.fp8_grad_check(a.model, "fp32", x_rows=5)
    assert "linear" not in out
    assert out["experts"]["rel_err_hidden"] < 1e-5 and out["experts"]["rel_err_weights"] < 1e-5


@pytest.mark.parametrize(("bwd", "tol"), [("fp32", 1e-5), ("bf16", 2e-2)])
def test_fp8_input_grads_through_the_model(tiny_root: Path, bwd: str, tol: float) -> None:
    """Under ``fp8_input_grads`` (experts wrapped, MoE grad_fn hooks) the input gradient through the whole tiny
    GLM-5.3 (fp32 forward) equals plain fp32 autograd to the precision of the recompute backward's dtype; afterwards
    the experts forwards are restored. The error is measured against the gradient's scale (max |diff| / max |ref|
    and the norm ratio): the gradients reach ~3e2, so an elementwise rtol / atol on near-zero entries measures
    summation order, not the backward (it failed at 3.7e-4 elementwise on the 4090 pod's CPU kernels). Measured on
    the lead VM CPU: fp32 7e-7, bf16 6e-3."""
    a = load(tiny("glm_moe_dsa", tiny_root), fp32=True)
    ids = torch.randint(16, 97, (1, 9), generator=torch.Generator().manual_seed(0))
    emb = a.model.get_input_embeddings()(ids).detach()
    grads = []
    for ctx in (True, False):
        x = emb.clone().requires_grad_(True)
        cm = fp8_input_grads(a.model, bwd) if ctx else torch.enable_grad()
        with cm:
            a.model(inputs_embeds=x).logits.square().sum().backward()
        grads.append(x.grad)
    got, ref = grads
    diff = (got - ref).abs()
    assert float(diff.max() / ref.abs().max()) <= tol
    assert float(diff.norm() / ref.norm()) <= tol
    assert all("forward" not in m.__dict__ for m in fp8_grad.experts_modules(a.model))


# ------------------------------------------------------------------------------------------------- row chunking
def test_row_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    q, s, ref_w = _quantized(256, 384, seed=6)
    calls: list[int] = []

    def kernel(x, w, sc, bs=None, bias=None, act=None, dg=True):  # noqa: ANN001,ANN202
        calls.append(int(x.reshape(-1, x.shape[-1]).shape[0]))
        return _cpu_kernel(x, w, sc, bs, bias, act, dg)

    monkeypatch.setattr(f8, "fp8_linear", kernel)
    install_fp8_row_chunking(max_out=256 * 10)
    install_fp8_row_chunking(max_out=256 * 10)                                     # idempotent
    x = torch.randn(3, 9, 384, generator=torch.Generator().manual_seed(7))
    y = f8.fp8_linear(x, q, s, [128, 128])
    assert calls == [10, 10, 7]                         # 27 rows x 256 outputs in blocks of 10 rows
    torch.testing.assert_close(y, _cpu_kernel(x, q, s, [128, 128]), rtol=1e-5, atol=1e-4)
    calls.clear()
    f8.fp8_linear(x[:, :2], q, s, [128, 128])
    assert calls == [6]                                 # under the limit: one call
    with fp8_input_grads(None, "fp32"):
        xg = x.clone().requires_grad_(True)
        f8.fp8_linear(xg, q, s, [128, 128]).sum().backward()
    torch.testing.assert_close(xg.grad, torch.ones(3, 9, 256) @ ref_w, rtol=1e-4, atol=1e-4)
    f8.fp8_linear = f8.fp8_linear._kvt_orig
    assert f8.fp8_linear is kernel


# ------------------------------------------------------------------------------------------------- absorbed + FP8
class _FakeFP8Linear(torch.nn.Module):
    """FP8 weight + 128x128 block scales; forward = the fine-grained kernel's math (activations fake-quantised)."""

    def __init__(self, lin: torch.nn.Linear) -> None:
        super().__init__()
        w = lin.weight.detach().float()
        n, k = w.shape
        self.block_size = [128, 128]
        s = torch.full((-(-n // 128), k // 128), float(w.abs().max()) / 448.0)
        full = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
        self.weight = torch.nn.Parameter((w / full).to(torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequant_fp8_block(self.weight, self.weight_scale_inv, self.block_size)
        return torch.nn.functional.linear(fake_quant(x), w).to(x.dtype)


def test_absorbed_decode_with_fp8_kv_b_proj(tiny_root: Path) -> None:
    """A GLM-5.3 with a 128-wide latent and FP8-like kv_b_proj (sparse selection active): absorbed decode-state
    steps (fake-quantised latents, dequantised W) = the expanded native steps to fp32 tolerance."""
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    base = tiny("glm_moe_dsa", tiny_root)

    def make() -> torch.nn.Module:
        cfg = GlmMoeDsaConfig(vocab_size=97, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                              num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=128,
                              q_lora_rank=24, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8,
                              n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1,
                              index_n_heads=16, index_head_dim=16, index_topk=4,
                              indexer_types=["full", "shared", "full", "shared"], pad_token_id=0, eos_token_id=[0, 3],
                              max_position_embeddings=256, initializer_range=0.2,
                              rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"})
        return GlmMoeDsaForCausalLM(cfg)

    fx = custom_fixture(base, tiny_root, "glm_moe_dsa_lat128", make)
    a = load(fx, fp32=True)
    for layer in a.decoder_layers():
        layer.self_attn.kv_b_proj = _FakeFP8Linear(layer.self_attn.kv_b_proj)
    ids = torch.randint(16, 97, (23,), generator=torch.Generator().manual_seed(3))
    assert decode_selfcheck(a, ids, n_new=4)["rel_err"] < 1e-4
    assert all(layer.self_attn.__dict__["_kvt_absorb"][2] for layer in a.decoder_layers())   # FP8 detected


# ------------------------------------------------------------------------------------------------- config
def test_fp8_config_fixup_and_bf16_check() -> None:
    cfg = SimpleNamespace(quantization_config={"modules_to_not_convert": ["lm_head", "self_attn.indexers_proj"]})
    names = VARIANTS["glm_moe_dsa"].bf16_in_ckpt
    assert names == ("indexer.weights_proj",)
    assert fix_fp8_config(cfg, names)
    assert cfg.quantization_config["modules_to_not_convert"] == ["lm_head", "self_attn.indexers_proj",
                                                                 "indexer.weights_proj"]
    obj = SimpleNamespace(quantization_config=SimpleNamespace(modules_to_not_convert=None))
    assert fix_fp8_config(obj, names) and obj.quantization_config.modules_to_not_convert == ["indexer.weights_proj"]
    assert not fix_fp8_config(SimpleNamespace(), names)

    model = torch.nn.Module()
    model.indexer = torch.nn.Module()
    model.indexer.weights_proj = torch.nn.Linear(4, 4)
    check_bf16_modules(model, names)
    model.indexer.weights_proj.weight = torch.nn.Parameter(torch.zeros(4, 4).to(torch.float8_e4m3fn),
                                                           requires_grad=False)
    with pytest.raises(RuntimeError, match="loaded as FP8"):
        check_bf16_modules(model, names)
