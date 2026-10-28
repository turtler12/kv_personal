"""Test helpers: quantise tiny DeepSeek-V4 weights as the real checkpoints store them (FP8 e4m3 blocks and packed FP4
e2m1 experts, ue8m0 scales), write a tiny checkpoint dir in the DeepSeek key names, and dequantise a loaded model in
place (so its FP8 modules run the plain bf16 / fp32 branches on the CPU)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from torch import Tensor, nn

from kvt.models.fp8_grad import E2M1, FP4_GROUP, dequant_fp4, dequant_fp8_block

BLOCK = 16
"""FP8 block edge of the tiny checkpoints (real: 128); every tiny TP cut lands on it."""
FP8_KEYS = re.compile(r"\.(attn\.(wq_a|wq_b|wkv|wo_a|wo_b)|indexer\.wq_b|shared_experts\.w[123])\.weight$")
EXPERT_KEYS = re.compile(r"\.experts\.\d+\.w[123]\.weight$")


def _ue8m0(amax: Tensor, qmax: float) -> tuple[Tensor, Tensor]:
    """(power-of-two scale float32, its ue8m0 code) covering ``amax`` with ``qmax``."""
    e = torch.ceil(torch.log2((amax / qmax).clamp_min(2.0 ** -100))).clamp(-127, 127)
    return torch.exp2(e), (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def quant_fp8(w: Tensor, block: int = BLOCK) -> tuple[Tensor, Tensor]:
    """``w`` [N, K] -> (e4m3 [N, K], ue8m0 scales [ceil(N / block), ceil(K / block)])."""
    n, k = w.shape
    nb, kb = -(-n // block), -(-k // block)
    pad = torch.zeros(nb * block, kb * block)
    pad[:n, :k] = w.float()
    tiles = pad.view(nb, block, kb, block)
    scale, code = _ue8m0(tiles.abs().amax(dim=(1, 3)), 448.0)
    q = (tiles / scale[:, None, :, None]).view(nb * block, kb * block)[:n, :k]
    return q.to(torch.float8_e4m3fn), code


def quant_fp4(w: Tensor) -> tuple[Tensor, Tensor]:
    """``w`` [N, K] -> (packed e2m1 int8 [N, K / 2], low nibble first; ue8m0 scales [N, K / 32])."""
    n, k = w.shape
    g = w.float().view(n, k // FP4_GROUP, FP4_GROUP)
    scale, code = _ue8m0(g.abs().amax(dim=-1), 6.0)
    x = (g / scale[..., None]).view(n, k)
    mags = torch.tensor(E2M1[:8])
    idx = (x.abs()[..., None] - mags).abs().argmin(-1)
    codes = (idx | ((x < 0).long() << 3)).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.view(torch.int8), code


def deepseek_name(key: str) -> str:
    """A transformers-saved tiny key in the DeepSeek checkpoint form (no ``model.``, ``embed``, ``hc_head_*``)."""
    key = key.removeprefix("model.")
    key = re.sub(r"^embed_tokens\.", "embed.", key)
    return re.sub(r"^hc_head\.hc_(fn|base|scale)$", r"hc_head_\1", key)


def write_quantized(src: Path, dst: Path, *, dequantized: bool) -> Path:
    """The tiny checkpoint ``src`` in DeepSeek names with FP8 attention / shared experts and FP4 routed experts; with
    ``dequantized`` the same values back in bf16 and no quantization config (the exact reference)."""
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("model.safetensors", "config.json"):
            shutil.copy(f, dst / f.name)
    out: dict[str, Tensor] = {}
    for key, t in load_file(str(src / "model.safetensors")).items():
        name = deepseek_name(key)
        if FP8_KEYS.search(name) or EXPERT_KEYS.search(name):
            q, s = (quant_fp4 if EXPERT_KEYS.search(name) else quant_fp8)(t)
            if dequantized:
                deq = dequant_fp4(q, s) if q.dtype == torch.int8 else dequant_fp8_block(q, s, (BLOCK, BLOCK))
                out[name] = deq.to(torch.bfloat16)
            else:
                out[name], out[name.removesuffix(".weight") + ".scale"] = q, s
        else:
            out[name] = t
    save_file({k: v.contiguous() for k, v in out.items()}, str(dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text())
    if not dequantized:
        cfg["expert_dtype"] = "fp4"
        cfg["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "scale_fmt": "ue8m0",
                                      "activation_scheme": "dynamic", "weight_block_size": [BLOCK, BLOCK]}
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    return dst


def dequantize_(model: nn.Module, dtype: torch.dtype = torch.float32) -> nn.Module:
    """Replace every FP8 / FP4 weight of ``model`` by its dequantised ``dtype`` values in place (scales kept), every
    other float tensor cast to ``dtype``; the FP8 modules then run their plain-float branches, the experts eager."""
    for mod in model.modules():
        for name in ("weight", "gate_up_proj", "down_proj"):
            w = getattr(mod, name, None)
            s = getattr(mod, f"{name}_scale_inv" if name != "weight" else "weight_scale_inv", None)
            if not isinstance(w, Tensor) or s is None or w.element_size() != 1:
                continue
            deq = dequant_fp4(w, s) if w.dtype == torch.int8 else dequant_fp8_block(w, s, mod.block_size)
            setattr(mod, name, nn.Parameter(deq.to(dtype), requires_grad=False))
    model.set_experts_implementation("eager")
    return nn.Module.to(model, dtype)          # transformers refuses ``.float()`` on a quantised model
