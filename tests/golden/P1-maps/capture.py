"""Golden capture for P1-maps: runs the OLD code (``~/kvt_ref``) in its own process and dumps reference values.

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/P1-maps/capture.py /home/xiaoqingsun004/kv_cache/tests/golden/P1-maps

Writes ``sampler.pt`` (old ``reason.item_seed`` / ``_uniforms`` / ``_pick``) and ``head_maps.pt`` (old per-head eval
apply ``mapper._apply_head_maps`` + ``_apply_mlp_residual`` in bf16 and fp32). Never import this next to the new kvt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from kvt.mapper import LinearHeadMap, MlpResidual, _apply_head_maps, _apply_mlp_residual

from kvt import reason

ITEM_SEEDS = [(0, "0", ""), (0, "1379", ""), (0, "q17", ""), (3, "q17", ""), (0, "q17", "retry_of_max_new=4096"),
              (0, "zebra/lgp-test-5x6-12", ""), (123456789, "élan", "x"), (0, "", "")]
UNIFORM_SEEDS = [0, 1, 2**62 + 12345]
UNIFORM_NS = [1, 7, 64, 1000, 8192]
SAMPLINGS = [dict(reason.SAMPLING), dict(reason.SAMPLING_NOTHINK), {"temperature": 1.0, "top_p": 1.0, "top_k": 50},
             {"temperature": 0.3, "top_p": 0.5, "top_k": 1}]


def sampler() -> dict:
    g = torch.Generator().manual_seed(1017)
    logits = torch.randn(24, 3000, generator=g) * 3.0
    logits[0, :5] = 40.0                                  # a near-one-hot row with ties
    u = torch.rand(24, generator=g, dtype=torch.float64)
    u[1], u[2], u[3] = 0.0, 1.0 - 1e-17, 0.5
    out: dict = {"logits_fp32": logits, "logits_bf16": logits.to(torch.bfloat16), "u": u}
    out["item_seed"] = [[s, i, salt, reason.item_seed(s, i, salt)] for s, i, salt in ITEM_SEEDS]
    out["uniforms"] = {f"{s}:{n}": torch.tensor(reason._uniforms(s, n), dtype=torch.float64)
                       for s in UNIFORM_SEEDS for n in UNIFORM_NS}
    out["samplings"] = SAMPLINGS
    for name in ("fp32", "bf16"):
        lg = out[f"logits_{name}"]
        out[f"greedy_{name}"] = reason._pick(lg, None)
        for j, sp in enumerate(SAMPLINGS):
            out[f"pick_{name}_{j}"] = reason._pick(lg, u, sp)
    out["sampler_tag"] = reason.SAMPLER
    return out


def head_maps() -> dict:
    """[B, T, d_in] features through H per-head maps (old stacked einsum), as ``kvt/arm.py`` evaluates them."""
    g = torch.Generator().manual_seed(1018)
    B, T, H, hd, d_in, hid = 2, 24, 4, 32, 256, 16
    x = torch.randn(B, T, d_in, generator=g) * 2.0 + 0.5
    W = torch.randn(d_in, H * hd, generator=g) / d_in ** 0.5
    x_mean = torch.randn(d_in, generator=g)
    x_mean_h = torch.randn(H, d_in, generator=g)            # rwridge-style per-head means
    y_mean = torch.randn(H * hd, generator=g)
    up, b1 = torch.randn(d_in, hid, generator=g) * 0.1, torch.randn(hid, generator=g) * 0.1
    down = torch.randn(hid, H * hd, generator=g) * 0.1
    out = {"x": x, "W": W, "x_mean": x_mean, "x_mean_h": x_mean_h, "y_mean": y_mean, "up": up, "b1": b1, "down": down,
           "heads": H}

    def maps(xm_rows: torch.Tensor, ym: torch.Tensor) -> list[LinearHeadMap]:
        return [LinearHeadMap(weights=W[:, h * hd:(h + 1) * hd], x_mean=xm_rows[h], y_mean=ym[h * hd:(h + 1) * hd],
                              source_layers=(0,), target_layer=0, target_head=h, kind="key") for h in range(H)]

    cases = {
        "g1": maps(x_mean.expand(H, d_in), y_mean),
        "gh": maps(x_mean_h, y_mean),
        "unc": maps(torch.zeros(H, d_in), torch.zeros(H * hd)),   # uncentered KVLingo: zero means
    }
    mlp = MlpResidual(up=up, bias=b1, down=down)
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        feats = x.to(dt)
        for name, ms in cases.items():
            y = _apply_head_maps(feats, ms)                              # [B, H, T, hd]
            out[f"{name}_{dt_name}"] = y.permute(0, 2, 1, 3).reshape(B, T, H * hd)
            if name in ("g1", "unc"):
                ym = y + _apply_mlp_residual(feats, ms, mlp)
                out[f"{name}_mlp_{dt_name}"] = ym.permute(0, 2, 1, 3).reshape(B, T, H * hd)
    return out


def main() -> None:
    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(sampler(), dst / "sampler.pt")
    torch.save(head_maps(), dst / "head_maps.pt")
    print("wrote", sorted(p.name for p in dst.glob("*.pt")))


if __name__ == "__main__":
    main()
