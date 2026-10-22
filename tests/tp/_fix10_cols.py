"""Fixer round 10: is a column block of ``mm32(x.T, y)`` bitwise the same columns of the whole product on this GPU?
(stage-1 C GEMM shapes of ministral-3b -> Mistral-128B: d = 26624, q = 90112, 4096 rows). Not collected."""

from __future__ import annotations

import sys

import torch

from kvt.gemm import mm32


def main() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    for d, q, rows, cols in [(26624, 90112, 4096, 10240), (26624, 90112, 1000, 10240), (4096, 8192, 4096, 1000),
                             (26624, 90112, 4096, 4096), (2048, 1024, 4096, 333)]:
        x = (torch.randn(rows, d, device=dev) * 3 + 1).to(torch.bfloat16)
        y = (torch.randn(rows, q, device=dev) * 2 - 0.5).to(torch.bfloat16)
        full = mm32(x.T, y)
        worst, ok = 0.0, True
        for c0 in range(0, q, cols):
            part = mm32(x.T, y[:, c0:c0 + cols])
            ref = full[:, c0:c0 + cols]
            ok &= bool(torch.equal(part, ref))
            worst = max(worst, float((part - ref).abs().max() / ref.abs().max()))
        print(f"d={d} q={q} rows={rows} cols={cols} bitwise={ok} max_rel={worst:.2e}", flush=True)
        del x, y, full
        torch.cuda.empty_cache()
    sys.exit(0)


if __name__ == "__main__":
    main()
