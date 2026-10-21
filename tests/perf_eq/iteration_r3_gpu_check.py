"""GPU sanity check of the stage-1 nu sweep (not a pytest file): real pair models, synthetic 32k docs (as ``kvt perf``).

    .venv/bin/python tests/perf_eq/iteration_r3_gpu_check.py [pair] [n_docs] [nu,nu,...]

Moments once, then (a) the sweep (every nu solved, ONE held-out pass with NLL) and (b) the per-nu way: a single-nu
``ReldepthRidge.fit`` (its own NRMSE pass) plus a held-out NLL pass of its map, per nu. Prints both wall times and the
relative differences of the maps, NRMSE and NLL between (a) and (b) per nu, next to the NLL difference of the same
map scored in two separate passes (the GPU run-to-run floor).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace

import torch

from kvt.config.load import load_pair
from kvt.methods.nrmse import heldout_pass
from kvt.methods.reldepth_ridge import ReldepthRidge, sweep
from kvt.perf import Perf, _sync


def main() -> None:
    pair = sys.argv[1] if len(sys.argv) > 1 else "qwen3-1.7b__qwen3-8b"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    nus = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "2,4,8,16").split(","))
    p = load_pair(pair)
    pf = Perf(p, next(m for m, e in p.maps.items() if e.legacy_run_key is None), n, log=lambda s: None)
    ctx, out, moments = pf._stage1_context(n, None)
    moments()
    cfg = pf.method.stage1
    _sync()
    t0 = time.perf_counter()
    got = sweep(cfg, nus, ctx)                                                       # type: ignore[arg-type]
    _sync()
    out["sweep_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    alone = {}
    for r in got:
        m, rec = ReldepthRidge().fit(replace(cfg, nu=r.nu), ctx)                     # type: ignore[arg-type]
        alone[r.nu] = (m, rec, heldout_pass({"m": m}, ctx, tag=f"alone{r.nu}", nll=True)["m"])
    _sync()
    out["per_nu_fits_s"] = round(time.perf_counter() - t0, 2)

    def mean(h) -> float:  # noqa: ANN001
        return sum(h.nlls) / len(h.nlls)

    rows = []
    for r in got:
        m, rec, h = alone[r.nu]
        again = heldout_pass({"m": m}, ctx, tag=f"again{r.nu}", nll=True)["m"]    # the GPU run-to-run floor
        rows.append({"nu": r.nu, "solve_s": round(r.solve_s, 2), "nrmse": r.heldout.nrmse()["pooled"],
                     "nll": mean(r.heldout),
                     "map_rel_diff": max(float((a.W - b.W).norm() / b.W.norm())
                                         for a, b in zip(r.map.layers, m.layers, strict=True)),
                     "nrmse_rel_diff": abs(r.heldout.nrmse()["pooled"] / rec["nrmse"]["pooled"] - 1),
                     "nll_rel_diff_sweep_vs_alone": abs(mean(r.heldout) / mean(h) - 1),
                     "nll_rel_diff_alone_vs_alone": abs(mean(again) / mean(h) - 1)})
    out["rows"] = rows
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
