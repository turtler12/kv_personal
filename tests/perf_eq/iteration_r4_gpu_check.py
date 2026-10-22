"""GPU check of the memory-portable stage-1 nu sweep (not a pytest file): real pair models, synthetic docs (as
``kvt perf``).

    .venv/bin/python tests/perf_eq/iteration_r4_gpu_check.py [pair] [n_docs] [nu,nu,...]

Moments once, then the sweep twice: every candidate map in ONE held-out pass (room unlimited, as on a big GPU) and
one pass per map (room 0, the smallest GPU; later passes read the select docs from the slot cache). Prints each
sweep's seconds and peak GiB above the models and moments, and per nu the relative differences of map, NRMSE and NLL
between the two (the table must be the same).
"""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.load import load_pair
from kvt.methods import reldepth_ridge as rr
from kvt.perf import Perf, _sync


def main() -> None:
    pair = sys.argv[1] if len(sys.argv) > 1 else "qwen3-1.7b__qwen3-8b"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    nus = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "2,4,8,16").split(","))
    p = load_pair(pair, maps=("sup1k",))
    pf = Perf(p, "sup1k", n, log=lambda s: None)
    ctx, out, moments, _ = pf._stage1_context(n, None)
    moments()
    cfg = pf.method.stage1
    out["room_gib"] = round(rr._map_room(ctx) / 2**30, 1)
    got = {}
    for name, room in (("one_pass", 1 << 62), ("pass_per_map", 0)):
        rr._map_room = lambda c, room=room: room                                     # noqa: E731
        _sync()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        got[name] = rr.sweep(cfg, nus, ctx)                                            # type: ignore[arg-type]
        _sync()
        out[f"{name}_s"] = round(time.perf_counter() - t0, 2)
        out[f"{name}_peak_gib_above_models_and_moments"] = round((torch.cuda.max_memory_allocated() - base) / 2**30, 1)

    def mean(h) -> float:  # noqa: ANN001
        return sum(h.nlls) / len(h.nlls)

    out["rows"] = [{"nu": a.nu, "solve_s": round(a.solve_s, 2), "nll": mean(a.heldout),
                    "map_gib": round(sum(t.numel() * 4 for lm in a.map.layers for t in lm.tensors().values()) / 2**30, 2),
                    "map_on_host": all(lm.W.device.type == "cpu" for lm in a.map.layers),
                    "map_rel_diff": max(float((x.W - y.W).norm() / y.W.norm())
                                        for x, y in zip(a.map.layers, b.map.layers, strict=True)),
                    "nrmse_rel_diff": abs(a.heldout.nrmse()["pooled"] / b.heldout.nrmse()["pooled"] - 1),
                    "nll_rel_diff": abs(mean(a.heldout) / mean(b.heldout) - 1),
                    "same_digest": a.heldout.digest == b.heldout.digest}
                   for a, b in zip(got["one_pass"], got["pass_per_map"], strict=True)]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
