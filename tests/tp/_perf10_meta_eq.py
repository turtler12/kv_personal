"""Perf scout (round 10), CPU only: the GLM-5.3 meta model built with the default ``re`` cache and with a large one
has the same modules (types), parameters / buffers (shapes, dtypes). Not collected by pytest."""

from __future__ import annotations

import json
import re
import sys
import time

import torch


def sig(m: torch.nn.Module) -> list:
    return ([(n, type(x).__name__) for n, x in m.named_modules()]
            + [(n, tuple(p.shape), str(p.dtype)) for n, p in m.named_parameters()]
            + [(n, tuple(b.shape), str(b.dtype)) for n, b in m.named_buffers()])


def main() -> None:
    from kvt.dist.mla import meta_model
    from kvt.models import registry

    cfg = registry.hf_config(registry.model_spec(sys.argv[1]))
    q = cfg.quantization_config
    skip = q.get("modules_to_not_convert") if isinstance(q, dict) else q.modules_to_not_convert
    out = {"patterns": len(skip or [])}
    t0 = time.perf_counter()
    a = sig(meta_model(cfg, dtype=torch.bfloat16))
    out["default_s"] = round(time.perf_counter() - t0, 1)
    re._MAXCACHE = 1 << 16
    t0 = time.perf_counter()
    b = sig(meta_model(cfg, dtype=torch.bfloat16))
    out["bigre_s"] = round(time.perf_counter() - t0, 1)
    out["equal"] = a == b
    out["n_sig"] = len(a)
    out["fp8_linears"] = sum(1 for x in a if len(x) == 2 and x[1] == "FP8Linear")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
