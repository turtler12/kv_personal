"""Fixer round 4, CPU only: :func:`kvt.dist.mla.meta_model` build time on the full GLM-5.3 config, with
:func:`kvt.dist.mla.fp8_regex_cache` (``after``) or with it patched to a no-op (``before``), plus a module signature
(name, type, parameter shapes / dtypes) to show both build the same model. ``python _fix4_meta.py before|after``.
Not collected by pytest."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sys
import time

import torch


def main() -> None:
    """Build the meta model once and print one JSON line (time, re cache size seen, signature sha)."""
    import kvt.dist.mla as mla
    from kvt.models import registry
    from kvt.models.mla_dsa import fix_fp8_config, variant

    if sys.argv[1] == "before":
        mla.fp8_regex_cache = lambda cfg: contextlib.nullcontext()
    spec = registry.model_spec("glm5.3")
    cfg = registry.hf_config(spec)
    fix_fp8_config(cfg, variant(cfg, spec.name).bf16_in_ckpt)
    t0 = time.perf_counter()
    m = mla.meta_model(cfg, dtype=torch.bfloat16)
    s = time.perf_counter() - t0
    h = hashlib.sha256()
    for n, mod in m.named_modules():
        h.update(f"{n}|{type(mod).__name__}".encode())
        for pn, p in mod.named_parameters(recurse=False):
            h.update(f"{pn}{tuple(p.shape)}{p.dtype}".encode())
    print(json.dumps({"mode": sys.argv[1], "layers": cfg.num_hidden_layers, "meta_s": round(s, 2),
                      "re_maxcache_after": re._MAXCACHE, "n_modules": sum(1 for _ in m.modules()),
                      "sig": h.hexdigest()[:16]}), flush=True)


if __name__ == "__main__":
    main()
