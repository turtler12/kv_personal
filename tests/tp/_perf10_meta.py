"""Perf scout (round 10), CPU only: ``kvt.dist.mla.meta_model`` build time for a (possibly truncated) GLM config.
``python _perf10_meta.py <model> <layers|0=all> [bigre]``. Not collected by pytest."""

from __future__ import annotations

import cProfile
import json
import pstats
import re
import sys
import time

import torch


def main() -> None:
    model, layers = sys.argv[1], int(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[3] == "bigre":
        re._MAXCACHE = 1 << 16
    from kvt.dist.mla import meta_model
    from kvt.models import registry
    from kvt.models.mla_dsa import MlaDsaAdapter  # noqa: F401 - FP8 config fixes live in the adapter's load

    spec = registry.model_spec(model)
    cfg = registry.hf_config(spec)
    if layers:
        cfg.num_hidden_layers = layers
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    m = meta_model(cfg, dtype=torch.bfloat16)
    prof.disable()
    s = time.perf_counter() - t0
    print(json.dumps({"model": model, "layers": cfg.num_hidden_layers, "re_maxcache": re._MAXCACHE,
                      "n_modules": sum(1 for _ in m.modules()), "meta_s": round(s, 2)}), flush=True)
    pstats.Stats(prof).sort_stats("tottime").print_stats(8)


if __name__ == "__main__":
    main()
