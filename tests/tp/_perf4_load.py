"""Perf scout (round 4): model load time under TP. Not collected by pytest; run under torchrun on a GPU pod.

``real <model>``: time ``load_text_model`` (the GQA loader the adapters use) on every rank, with phase timers on
``_load_pretrained`` / ``shard_gqa_model`` / the device move (plain checkpoints) or the stream / dequant / cut split
(streamed checkpoints). ``proto <model>``: a prototype sliced loader (meta model, ``shard_gqa_model``, every tensor read
as its rank slice through ``safe_open.get_slice`` straight to the GPU; FP8 sliced BEFORE dequant), then compare every
parameter with the real loader's (``torch.equal``) when ``--check``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import torch

T: dict[str, float] = defaultdict(float)


def _timed(mod, name: str):  # noqa: ANN001, ANN202
    fn = getattr(mod, name)

    def wrap(*a, **k):  # noqa: ANN002, ANN003, ANN202
        t0 = time.perf_counter()
        out = fn(*a, **k)
        T[name] += time.perf_counter() - t0
        return out
    setattr(mod, name, wrap)


def _spec_place(model: str):  # noqa: ANN202
    from kvt.config.load import load_models
    from kvt.dist.shard import tp_placement

    return load_models()[model], tp_placement()


def real(model: str):  # noqa: ANN201
    import kvt.dist.shard as sh
    import kvt.models.gqa as g
    from kvt.dist import tp

    _timed(g, "_load_pretrained")
    _timed(sh, "shard_gqa_model")
    take = sh.ShardPlan.take

    def timed_take(self, name, t):  # noqa: ANN001, ANN202
        t0 = time.perf_counter()
        out = take(self, name, t)
        T["take"] += time.perf_counter() - t0
        return out
    sh.ShardPlan.take = timed_take
    spec, place = _spec_place(model)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m, _ = g.load_text_model(spec, place)
    torch.cuda.synchronize()
    T["total"] = time.perf_counter() - t0
    T["gib"] = torch.cuda.memory_allocated() / 2**30
    T["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return m, tp.rank


def proto(model: str):  # noqa: ANN201
    """Sliced streaming: each tensor read as this rank's slice (get_slice) and moved straight to the GPU."""
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    from kvt.dist import tp
    from kvt.dist.shard import shard_gqa_model
    from kvt.models import registry
    from kvt.models.fp8_dequant import (SCALE_SUFFIX, CheckpointIndex, block_of, checkpoint_dir, dequantize,
                                        is_fp8, remap_key)
    from kvt.models.gqa import ATTN_IMPL, _set_tensor, _weights_cache, text_config

    spec, _ = _spec_place(model)
    dev = tp.device()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cfg = registry.hf_config(spec)
    text = text_config(cfg)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16, attn_implementation=ATTN_IMPL)
    plan = shard_gqa_model(m)
    tied = bool(getattr(text, "tie_word_embeddings", False))
    index = CheckpointIndex.of(checkpoint_dir(spec.hf_id, spec.revision, cache_dir=_weights_cache(spec)))
    with_handles: dict[str, object] = {}
    for key, shard in sorted(index.weight_map.items(), key=lambda kv: kv[1]):
        name = remap_key(key, dict(spec.weight_key_remap), tuple(spec.skip_modules))
        if name is None or (tied and name == "lm_head.weight"):
            continue
        if shard not in with_handles:
            with_handles[shard] = safe_open(str(index.root / shard), framework="pt", device="cpu")
        f = with_handles[shard]
        cut = plan.cuts.get(name)
        t1 = time.perf_counter()
        if cut is None:
            t = f.get_tensor(key)
        else:
            dim, s = cut
            t = f.get_slice(key)[(slice(None),) * dim + (slice(s.start, s.stop),)]
        T["read"] += time.perf_counter() - t1
        t1 = time.perf_counter()
        if is_fp8(t):
            skey = key + SCALE_SUFFIX
            sf = with_handles.setdefault(index.weight_map[skey], safe_open(str(index.root / index.weight_map[skey]),
                                                                          framework="pt", device="cpu"))
            scale = sf.get_tensor(skey)
            if scale.numel() != 1:
                raise NotImplementedError("proto: block scales")
            t = dequantize(t.to(dev), scale.to(dev), block=block_of(tuple(t.shape), scale), dtype=torch.bfloat16)
        else:
            t = t.to(device=dev, dtype=torch.bfloat16)
        T["h2d"] += time.perf_counter() - t1
        _set_tensor(m, name, t)
    dev0 = dev
    m.model.rotary_emb = type(m.model.rotary_emb)(config=m.config).to(dev0)
    if tied:
        m.lm_head.weight = m.model.embed_tokens.weight
    torch.cuda.synchronize()
    T["total"] = time.perf_counter() - t0
    T["gib"] = torch.cuda.memory_allocated() / 2**30
    T["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return m, tp.rank


def glm(model: str):  # noqa: ANN201
    """GLM (MLA) through ``registry.load`` at a TP placement (``load_sharded``); ``model`` may be ``glm5.3@<dir>``."""
    import cProfile
    import io
    import pstats
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    import kvt.dist.mla as mla
    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models import registry
    from test_glm import _gpu_spec

    for name in ("_read", "_expert_piece", "_set"):
        _timed(mla, name)
    spec = _gpu_spec(model)
    prof = cProfile.Profile()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prof.enable()
    a = registry.load(spec, tp_placement(), speed=SpeedConfig())
    torch.cuda.synchronize()
    prof.disable()
    T["total"] = time.perf_counter() - t0
    T["gib"] = torch.cuda.memory_allocated() / 2**30
    if tp.rank == 0:
        out = io.StringIO()
        pstats.Stats(prof, stream=out).sort_stats("cumulative").print_stats(r"kvt/|autotun|from_pretrained|load_kernel|re/__init__.py.*compile|hub_kernels|kernels/", 45)
        print(out.getvalue(), flush=True)
    return a.model, tp.rank


def main() -> None:
    from kvt.dist import tp

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("real", "proto", "glm"))
    p.add_argument("model")
    p.add_argument("--check", action="store_true", help="proto: also load the real model and torch.equal all")
    a = p.parse_args()
    import os
    import re

    if os.environ.get("PERF4_BIGRE") == "1":   # the proposed fix: no re-cache thrash in the FP8 quantizer preprocess
        re._MAXCACHE = 4096
    tp.init_from_env()
    torch.cuda.set_device(tp.device())
    m, rank = {"real": real, "proto": proto, "glm": glm}[a.mode](a.model)
    res = {"rank": rank, "world": tp.world, "mode": a.mode, "model": a.model, **{k: round(v, 2) for k, v in T.items()}}
    if a.check:
        T.clear()
        ref, _ = real(a.model)
        sd, rd = m.state_dict(), ref.state_dict()
        bad = [k for k in rd if not torch.equal(sd[k], rd[k])]
        res["check_bad"] = bad[:5]
        res["check_n"] = len(rd)
        res["real_total"] = round(T["total"], 2)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
