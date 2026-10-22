"""Qwen3.5 2B ladder (configs/pipelines/qwen3.5-2b-ladder.toml), CPU only: for each pair the reldepth bands of the
sup1k_s2 recipe (its resolved stage1.nu, BLOCKS of (L, L, L, F)) from the real CacheSpecs of the pinned configs
(config.json in the local HF cache, no weights), the exact stage-1 map size (no intercept / centring: W only) and the
stage-2 trainable adapter size, and the placement planner's layouts on 4 x 80 GB.

    HF_HUB_CACHE=<cache with the pinned config.json> PYTHONPATH=. python scratchpads/qwen35/ladder/bands_and_memory.py [--table PAIR]
"""

from __future__ import annotations

import sys

from huggingface_hub import constants

from kvt.config.load import load_globals, load_pair
from kvt.methods.reldepth_ridge import reldepth_bands
from kvt.models import placement as P
from kvt.models import registry
from kvt.models.base import feature_groups, routing
from kvt.models.qwen3_5 import Qwen35Adapter
from kvt.stats.moments import accumulator_bytes

PAIRS = ("qwen3.5-2b__qwen3.5-4b", "qwen3.5-2b__qwen3.5-9b", "qwen3.5-2b__qwen3.5-27b")
TABLE = sys.argv[sys.argv.index("--table") + 1] if "--table" in sys.argv else "qwen3.5-2b__qwen3.5-27b"


def cache(name: str):  # noqa: ANN201
    spec = registry.model_spec(name)
    return spec, Qwen35Adapter.cache_spec_for(spec, registry.hf_config(spec, cache_dir=constants.HF_HUB_CACHE,
                                                                      local_files_only=True))


rules = load_globals()
for pname in PAIRS:
    pair = load_pair(pname, maps=("sup1k_s2",))
    method = pair.maps["sup1k_s2"].method
    nu, rank = method.stage1.nu, method.stage2.adapter.rank
    (sspec, src), (tspec, tgt) = cache(pair.source), cache(pair.receiver)
    route = routing("qwen3_5", "qwen3_5", src, tgt)
    groups = feature_groups(route, src)
    bands = reldepth_bands(src, tgt, route, groups, nu)
    w = {s.name: s.width for s in src.slots}
    n_w = n_ad = 0
    per_type: dict[str, int] = {}
    for slot in tgt.mapped_slots:
        for t, band in bands[slot.name].items():
            d_in = sum(w[f] for f in route[slot.name]) * len(band)
            n_w += d_in * slot.width
            n_ad += rank * (d_in + slot.width)
            kind = "attention" if slot.name in ("k", "v") else "DeltaNet"
            per_type[kind] = per_type.get(kind, 0) + d_in * slot.width
    print(f"== {pname}: sup1k_s2 stage1.nu = {nu} blocks, stage2 rank {rank}, docs "
          f"{method.stage1.docs.name} x {method.stage1.docs.context_len}")
    print(f"   stage-1 map W: {n_w:,} params = {n_w * 4 / 1e9:.2f} GB fp32 / {n_w * 2 / 1e9:.2f} GB bf16 "
          f"({', '.join(f'{k} {v:,}' for k, v in per_type.items())}); rank-{rank} adapter {n_ad:,} params "
          f"(+ Adam: {n_ad * 16 / 1e9:.2f} GB fp32 param+grad+2 moments)")
    print(f"   weight_gb {sspec.weight_gb} + {tspec.weight_gb}; KV bytes/token (layout) {P.kv_bytes_per_token(sspec)} "
          f"+ {P.kv_bytes_per_token(tspec)}")
    mom = accumulator_bytes(groups, route, tgt, target_cov=False)
    big = max(len(sl.layers) * sl.width for sl in tgt.mapped_slots)
    d_h = max(g.n_features for g in groups)
    print(f"   stage-1 moments (fp64, host when they do not fit a GPU): {mom / 1e9:.1f} GB; largest per-chunk fp32 "
          f"C product on the source GPU {d_h * big * 4 / 1e9:.1f} GB ({d_h} x {big})")
    one_gpu = (sspec.weight_gb + tspec.weight_gb) * 1e9 + n_w * 4 + n_ad * 16
    print(f"   stage 2 on ONE GPU, before any activation: weights {sspec.weight_gb} + {tspec.weight_gb} + fp32 map "
          f"{n_w * 4 / 1e9:.2f} + adapter/Adam {n_ad * 16 / 1e9:.2f} = {one_gpu / 1e9:.1f} GB")
    gpus = P.Gpus.parse("4x80")
    for train in (True, False):
        tok = P.stage_tokens(rules, method if train else None)
        lay = P.pair_layout(sspec, tspec, gpus, tok, train=train)
        print(f"   layout {'train (stats / fit)' if train else 'inference (mapped evals)'}: {lay}")
    lay = P.pair_layout(None, tspec, gpus, P.stage_tokens(rules), train=False)
    print(f"   layout receiver alone (answers / natives): {lay}")
    if pname == TABLE:
        print(f"   band table {pname} (target layer: type <- source layers, nearest first):")
        for t in range(tgt.n_layers):
            slot = next(s for s in tgt.mapped_slots if t in s.layers)
            kind = "F attn  " if slot.name in ("k", "v") else "L delta "
            grp = next(g for g in groups if route[slot.name][0] in g.slots)
            src_layers = [grp.layers[i] for i in bands[slot.name][t]]
            print(f"     {t:2d} {kind} <- {src_layers}  ({'k/v' if slot.name in ('k', 'v') else 'h'})")
