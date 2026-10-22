"""Perf scout round 11: end-to-end wall time of a MAPPED generate eval (``kvt.evals.run.run_loaded``, the real eval
path) at the current TP degree, with a phase breakdown (synchronized timers: source prefill, map apply, receiver
``from_slots``, prefix builds, question fills, decode steps). Synthetic long-context items (``--docs`` documents of
``--doc-len`` random tokens, ``--per-doc`` questions of 60 tokens each), the stored map ``--map-file``.

Usage (pod)::

    torchrun --standalone --nproc-per-node 2 tests/tp/_perf11_mapeval.py --pair qwen3-1.7b__qwen3-32b \\
        --map-file /root/kvt/_hot/maps/qwen3-1.7b__qwen3-32b/e60bb6e4a7abb8ec/map.safetensors [--timers]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch


def synthetic_map(source, decoder, band: int):  # noqa: ANN001, ANN201
    """A seeded random SlotMap of the KVLingo layout (target layer t, slot s <- the ``band`` source layers around
    the same relative depth, slot s; centred, with y_mean) over the WHOLE receiver cache (timing only)."""
    from kvt.maps.artifact import SlotLayerMap, SlotMap
    from kvt.stats.gather import full_cache

    g = torch.Generator().manual_seed(1)
    tgt, src = full_cache(decoder), source.cache
    layers = []
    for s in tgt.slots:
        ss = src.slot(s.name)
        for t in s.layers:
            c = round(t * (src.n_layers - 1) / max(1, tgt.n_layers - 1))
            ins = tuple((min(src.n_layers - 1, max(0, c + o)), s.name) for o in range(-(band // 2), band - band // 2))
            d_in = ss.width * len(ins)
            layers.append(SlotLayerMap(target_layer=t, target_slot=s.name, inputs=ins, heads=s.heads,
                                       W=torch.randn(d_in, s.width, generator=g) / d_in ** 0.5,
                                       x_mean=torch.randn(1, d_in, generator=g) * 0.1,
                                       y_mean=torch.randn(s.width, generator=g) * 0.1))
    return SlotMap(source={}, receiver={}, n_target_layers=tgt.n_layers, layers=tuple(layers), meta={})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-32b")
    ap.add_argument("--map-file", default="", help="a stored map; empty = a synthetic map of the KVLingo shape")
    ap.add_argument("--band", type=int, default=3, help="synthetic map: source layers per target layer")
    ap.add_argument("--eval", default="quality@on")
    ap.add_argument("--docs", type=int, default=4)
    ap.add_argument("--per-doc", type=int, default=8)
    ap.add_argument("--doc-len", type=int, default=6000)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--timers", action="store_true")
    ap.add_argument("--profile", default="")
    a = ap.parse_args()

    from kvt.dist import tp

    tp.init_from_env()
    from kvt.config.load import load_evals, load_globals, load_models, load_pair
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals import benches
    from kvt.evals.arms import MAP_DTYPES
    from kvt.evals.base import ArmId, BenchItem
    from kvt.evals.run import Loaded, run_loaded
    from kvt.gen.local import LocalGenerator, served_hf
    from kvt.maps.artifact import SlotMap
    from kvt.models import registry
    from kvt.models.placement import stage_tokens
    from kvt.perf import _Bench
    from kvt.pipeline.tensor_parallel import rank_layout
    from kvt.store.rowlog import read_with_shards

    pair = load_pair(a.pair)
    models, rules, evals = load_models(), load_globals(), load_evals()
    speed = SpeedConfig().over(pair.speed)
    src_spec, tgt_spec = models[pair.source], models[pair.receiver]
    lay = rank_layout(src_spec, tgt_spec, stage_tokens(rules), train=False)
    t0 = time.perf_counter()
    source = registry.load(src_spec, lay.placement("source"), speed=speed)
    decoder = registry.load(tgt_spec, lay.placement("receiver"), speed=speed)
    load_s = time.perf_counter() - t0
    slot_map = SlotMap.load(Path(a.map_file)) if a.map_file else synthetic_map(source, decoder, a.band)
    slot_map = slot_map.shard(getattr(decoder, "tp", None))
    slot_map = slot_map.to(lambda m: source.layer_devices[m.inputs[0][0]], MAP_DTYPES["bf16"])

    g = torch.Generator().manual_seed(0)
    tok = decoder.tok

    def ids(n: int) -> str:
        return tok.decode(torch.randint(1000, 100_000, (n,), generator=g).tolist())

    docs = [ids(a.doc_len) for _ in range(a.docs)]
    n = a.docs * a.per_doc
    items = [BenchItem(id=f"g{i}", doc=f"d{i // a.per_doc}", context=docs[i // a.per_doc] + "\n\n",
                       question=ids(60), options=tuple(ids(6) for _ in range(4)), gold="A") for i in range(n)]
    base = evals.evals[a.eval]
    name = f"perf11-{base.dataset}"
    benches.BENCHES[name] = _Bench(name=name, rows=items)
    spec = replace(base, id=f"{name}@{a.eval.partition('@')[2]}", dataset=name, bench=name, n=n,
                   budget_first=a.budget, budget_retry=None)
    arm = ArmId(kind="mapped", label="map:x", model=tgt_spec.name, backend=BackendId(kind="hf"), source=src_spec.name,
                pair=pair.name, map_digest="x", map_dtype="bf16", map_run_key="x")

    times: dict[str, list[float]] = defaultdict(list)
    patched: list[tuple[object, str, object]] = []

    def wrap(obj: object, attr: str, label: str) -> None:
        real = getattr(obj, attr)

        def timed(*args, **kw):  # noqa: ANN002, ANN003, ANN202
            torch.cuda.synchronize()
            s = time.perf_counter()
            out = real(*args, **kw)
            torch.cuda.synchronize()
            times[label].append(time.perf_counter() - s)
            return out

        setattr(obj, attr, timed)
        patched.append((obj, attr, real))

    if a.timers:
        from kvt.engine.padded import PaddedEngine
        from kvt.models.gqa_decode import GqaDecodeState

        wrap(source, "forward", "source.forward")
        wrap(SlotMap, "apply", "map.apply")
        wrap(decoder, "from_slots", "recv.from_slots")
        wrap(GqaDecodeState, "build_prefix", "state.build_prefix")
        wrap(GqaDecodeState, "insert", "state.insert")
        wrap(GqaDecodeState, "fill", "state.fill")
        wrap(GqaDecodeState, "extend", "state.extend")
        wrap(PaddedEngine, "_fill", "engine._fill")

    tmp = Path(tempfile.mkdtemp(prefix="perf11-"))
    out: dict[str, object] = {"world": tp.world, "load_s": round(load_s, 1), "items": n}
    for rep in ("warm", "timed"):
        gen = LocalGenerator.from_adapter(decoder, speed=speed, loop=rules.loop)
        loaded = Loaded(model=tgt_spec, tok=tok, decoder=decoder, source=source, slot_map=slot_map, generator=gen,
                        served=served_hf(decoder))
        times.clear()
        torch.cuda.synchronize()
        prof = None
        if a.profile and rep == "timed":
            from torch.profiler import ProfilerActivity, profile

            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof.__enter__()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                res = run_loaded(spec, arm, loaded, models={tgt_spec.name: tgt_spec, src_spec.name: src_spec}, n=n, items="eval", shard=None,
                                 n_shards=1, speed=speed, rules=rules, filter_tok=None,
                                 root=lambda rel, r=rep: tmp / r / rel)
            st = dict(gen.engine.stats)
        finally:
            gen.close()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        if prof is not None:
            prof.__exit__(None, None, None)
            if tp.is_main:
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
                prof.export_chrome_trace(a.profile)
        if tp.is_main:
            _, rows = read_with_shards(res)
            toks = sum(int(r.get("gen_tokens") or 0) for r in rows.values())
            out[rep] = {"wall_s": round(wall, 2), "gen_tokens": toks, "tok_per_s": round(toks / wall, 1),
                        "stats": st,
                        "phases": {k: {"n": len(v), "s": round(sum(v), 3)} for k, v in sorted(times.items())}}
    for obj, attr, real in patched:
        setattr(obj, attr, real)
    if tp.is_main:
        print("PERF11 " + json.dumps(out, default=str))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
