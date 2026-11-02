"""A/B: served mapped-arm prefix build with the layout receiver on cpu (old) vs cuda:0 (new).

Run from a kvt checkout with scripts/env.sh sourced and CUDA_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

from kvt.config.load import load_evals, load_globals, load_model
from kvt.config.schema import SpeedConfig
from kvt.evals.arms import MappedPrefix
from kvt.evals.benches import bench as get_bench
from kvt.evals.protocol import build_prompt, eval_items, head_ids
from kvt.gen.vllm import PrefixProducer, _Doc
from kvt.maps import tokfeat
from kvt.maps.artifact import SlotMap
from kvt.models import registry
from kvt.models.base import Placement
from kvt.models.gemma4 import enable_type_bands_for
from kvt_vllm import arch

MAP = "/root/kvt/maps/gemma-4-e4b__gemma-4-31b/b8437603d47f1de5/map.safetensors"
OUT = Path("/dev/shm/kvt-test-gpre")
LO, HI, N = 5_000, 100_000, 6


def pick_docs(src_spec, recv_spec, tok) -> list[tuple[str, tuple[int, ...], tuple[int, ...]]]:
    rules, evals = load_globals(), load_evals()
    cands = []
    for eid in ("longreason@on", "gsminf@on"):
        spec = evals.evals[eid]
        items = eval_items(spec, get_bench(spec.bench), "eval", rules=rules)
        for it in items[:400]:
            p = build_prompt(spec, it, recv_spec, tok, qonly=False)
            ids = tuple(p.ids[:p.context_len])
            if LO <= len(ids) <= HI:
                cands.append((f"{eid}:{it.id}", ids, head_ids(spec, recv_spec, tok, p.thinking)))
    cands.sort(key=lambda c: len(c[1]))
    print(f"{len(cands)} candidates {len(cands[0][1])}..{len(cands[-1][1])} tokens", flush=True)
    step = (len(cands) - 1) / (N - 1)
    return [cands[round(i * step)] for i in range(N)]


def main() -> None:
    src_spec, recv_spec = load_model("gemma-4-e4b"), load_model("gemma-4-31b")
    tok = registry.load_tokenizer(recv_spec)
    docs = pick_docs(src_spec, recv_spec, tok)
    source = registry.load(src_spec, Placement(("cuda:0",)), speed=SpeedConfig())
    slot_map = SlotMap.load(Path(MAP))
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
    slot_map = slot_map.to(lambda m: source.layer_devices[m.inputs[0][0]], torch.bfloat16)
    chunk = 4096   # gemma-4-31b-b300 build_chunk
    recvs = {arm: registry.layout_only(recv_spec, arm) for arm in ("cpu", "cuda:0")}
    plugin = arch.for_kind(recvs["cpu"].kind)
    prods = {arm: PrefixProducer(r, out=OUT / arm.replace(":", ""), cap=1 << 62, chunk=chunk, plugin=plugin)
             for arm, r in recvs.items()}
    for p in prods.values():
        p.out.mkdir(parents=True, exist_ok=True)
    warm = MappedPrefix(key="warm", ids=docs[0][1][:6000], source=source, slot_map=slot_map, map_dtype="bf16",
                        head=docs[0][2])
    for arm, p in prods.items():   # warm up kernels / allocator both ways
        d = _Doc(key=f"warm-{arm}", reqs=[], prefix=warm)
        p.build(d)
        d.path.unlink()
    for key, ids, head in docs[3:]:
        for arm in ("cpu", "cuda:0", "cpu", "cuda:0"):
            r = recvs[arm]
            mp = MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype="bf16", head=head)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                cache = mp.build(r, chunk)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                rows = r.cache_rows(cache, mp.length)
            del cache
            t2 = time.perf_counter()
            path = OUT / "prof.safetensors"
            plugin.save(path, rows, extra={"prefix": key})
            t3 = time.perf_counter()
            path.unlink()
            del rows
            print(json.dumps({"doc": key, "tokens": len(ids), "arm": arm, "build": round(t1 - t0, 2),
                              "rows": round(t2 - t1, 2), "save": round(t3 - t2, 2)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
