"""A/B: served mapped-arm prefix build with the layout receiver on cpu (old) vs cuda:0 (new).

Run from a kvt checkout with scripts/env.sh sourced and CUDA_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import json
import logging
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
from kvt.gen.vllm import PrefixProducer, _Doc, host_rows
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
    logging.basicConfig(level=logging.WARNING)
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
    for arm, p in prods.items():   # warm up kernels / allocators both ways
        d = _Doc(key=f"warm-{arm}", reqs=[], prefix=warm)
        p.build(d)
        d.path.unlink()
    rows_out = []
    for i, (key, ids, head) in enumerate(docs):
        res = {"doc": key, "tokens": len(ids)}
        order = ("cpu", "cuda:0") if i % 2 == 0 else ("cuda:0", "cpu")
        files = {}
        for arm in order:
            r, p = recvs[arm], prods[arm]
            mp = MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype="bf16", head=head)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                cache = mp.build(r, chunk)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                views = r.cache_rows(cache, mp.length)
                rows = host_rows(views)
                t2 = time.perf_counter()
                if arm == "cuda:0":   # the old pageable copy of the same rows, for its GB/s only
                    nbytes = sum(x.numel() * x.element_size() for per in views.values() for x in per if x is not None)
                    t3 = time.perf_counter()
                    old = {k: [None if x is None else x.cpu() for x in per] for k, per in views.items()}
                    res["copy_old_gbps"] = round(nbytes / (time.perf_counter() - t3) / 1e9, 1)
                    res["copy_new_gbps"] = round(nbytes / (t2 - t1) / 1e9, 1)
                    del old
                del views
            del cache
            path = p.out / f"{i}.safetensors"
            t4 = time.perf_counter()
            plugin.save(path, rows, extra={"prefix": key})
            t5 = time.perf_counter()
            del rows
            tag = "old" if arm == "cpu" else "new"
            res[f"{tag}_build"], res[f"{tag}_copy"], res[f"{tag}_save"] = (round(t1 - t0, 2), round(t2 - t1, 2),
                                                                         round(t5 - t4, 2))
            res[f"{tag}_s"] = round(t2 - t0 + t5 - t4, 2)
            files[arm] = path
        diff, n = 0.0, 0
        with safe_open(str(files["cpu"]), "pt") as a, safe_open(str(files["cuda:0"]), "pt") as b:
            assert set(a.keys()) == set(b.keys()) and a.metadata() == b.metadata()
            for k in a.keys():
                x, y = a.get_tensor(k), b.get_tensor(k)
                assert x.shape == y.shape and x.dtype == y.dtype
                diff = max(diff, float((x.float() - y.float()).abs().max()))
                n += int((x != y).sum())
        res["max_abs_diff"], res["n_diff"] = diff, n
        res["file_gb"] = round(files["cpu"].stat().st_size / 1e9, 2)
        files["cuda:0"].unlink()
        if i < len(docs) - 1:
            files["cpu"].unlink()
        else:
            ref = files["cpu"]
        print(json.dumps(res), flush=True)
        rows_out.append(res)
    print("SUMMARY", json.dumps(rows_out), flush=True)

    # OOM fallback: a GPU too small for the longest prefix (source + map fit)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(29.5e9 / total, 0)
    gpu = registry.layout_only(recv_spec, "cuda:0")
    p = PrefixProducer(gpu, out=OUT / "oom", cap=1 << 62, chunk=chunk, plugin=plugin)
    p.out.mkdir(parents=True, exist_ok=True)
    key, ids, head = docs[-1]
    d = _Doc(key=key, reqs=[], prefix=MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map,
                                                   map_dtype="bf16", head=head))
    t0 = time.perf_counter()
    p.build(d)
    dt = time.perf_counter() - t0
    with safe_open(str(ref), "pt") as a, safe_open(str(d.path), "pt") as b:
        same = all(torch.equal(a.get_tensor(k), b.get_tensor(k)) for k in a.keys())
    print("OOM", json.dumps({"tokens": len(ids), "s": round(dt, 2), "receiver": str(p.receiver.input_device),
                             "identical_to_cpu_build": same, "after_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}),
          flush=True)
    d.path.unlink()
    ref.unlink()


if __name__ == "__main__":
    sys.exit(main())
