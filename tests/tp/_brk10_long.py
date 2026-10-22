"""Round-10 breaker: long context under TP (not a pytest module). For each ``--ctx`` length: the real stage-1 path
(``kvt.perf.Perf.stage1``: capture_moments over 1 doc + 1 select doc of that length, reldepth_ridge fit), then a
mapped greedy decode through ``PaddedEngine`` (a ``MappedPrefix`` of an ``L``-token prompt + 16-token tail, 24 new
tokens). Every rank prints one JSON line (tokens, moments sha, peaks) so ranks can be compared to each other and to a
layer-split world-1 run (plain ``python``).

    torchrun --standalone --nproc-per-node 4 tests/tp/_brk10_long.py --ctx 65536 131072
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from perf_stage1 import moments_sha  # noqa: E402


def main() -> None:
    from kvt import perf as kperf
    from kvt.config.load import load_globals, load_pair
    from kvt.dist import tp
    from kvt.engine.padded import PaddedEngine
    from kvt.evals.arms import MappedPrefix
    from kvt.gen.base import GenRequest
    from kvt.pipeline.tensor_parallel import join
    from kvt.stats import slot_cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="ministral-3b__mistral-128b")
    ap.add_argument("--map", default="sup1k")
    ap.add_argument("--steps", nargs="+", default=["dec:65536", "dec:131072", "s1:65536", "s1:131072"],
                    help="dec:L = mapped decode of an L-token prefix (map fitted at 2048 if none yet); s1:L = stage 1")
    args = ap.parse_args()
    join()
    if os.environ.get("FIX10_WHOLE") == "1":   # fixer r10 A/B: whole moment products (the code before the blocks)
        import kvt.stats.capture as kcap

        kcap.product_columns = lambda *a, **k: None
    pf = kperf.Perf(load_pair(args.pair, maps=(args.map,)), args.map, 2, None, log=print if tp.is_main else
                    lambda s: None)
    tag = f"r{tp.rank}/w{tp.world}"
    print(f"BRK {tag} loaded load_s={pf.load_s} alloc_gib={torch.cuda.memory_allocated() / 2**30:.1f} "
          f"tgt_tp={getattr(pf.tgt, 'tp', None) is not None} src_tp={getattr(pf.src, 'tp', None) is not None}",
          flush=True)
    for step in args.steps:
        kind, L = step.split(":")[0], int(step.split(":")[1])
        res: dict[str, object] = {"tag": tag, "step": step}
        try:
            import shutil

            if tp.is_main:
                shutil.rmtree(slot_cache.root(), ignore_errors=True)
            tp.agree_min(0)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if kind == "cap":                       # stage-1 capture only (fixer r10: moments sha + peak)
                _ctx, _out, mom, _rel = pf._stage1_context(1, L)
                m = mom()
                res["moments_sha"] = moments_sha(m)
                res["capture_s"] = round(time.perf_counter() - t0, 1)
                res["capture_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                del _ctx, _out, mom, _rel, m
                from kvt.stats.capture import free_device_memory

                free_device_memory()
            elif kind == "s1" or pf.base is None:
                ctx, out, mom, _rel = pf._stage1_context(1, L if kind == "s1" else 2048)
                m = mom()
                res["moments_sha"] = moments_sha(m)
                res["s1_peak_capture_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                from kvt.methods.base import stage1_plugin

                pf.base, _ = stage1_plugin(pf.method.stage1.kind)().fit(pf.method.stage1, ctx)
                res["stage1"] = out
                res["stage1_s"] = round(time.perf_counter() - t0, 1)
                res["stage1_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                res["map_digest"] = pf.base.digest()
                del ctx, mom, m, _rel               # _rel's closure holds the moments (GPU fp64)
                from kvt.stats.capture import free_device_memory

                free_device_memory()
                res["alloc_after_s1_gib"] = round(torch.cuda.memory_allocated() / 2**30, 1)
            if kind == "dec":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                res["alloc_before_dec_gib"] = round(torch.cuda.memory_allocated() / 2**30, 1)
                g = torch.Generator().manual_seed(L)
                hi = min(len(pf.tok), 100_000)
                ids = tuple(int(i) for i in torch.randint(1000, hi, (L + 16,), generator=g))
                pre = MappedPrefix(key=f"p{L}", ids=ids[:L], source=pf.src, slot_map=pf.base, map_dtype="bf16")
                req = GenRequest(row_id="m", prompt_ids=ids, messages=None, thinking=False, max_new=24,
                                 sampling=None, seed=0, stop_ids=frozenset(), prefix=pre)
                got: dict[str, list[int]] = {}
                eng = PaddedEngine(pf.tgt, loop=load_globals().loop, slots="auto")
                t0 = time.perf_counter()
                with torch.inference_mode():
                    eng.generate([req], lambda r, got=got: got.__setitem__(r.row_id, list(r.ids)), done=frozenset())
                torch.cuda.synchronize()
                res["decode_s"] = round(time.perf_counter() - t0, 1)
                res["tokens"] = got.get("m")
                res["tok_sha"] = hashlib.sha256(str(got.get("m")).encode()).hexdigest()[:12]
                res["engine_stats"] = dict(eng.stats)
                res["decode_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                del eng
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            res["tb"] = traceback.format_exc()[-2500:]
            print("BRK " + json.dumps(res, default=str), flush=True)
            raise                                   # one rank's error ends the launch (torchrun stops the others)
        print("BRK " + json.dumps(res, default=str), flush=True)
        torch.cuda.empty_cache()
    tp.shutdown()


if __name__ == "__main__":
    main()
