"""Review GPU check (GPU 0, GLM-4.7-Flash): engine graphs on vs off with tiny window grains (many window changes),
refills mid-bucket (more rows than slots, mixed budgets), greedy + sampled rows; then graph-pool growth over windows."""
import json
import sys
import time

import torch

sys.path.insert(0, "tests/tp")
from gpu_validate import _engine_run, _load  # noqa: E402
from mla_graph_smoke import text_ids  # noqa: E402

from kvt.config.schema import Sampling  # noqa: E402
from kvt.gen.base import GenRequest  # noqa: E402
from kvt.models import mla_dsa  # noqa: E402


def emit(**r):
    print(json.dumps(r), flush=True)


def reqs(a, tag):
    lens = [300, 1500, 700, 1100, 450, 900, 1300, 600, 800, 1000]
    news = [150, 40, 120, 90, 160, 60, 110, 70, 130, 100]
    samp = Sampling(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.5)
    out = []
    for i, (n, m) in enumerate(zip(lens, news)):
        out.append(GenRequest(row_id=f"{tag}{i}", prompt_ids=tuple(text_ids(a, n, 311 * i)), messages=None,
                              thinking=False, max_new=m, sampling=samp if i % 2 else None, seed=i,
                              stop_ids=frozenset()))
    return out


def main():
    _spec, a = _load("glm4.7-flash")
    mla_dsa.WINDOW_MIN, mla_dsa.WINDOW_STEPS = 16, 512
    res = {}
    for slots in (4,):
        for graphs in (False, True):
            from kvt.config.load import load_globals
            from kvt.engine.padded import PaddedEngine
            out = {}
            eng = PaddedEngine(a, loop=load_globals().loop, slots=slots, cuda_graphs=graphs)
            t0 = time.perf_counter()
            eng.generate(reqs(a, "r"), lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
            torch.cuda.synchronize()
            res[graphs] = out
            emit(event="engine", slots=slots, graphs_on=graphs, s=round(time.perf_counter() - t0, 1),
                 stats=dict(eng.stats))
        same = [k for k in res[False] if res[False][k] == res[True][k]]
        diff = {k: next(i for i, (x, y) in enumerate(zip(res[False][k], res[True][k])) if x != y)
                for k in res[False] if k not in same}
        emit(event="engine_eq", rows=len(res[False]), identical=len(same), first_diff=diff,
             lens_equal=all(len(res[False][k]) == len(res[True][k]) for k in res[False]))
    # graph pool growth: 8 slots x 64k capacity, one graph per window (production grain), lengths raised per window
    mla_dsa.WINDOW_MIN, mla_dsa.WINDOW_STEPS = 256, 32
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    n, cap = 8, 65536
    ds = a.new_decode_state(n, cap)
    dev = a.input_device
    feed = torch.zeros(n, dtype=torch.long, device=dev)
    act = torch.ones(n, dtype=torch.bool, device=dev)
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    base = torch.cuda.memory_reserved(dev)
    g0 = mla_dsa.window_grain(cap)
    from kvt.models import fuse
    for L in range(g0 - 8, cap - 8, g0):
        ds._set_len(list(range(n)), [L] * n)
        for s in range(n):
            ds.reserve(s, L + 1)
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side), torch.no_grad():
            ds.step(torch.zeros_like(feed), torch.zeros_like(act))
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize()
        pre = torch.cuda.memory_reserved(dev)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=pool):
            lg = ds.step(feed, act)
            feed.copy_(lg.argmax(-1))
        torch.cuda.synchronize()
        graphs.append(g)
        emit(event="pool", window=ds.mode, reserved_gib=round(torch.cuda.memory_reserved(dev) / 2**30, 2),
             capture_delta_gib=round((torch.cuda.memory_reserved(dev) - pre) / 2**30, 3),
             since_first_gib=round((torch.cuda.memory_reserved(dev) - base) / 2**30, 2),
             peak_alloc_gib=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2))
    with fuse.eager():
        pass


if __name__ == "__main__":
    main()
