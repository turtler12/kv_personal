"""Kernel profile of one captured decode step (8B, bf16): ``python tests/perf_eq/gen-eval_r3_profile.py [width]``.
Prints the GPU time per kernel name over 20 replays of the engine's CUDA graph (step + draw) at ``width`` live slots
with 1000-token rows."""

import sys

import torch
from torch.profiler import ProfilerActivity, profile

from kvt.config.load import load_models
from kvt.config.schema import SpeedConfig
from kvt.engine.padded import _SlotDraws
from kvt.gen.base import GenRequest
from kvt.models import registry
from kvt.models.base import Placement

w = int(sys.argv[1]) if len(sys.argv) > 1 else 1
a = registry.load(load_models()["qwen3-8b"], Placement(("cuda:0",)), speed=SpeedConfig())
dev = torch.device("cuda:0")
ds = a.new_decode_state(w, 4096, pool_pages=w * 40)
g = torch.Generator().manual_seed(0)
reqs = [GenRequest(row_id=f"r{i}", prompt_ids=tuple(torch.randint(1000, 90000, (1000,), generator=g).tolist()),
                   messages=None, thinking=False, max_new=512, sampling=None, seed=i, stop_ids=frozenset())
        for i in range(w)]
for i in range(w):
    ds.reserve(i, 1600)
logits = torch.cat([ds.fill([i], [torch.tensor(r.prompt_ids)]) for i, r in enumerate(reqs)])
draws = _SlotDraws(reqs, w, dev)
draws.draw(logits, draws.load(list(range(w)), reqs))
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    ds.step(torch.zeros(w, dtype=torch.long, device=dev), torch.zeros(w, dtype=torch.bool, device=dev))
torch.cuda.current_stream().wait_stream(side)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    draws.draw(ds.step(draws.feed, draws.active), slice(None))
for _ in range(5):
    graph.replay()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=90))
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
ev0.record()
for _ in range(50):
    graph.replay()
ev1.record()
torch.cuda.synchronize()
print(f"width {w}: {ev0.elapsed_time(ev1) / 50:.3f} ms per replayed step")
