"""Q35-S2RUN: why the answers pass runs ~280 tok/s: the engine's bucket plan for all 1380 rows and the eager decode
step time of the 4B hybrid state vs width (all rows active at ~4k tokens)."""
import time
import torch
from kvt.config.schema import SpeedConfig
from kvt.engine import padded
from kvt.fit import config_context, fit_inputs
from kvt.gen.answers import prompt_ids, flag_key
from kvt.gen.base import GenRequest
from kvt.models import registry
from kvt.models.base import Placement
from kvt.models.thinking import prompt_row_thinking

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k_s2"
ctx = config_context((PAIR,))
fi = fit_inputs(ctx, PAIR, MAP)
h = fi.answers
a = registry.load(fi.tgt, Placement(("cuda:0",)), speed=SpeedConfig())
reqs = []
for p in fi.pset.rows:
    flag = prompt_row_thinking(p.thinking, fi.tgt, ctx.backend(fi.pair.backends.answers), None)
    ids = prompt_ids(h, p, fi.tok, thinking=flag)
    reqs.append(GenRequest(row_id=p.id, prompt_ids=ids, messages=(), thinking=flag,
                           max_new=h.cap - len(h.tail_ids[flag_key(flag)]), sampling=h.sampling[flag_key(flag)],
                           seed=0, stop_ids=frozenset(h.stop_ids), strict_prompt_ids=True))
lens = sorted(len(r.prompt_ids) for r in reqs)
print("prompt lens: n", len(lens), "mean", sum(lens) / len(lens), "p50", lens[len(lens) // 2], "max", lens[-1])
bpt = a.cache.bytes_per_token()
budget = padded.kv_budget_bytes(a, lens[-1])
print("bytes_per_token", bpt, "budget GiB", budget / 2**30)
for b in padded.plan_buckets(reqs, bytes_per_token=bpt, budget_bytes=budget, slots=None):
    print("bucket capacity", b.capacity, "slots", b.slots, "reqs", len(b.reqs))
print("fill_limits", padded.fill_limits(a))
for w in (16, 32, 64, 128):
    try:
        st = a.new_decode_state(w, 5200)
    except torch.OutOfMemoryError as e:
        print("w", w, "OOM"); break
    st._len[:w] = 4096
    ids = torch.zeros(w, dtype=torch.long)
    act = torch.ones(w, dtype=torch.bool)
    for _ in range(3):
        st.step(ids, act)
        st._len[:w] = 4096
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        st.step(ids, act)
        st._len[:w] = 4096
    torch.cuda.synchronize(); dt = (time.time() - t) / 10
    print(f"w {w}: step {dt*1000:.1f} ms -> {w/dt:.0f} tok/s; mem {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    del st; torch.cuda.empty_cache()
