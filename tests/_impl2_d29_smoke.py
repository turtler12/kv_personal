"""D29 smoke on the real pins (scratch KVT_HOT with the pod's data pins linked read-only): each pair's answered items."""
import sys
import time

from kvt.config import load
from kvt.pipeline.dag import PlanContext
from kvt.pipeline.steps import pair_items_of

pair_name = sys.argv[1]
evals = sys.argv[2:]
ctx = PlanContext(pipeline=None, path=None, pairs={pair_name: load.load_pair(pair_name)},  # type: ignore[arg-type]
                  models=load.load_models(), evals=load.load_evals(), endpoints=load.load_endpoints(),
                  prompts=load.load_prompt_sets(), rules=load.load_globals())
for eid in evals:
    spec = ctx.evals.evals[eid]
    t = time.time()
    full, k = pair_items_of(ctx, spec, pair_name, 500)
    screen, k2 = pair_items_of(ctx, spec, pair_name, 100)
    assert screen == full[:len(screen)]
    print(f"{eid}: full n={len(full)} k={k}; screen n={len(screen)} k={k2}; {time.time() - t:.0f}s", flush=True)
