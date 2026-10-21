"""kl_distill end to end on the real pair 0.8B -> 4B: 8 train / 4 held-out random-token examples (prefix 1k-8k,
continuation 1024), rank-16 adapter on a random type-matched map, eff_batch 4, 6 steps, held-out every 2. Prints the
log lines and the record (one ``Q35-S2SMOKE`` line)."""
import json, tempfile, time
from dataclasses import replace
from pathlib import Path
import torch
from kvt.config.schema import LowRankAdapter, SpeedConfig
from kvt.data.base import Example
from kvt.methods.kl_distill import KLDistill
from kvt.models import registry
from kvt.models.base import Placement
from tests.models_qwen35.test_qwen35_train import type_matched_map
from tests.stage2.conftest import distill_cfg, make_ctx

dev = "cuda:0"
src = registry.load(registry.model_spec("qwen3.5-0.8b"), Placement((dev,)), speed=SpeedConfig())
tgt = registry.load(registry.model_spec("qwen3.5-4b"), Placement((dev,)), train=True, speed=SpeedConfig())
g = torch.Generator().manual_seed(0)
def ex(i, p, tag):
    ids = torch.randint(1000, 200000, (p + 1024,), generator=g).tolist()
    return Example(id=f"{tag}{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group=f"{tag}{i}")
train = [ex(i, p, "t") for i, p in enumerate((1024, 8192, 3000, 6000, 500, 7500, 2000, 4096))]
held = [ex(i, p, "h") for i, p in enumerate((2048, 8192, 700, 5000))]
root = Path(tempfile.mkdtemp())
ctx = make_ctx(src, tgt, train, held, root=root, speed=SpeedConfig())
cfg = distill_cfg(steps=6, eff_batch=4, rule="early_stop", eval_every=2, patience=3, lr=3e-4)
cfg = replace(cfg, data=replace(cfg.data, prompt_cap=8192, context_len=9216, answers_cap=1024), cont=replace(cfg.cont, length=1024), adapter=LowRankAdapter(rank=16, init_std=0.02, alpha=None, train_means=False))
t0 = time.time()
out, rec = KLDistill().train(cfg, type_matched_map(src, tgt, scale=0.3), ctx)
for line in ctx.log.lines:
    print(line)
print("Q35-S2SMOKE " + json.dumps({"wall_s": round(time.time() - t0, 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                                   **{k: rec[k] for k in ("curve", "best_step", "best_kl", "stopped_at", "speed")}}))
