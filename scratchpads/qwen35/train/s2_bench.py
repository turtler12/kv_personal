"""Stage-2 step cost for the real pair Qwen3.5-0.8B -> 4B (one GPU): per example of prefix p + continuation 1024, the
teacher forward (no grad, memoised in a run), the training forward + backward (kl term, rank-16 lowrank adapter on a
random type-matched map) and the held-out forward (no grad), with the gated delta rule kernels "auto" (fla + tilelang
where its backward works) and "reference" (torch). Prints one ``Q35-S2BENCH {json}`` line per (mode, p, recompute).

    PYTHONPATH=/root/tl-site:$PYTHONPATH python scratchpads/qwen35/train/s2_bench.py [p ...]
"""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.schema import LowRankAdapter, SpeedConfig
from kvt.data.base import Example
from kvt.maps.trainable import TrainableMap
from kvt.models import gated_delta, registry
from kvt.models.base import Placement
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.models_qwen35.test_qwen35_train import type_matched_map
from tests.stage2.conftest import loss_cfg

CONT = 1024
dev = "cuda:0"
lengths = [int(x) for x in sys.argv[1:]] or [1024, 4096, 8192]
src = registry.load(registry.model_spec("qwen3.5-0.8b"), Placement((dev,)), speed=SpeedConfig())
tgt = registry.load(registry.model_spec("qwen3.5-4b"), Placement((dev,)), train=True, speed=SpeedConfig())
base = type_matched_map(src, tgt, scale=0.3)
cfg = loss_cfg()
adapter = LowRankAdapter(rank=16, init_std=0.02, alpha=None, train_means=False)
g = torch.Generator().manual_seed(0)


def sync_time(f):  # noqa: ANN001, ANN201
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


for mode in ("auto", "reference"):
    for p in lengths:
        ids = torch.randint(1000, 200000, (p + CONT,), generator=g).tolist()
        ex = Example(id=f"b{p}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group="b")
        for recompute in (False, True):
            torch.manual_seed(0)
            tm = TrainableMap(base, adapter, [s.name for s in tgt.cache.slots if s.trainable], device=dev)
            obj = PairObjective(src, tgt, TeacherCache(gpu_gb=8, host_gb=0, disk_dir=None, device=dev),
                                teacher_topk=teacher_topk(cfg), speed=Stage2Speed(recompute=recompute,
                                                                                  src_cache_bytes=0),
                                device=dev, memo_train=True)
            rec: dict[str, object] = {"mode": mode, "prefix": p, "cont": CONT, "recompute": recompute}
            try:
                with gated_delta.kernel(mode):
                    _, rec["teacher_s"] = sync_time(lambda: obj.teacher_hidden(ex, heldout=False))
                    for rep in range(2):        # first: kernel compile / autotune
                        torch.cuda.reset_peak_memory_stats()
                        loss, dt = sync_time(lambda: obj.loss(ex, tm, cfg))
                        _, bt = sync_time(lambda: loss.backward())
                        rec[f"fwd_s{rep}"], rec[f"bwd_s{rep}"] = round(dt, 3), round(bt, 3)
                    rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
                    rec["loss"] = float(loss)
                    with torch.no_grad():
                        _, rec["heldout_s"] = sync_time(lambda: obj.heldout_kls([ex], tm))
            except torch.OutOfMemoryError as e:
                rec["oom"] = str(e)[:120]
            del obj, tm
            torch.cuda.empty_cache()
            print("Q35-S2BENCH " + json.dumps(rec), flush=True)
