"""GPU check of mid-decode refills under CUDA-graph decode (round-1 fixer, ``NCCL_GRAPH_MIXING_SUPPORT=0``). Not a
pytest module: run under ``torchrun`` (or plain ``python`` for TP1) on a GPU pod, under the GPU lock.

Loads ``--model`` (head-sharded under TP), then runs ``PaddedEngine.generate`` with a FIXED ``--slots`` (fewer than
``--rows``) on random prompts whose budgets differ per row (``--new`` minus ``7 * i mod 61`` tokens), so rows finish at
different steps and queued rows are refilled (eager prefill + all-reduces, ``tp.agree_min``) while CUDA graphs with
NCCL inside are replayed: the exact pattern NCCL forbids without graph mixing support unless the engine waits for the
outstanding graph (``kvt.dist.group._settle``). Greedy rows, then sampled rows (seeded). Rank 0 prints one JSON line:
the token sha of each run, the engine stats (graphs, steps, rows) and the wall time. Compare the sha across
``NCCL_GRAPH_MIXING_SUPPORT=0`` / ``1`` at one degree: equal means bitwise-equal tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from gpu_validate import _load  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--new", type=int, default=160)
    args = ap.parse_args()

    from kvt.config.load import load_globals
    from kvt.config.schema import Sampling
    from kvt.dist import tp
    from kvt.engine.padded import PaddedEngine
    from kvt.gen.base import GenRequest
    from kvt.pipeline.tensor_parallel import join

    join()
    _, a = _load(args.model, "bfloat16", False)
    g = torch.Generator().manual_seed(0)
    hi = min(len(a.tok), 100_000)
    prompts = [torch.randint(1000, hi, (args.prompt_len,), generator=g).tolist() for _ in range(args.rows)]

    def reqs(prefix: str, sampled: bool) -> list[GenRequest]:
        sp = Sampling(temperature=0.7, top_p=0.95, top_k=20) if sampled else None
        return [GenRequest(row_id=f"{prefix}{i}", prompt_ids=tuple(p), messages=None, thinking=False,
                           max_new=args.new - (7 * i) % 61, sampling=sp, seed=i, stop_ids=frozenset())
                for i, p in enumerate(prompts)]

    res: dict[str, object] = {"model": args.model, "tp": tp.world, "slots": args.slots, "rows": args.rows,
                              "mixing": os.environ.get("NCCL_GRAPH_MIXING_SUPPORT")}
    for name, sampled in (("warm", False), ("greedy", False), ("sampled", True)):
        out: dict[str, list[int]] = {}
        eng = PaddedEngine(a, loop=load_globals().loop, slots=args.slots, cuda_graphs=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng.generate(reqs(name, sampled), lambda r, o=out: o.__setitem__(r.row_id, list(r.ids)), done=frozenset())
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        rows = sorted((k[len(name):], v) for k, v in out.items())
        res[name] = {"sha": hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16], "wall_s": round(wall, 2),
                     "tokens": sum(len(v) for v in out.values()),
                     "stats": {k: eng.stats[k] for k in ("graphs", "steps", "rows") if k in eng.stats}}
    if tp.is_main:
        print("REFILL " + json.dumps(res), flush=True)
    tp.shutdown()


if __name__ == "__main__":
    main()
