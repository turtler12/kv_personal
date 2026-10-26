"""vLLM decode-speed spike (no connector): load GLM-5.3 with the fixed engine settings of ``decode.py``, then time pure
decode steps (every request past its prefill) at a long and a short shape on random-token prompts.
``python kvt_vllm/gates/spike.py --model <snapshot> --tp 4 --out spike.json``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kvt_vllm.decode import ENGINE_KW  # noqa: E402


def bench(engine, n: int, ctx: int, steps: int, tag: str) -> dict:
    import random

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    rng = random.Random(n * 7919 + ctx)
    sp = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=steps + 400, ignore_eos=True, seed=0)
    ids = [f"{tag}-{i}" for i in range(n)]
    t0 = time.perf_counter()
    for rid in ids:
        engine.add_request(rid, TokensPrompt(prompt_token_ids=[rng.randrange(1000, 150000) for _ in range(ctx)]), sp)
    got = {rid: 0 for rid in ids}
    done = set()

    def step() -> None:
        for o in engine.step():
            got[o.request_id] = len(o.outputs[0].token_ids)
            if o.finished:
                done.add(o.request_id)

    while min(got.values()) < 2:
        step()
    t_prefill = time.perf_counter() - t0
    base = sum(got.values())
    t1 = time.perf_counter()
    k = 0
    while k < steps and not done:
        step()
        k += 1
    dt = time.perf_counter() - t1
    toks = sum(got.values()) - base
    for rid in ids:
        engine.abort_request([rid])
    while engine.has_unfinished_requests():
        engine.step()
    r = dict(shape=tag, n=n, ctx=ctx, prefill_s=round(t_prefill, 1), steps=k, decode_s=round(dt, 2),
             ms_per_step=round(1000 * dt / max(k, 1), 1), tok_s=round(toks / dt, 1),
             tok_per_step=round(toks / max(k, 1), 2))
    print("SPIKE", json.dumps(r), flush=True)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=204800)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--long", default="4x180000", help="NxCTX shapes, comma separated")
    ap.add_argument("--short", default="32x8000,64x8000")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM

    t0 = time.perf_counter()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              seed=0, max_num_seqs=64, disable_log_stats=False, **ENGINE_KW)
    load = time.perf_counter() - t0
    cc = llm.llm_engine.vllm_config.cache_config
    cap = (cc.num_gpu_blocks or 0) * cc.block_size
    res = dict(load_s=round(load, 1), kv_tokens=cap, block_size=cc.block_size, cache_dtype=str(cc.cache_dtype), runs=[])
    print("SPIKE", json.dumps(res), flush=True)
    a.out.write_text(json.dumps(res, indent=1))
    for shape in [s for s in (a.long + "," + a.short).split(",") if s]:
        n, ctx = (int(x) for x in shape.split("x"))
        if cap and n * (ctx + a.steps + 400) > cap:
            n = max(1, cap // (ctx + a.steps + 400))
            print(f"SPIKE capacity: {shape} -> n={n}", flush=True)
        res["runs"].append(bench(llm.llm_engine, n, ctx, a.steps, f"{n}x{ctx}"))
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
