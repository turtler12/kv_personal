"""GLM-5.3 decode: absorbed-MLA (kvt/glm5_absorb.py) vs transformers' expand_kv path (1018).

    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 python tools/glm5_decode_bench.py [--rows 2] [--new 128] [--batch 16] [--ctx 6000]

1. equality: the first ``--rows`` ZebraLogic prompts (GLM5 High markup), greedy, ``--new`` tokens with
   KVT_GLM5_ABSORB=0 then 1 (kvt.glm5.generate): identical tokens per row? first divergence position;
2. throughput: ``--batch`` rows of a ~``--ctx``-token prompt (ZebraLogic contexts concatenated), ``--steps`` greedy
   steps per row, both paths: ms/step, tok/s, peak GiB per GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--batch", type=int, nargs="+", default=[16])
    ap.add_argument("--ctx", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import torch

    from glm5_smoke import _peaks, _reset_peaks, _zebra_items
    from kvt import arm as arm_mod
    from kvt.chat import GLM5
    from kvt.reason import GenJob, ReasonItem, build_ids, generate
    from kvt.registry import load_model

    b = load_model("glm5.3", device="cuda:0")
    model, tok = b.model, b.tokenizer
    stop = GLM5.stop_ids(tok)
    items = _zebra_items(12)

    def start(p):
        r = arm_mod.run_native(model, torch.tensor([p]))
        return r.logits[0], r.cache

    def gen(prompts, budget, slots, stop_ids):
        got: dict = {}
        jobs = [GenJob(key=i, seed=i, length=len(p), budget=budget, start=lambda p=p: start(p))
                for i, p in enumerate(prompts)]
        st = generate(model, jobs, slots=slots, cache_len=0, stop_ids=stop_ids, greedy=True,
                      on_done=lambda job, g, _f: got.__setitem__(job.key, list(g)))
        return got, st

    out: dict = {}
    prompts = [build_ids(tok, it, thinking=True, chat=GLM5)[0] for it in items[: a.rows]]
    res = {}
    for flag in ("0", "1", "0"):  # expand, absorbed, expand again (the expand path's own run-to-run repeatability)
        os.environ["KVT_GLM5_ABSORB"] = flag
        got, st = gen(prompts, a.new, len(prompts), stop)
        res.setdefault(flag, []).append(got)
    eq = {}
    for i in range(len(prompts)):
        x, y, z = res["0"][0][i], res["1"][0][i], res["0"][1][i]
        div = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
        eq[str(i)] = {"equal": x == y, "first_divergence": div, "tokens": len(x), "expand_repeatable": x == z,
                      "expand_head": tok.decode(x[:40]), "absorbed_head": tok.decode(y[:40])}
    out["equality"] = eq
    print(f"[decode-bench] equality {json.dumps(eq)[:800]}", flush=True)

    ctx = ""
    k = 1
    while len(tok.encode(ctx, add_special_tokens=False)) < a.ctx and k < len(items):
        ctx += items[k].context.strip() + "\n\n"
        k += 1
    long_ids = build_ids(tok, ReasonItem(id="x", context=ctx, question=items[0].question, answer=None),
                         thinking=True, chat=GLM5)[0]
    tp = {}
    for bs in a.batch:
        for flag in ("1", "0"):
            os.environ["KVT_GLM5_ABSORB"] = flag
            _reset_peaks()
            try:
                _got, st = gen([long_ids] * bs, a.steps, bs, set())
                dec = st["wall_s"] - st["prefill_s"]
                tp[f"b{bs}_{'absorbed' if flag == '1' else 'expand'}"] = {
                    "ms_per_step": round(1000 * dec / max(st["steps"], 1), 1),
                    "tok_per_s": round(st["live_row_steps"] / max(dec, 1e-9), 1), "peak_gib": _peaks()}
            except torch.OutOfMemoryError as e:
                tp[f"b{bs}_{'absorbed' if flag == '1' else 'expand'}"] = {"oom": str(e)[:120]}
            torch.cuda.empty_cache()
            print(f"[decode-bench] {tp}", flush=True)
    out["throughput"] = {"prompt_tokens": len(long_ids), "steps": a.steps, **tp}
    print(json.dumps(out), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
