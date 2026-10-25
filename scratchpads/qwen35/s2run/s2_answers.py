"""Q35-S2RUN step 1: the receiver's (Qwen3.5-4B) answer set to the generic-selfstudy-v1 prompts for map sup1k_s2 of
qwen3.5-0.8b__qwen3.5-4b, cap 1024, through kvt's answers path (kvt.fit.answer_set -> kvt.gen.answers.ensure_answers
on a LocalGenerator = the PaddedEngine over the hybrid Qwen35DecodeState), exactly what the pipeline's answers step
runs. ``--rows N`` = the first N prompt rows (prompt_order seed indices: a later larger run extends the same set).
Prints KEYS / ANSWERS_DONE lines with wall time and tokens/s."""
import argparse, json, time

import torch

from kvt.config.schema import SpeedConfig
from kvt.fit import config_context, fit_inputs
from kvt.gen.answers import ensure_answers, extend_seed_index, read_answers, read_index_map
from kvt.gen.local import LocalGenerator
from kvt.models import registry
from kvt.models.base import Placement

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k_s2"
ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=0, help="first N prompt rows (0 = n_train + n_heldout)")
ap.add_argument("--slots", default="", help="SpeedConfig.ring_slots override (int); default = pair speed")
a = ap.parse_args()

ctx = config_context((PAIR,))
fi = fit_inputs(ctx, PAIR, MAP)
d = fi.method.stage2.data
n = a.rows or d.n_train + d.n_heldout
header, pset = fi.answers, fi.pset
print("KEYS " + json.dumps({"stage1_key": fi.stage1_key, "run_key": fi.run_key, "answers_key": header.answers_key,
                            "prompt_rows": len(pset.rows), "rows": n, "cap": header.cap,
                            "sampling": {k: vars(v) for k, v in header.sampling.items()},
                            "thinking_rule": header.thinking_rule, "tail_ids": header.tail_ids,
                            "stop_ids": header.stop_ids}, default=str), flush=True)
rows = pset.rows[:n]
before = read_answers(header)
speed = SpeedConfig().over(fi.pair.speed)
if a.slots:
    from dataclasses import replace
    speed = replace(speed, ring_slots=int(a.slots))
recv = fi.tgt
adapter = registry.load(recv, Placement(("cuda:0",)), speed=speed)
gen = LocalGenerator.from_adapter(adapter, speed=speed, loop=ctx.rules.loop)
index = extend_seed_index(read_index_map(header), [r.id for r in rows])
t0 = time.time()
try:
    ensure_answers(header, rows, index, receiver=recv, generator=gen, tok=fi.tok, reask=ctx.rules.reask)
finally:
    gen.close()
wall = time.time() - t0
after = read_answers(header)
new = [r for k, r in after.items() if k not in before]
gen_tok = sum(r.gen_tokens for r in new)
prompt_tok = sum(r.prompt_tokens or 0 for r in new)
fin = {}
for r in new:
    fin[r.finish] = fin.get(r.finish, 0) + 1
print("ANSWERS_DONE " + json.dumps({"new_rows": len(new), "total_rows": len(after), "wall_s": round(wall, 1),
                                    "gen_tokens": gen_tok, "prompt_tokens": prompt_tok,
                                    "gen_tok_per_s": round(gen_tok / max(wall, 1e-9), 1),
                                    "finish": fin, "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                                    "dir": str(__import__("kvt.gen.answers", fromlist=["answers_dir"]).answers_dir(header))}),
      flush=True)
