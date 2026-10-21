"""Golden capture (run in the OLD tree's venv, never next to the new kvt): the old ``kvt.reason.generate`` continuous
batcher on the tiny Qwen3 fixture in fp32, sampled (per-item streams) and greedy, with a stop id.

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/F-gen/capture_old_generate.py <tiny qwen3 dir> <out.json>

The tiny checkpoint is ``tests.fixtures.tiny_models.build("qwen3", root)`` (seeded, bit-reproducible); its tf5
config stores ``rope_parameters``, so the tf 4.57 config gets ``rope_theta`` explicitly.
"""

import json
import sys

import torch
from kvt.reason import GenJob, cache_len, generate, item_seed
from transformers import AutoConfig, AutoModelForCausalLM

path, out_path = sys.argv[1], sys.argv[2]
cfg = AutoConfig.from_pretrained(path)
cfg.rope_theta = 1_000_000.0
cfg.rope_scaling = None
model = AutoModelForCausalLM.from_pretrained(path, config=cfg, torch_dtype=torch.float32).eval()

g = torch.Generator().manual_seed(1234)
lens = [7, 15, 4, 11, 9]
prompts = [torch.randint(16, 97, (n,), generator=g).tolist() for n in lens]
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
BUDGET = 14


def start(p):
    with torch.no_grad():
        o = model(input_ids=torch.tensor([p]), use_cache=True)
    return o.logits[0, -1], o.past_key_values


def run(greedy: bool, stop: set[int], slots: int) -> dict:
    got = {}
    jobs = [GenJob(key=i, seed=item_seed(0, f"q{i}"), length=len(p), budget=BUDGET,
                   start=lambda p=p: start(p)) for i, p in enumerate(prompts)]
    generate(model, iter(jobs), slots=slots, cache_len=cache_len(max(lens), BUDGET), stop_ids=stop,
             on_done=lambda job, toks, fin: got.__setitem__(str(job.key), {"ids": list(toks), "finished": fin}),
             greedy=greedy, sampling=SAMPLING, stop_loops=False)
    return got


sampled = run(False, set(), 2)
stop_tok = sampled["1"]["ids"][5]
out = {"prompts": prompts, "sampling": SAMPLING, "budget": BUDGET, "seeds": [f"q{i}" for i in range(len(prompts))],
       "sampled": sampled, "greedy": run(True, set(), 3), "stop_tok": stop_tok,
       "sampled_stop": run(False, {stop_tok}, 2)}
with open(out_path, "w") as f:
    json.dump(out, f, indent=1)
print("ok", {k: v["ids"][:4] for k, v in sampled.items()})
