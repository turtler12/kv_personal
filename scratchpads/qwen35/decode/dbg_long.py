"""Long-decode check: free-running greedy through the decode state for STEPS tokens (2 rows of different lengths +
an idle slot), then ONE HF forward over each whole sequence: per position, does HF's argmax equal the state's token,
and how far apart are the logits (top-20 of HF's) - by 512-step window."""
import json
import sys

import torch
from transformers import DynamicCache

from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement

name, steps = sys.argv[1], int(sys.argv[2])
a = registry.load(registry.model_spec(name), Placement(("cuda:0",)), speed=SpeedConfig())
g = torch.Generator().manual_seed(0)
text = "Solve the following logic puzzle step by step. There are five houses in a row, each painted a different color."
base = a.tok(text)["input_ids"]
prompts = [torch.tensor(base * 20), torch.tensor(base * 7)]
with torch.inference_mode():
    ds = a.new_decode_state(3, max(len(p) for p in prompts) + steps + 8)
    first = ds.fill([0, 2], prompts)
    toks = [[int(x.argmax())] for x in first]
    logits = [[x.float().cpu()] for x in first]
    active = torch.tensor([True, False, True])
    for _ in range(steps - 1):
        out = ds.step(torch.tensor([toks[0][-1], 0, toks[1][-1]], device="cuda"), active)
        for j, s in enumerate((0, 2)):
            toks[j].append(int(out[s].argmax()))
            logits[j].append(out[s].float().cpu())
    res = {"model": name, "steps": steps}
    for j, p in enumerate(prompts):
        seq = torch.cat([p, torch.tensor(toks[j][:-1])])[None].cuda()
        ref = a.model(input_ids=seq, past_key_values=DynamicCache(config=a.model.config), use_cache=True,
                      logits_to_keep=steps).logits[0].float().cpu()                  # [steps, V]
        win = []
        for w in range(0, steps, 512):
            r, s_ = ref[w:w + 512], torch.stack(logits[j][w:w + 512])
            top = r.topk(20, dim=-1).indices
            agree = (r.argmax(-1) == s_.argmax(-1)).float().mean().item()
            diff = (r.gather(1, top) - s_.gather(1, top)).abs().max().item()
            win.append({"from": w, "argmax_agree": round(agree, 4), "top20_maxabs": round(diff, 3)})
        res[f"row{j}_len{len(p)}"] = win
        res[f"row{j}_tail"] = a.tok.decode(toks[j][-60:])
    print("LONG " + json.dumps(res))
