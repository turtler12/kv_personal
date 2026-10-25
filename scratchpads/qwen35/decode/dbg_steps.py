"""Debug: per-step top-20 logit diffs of teacher-forced decode-state steps vs HF's plain loop, row alone vs in a
batch of 4 (other rows active), on a README window of the 4B."""
import sys
import torch
from transformers import DynamicCache
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement
from huggingface_hub import hf_hub_download
from kvt import paths
from kvt.models import chat

name = sys.argv[1]
a = registry.load(registry.model_spec(name), Placement(("cuda:0",)), speed=SpeedConfig())
p = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision, local_files_only=True, cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
ids = torch.tensor(chat.raw_ids(a.spec, a.tok, open(p).read())[:2400])
row0, others = ids[:1200], [ids[1200:1900], ids[1900:2201], ids[2201:2400]]
N = 20
with torch.inference_mode():
    cache = DynamicCache(config=a.model.config)
    ref, toks = [], []
    x, at = row0[None], 0
    for i in range(N):
        lg = a.model(input_ids=x.cuda(), past_key_values=cache, position_ids=torch.arange(at, at + x.shape[1], device="cuda")[None], use_cache=True, logits_to_keep=1).logits[0, -1].float().cpu()
        ref.append(lg); toks.append(int(lg.argmax())); at += x.shape[1]; x = torch.tensor([[toks[-1]]])
    for w in (1, 4):
        ds = a.new_decode_state(w, 1300)
        if w == 1:   # hypothesis: the only step difference is the masked attention kernel
            run = ds._run
            ds._run = lambda ids, pos, mask: run(ids, pos, None)
        got = [ds.fill([0], [row0])[0].cpu()]
        if w > 1:
            ds.fill(list(range(1, w)), others[:w - 1])
        for i in range(1, N):
            feed = torch.tensor([toks[i - 1]] + [5] * (w - 1)).cuda()
            got.append(ds.step(feed, torch.ones(w, dtype=torch.bool))[0].cpu())
        d = [round(float((g - r)[r.topk(20).indices].abs().max()), 3) for g, r in zip(got, ref)]
        print("w", w, "top20 diff per step", d)
