"""Debug: which path is right? last-token logits of a README window: adapter.prefill (sdpa_first), plain HF forward,
the decode state's fill (with / without sdpa_first), each vs an fp32 copy of the model."""
import copy
import sys
import torch
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement, sdpa_first

name, n, off = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
a = registry.load(registry.model_spec(name), Placement(("cuda:0",)), speed=SpeedConfig())
from huggingface_hub import hf_hub_download
from kvt import paths
from kvt.models import chat
p = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision, local_files_only=True, cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
ids = torch.tensor(chat.raw_ids(a.spec, a.tok, open(p).read())[off:off + n])[None].cuda()
out = {}
with torch.inference_mode():
    out["adapter.prefill"] = a.prefill(ids).logits[0, -1].float()
    from transformers import DynamicCache
    out["hf_plain"] = a.model(input_ids=ids, past_key_values=DynamicCache(config=a.model.config), use_cache=True).logits[0, -1].float()
    out["hf_nocache"] = a.model(input_ids=ids, use_cache=False).logits[0, -1].float()
    for tag, ctx in (("ds.fill", None), ("ds.fill_sdpafirst", sdpa_first)):
        ds = a.new_decode_state(1, n + 8)
        if ctx is None:
            out[tag] = ds.fill([0], [ids[0]])[0]
        else:
            with ctx():
                out[tag] = ds.fill([0], [ids[0]])[0]
        del ds
    m32 = copy.deepcopy(a.model).float()
    out["fp32_hf"] = m32(input_ids=ids, use_cache=False).logits[0, -1].float()
ref = out["fp32_hf"]
for k, v in out.items():
    print(f"{k:22s} maxabs_vs_fp32={float((v - ref).abs().max()):.4f} argmax={int(v.argmax())} top2gap={float(v.topk(2).values.diff().abs()):.3f}")
