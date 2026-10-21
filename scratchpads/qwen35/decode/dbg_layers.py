"""Debug: per-layer outputs of a native prefill vs Qwen35DecodeState.fill (fresh row) on a real model."""
import sys
import torch
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement

name = sys.argv[1]
a = registry.load(registry.model_spec(name), Placement(("cuda:0",)), speed=SpeedConfig())
import importlib.util
print("fla", importlib.util.find_spec("fla") is not None, "causal_conv1d", importlib.util.find_spec("causal_conv1d") is not None)
n = int(sys.argv[2])
if sys.argv[3] == "readme":
    from huggingface_hub import hf_hub_download
    from kvt import paths
    from kvt.models import chat
    p = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision, local_files_only=True, cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
    ids = torch.tensor(chat.raw_ids(a.spec, a.tok, open(p).read())[int(sys.argv[4]):int(sys.argv[4]) + n])
else:
    ids = torch.randint(1000, 50000, (n,), generator=torch.Generator().manual_seed(0))
outs = {}
def hook(i, tag):
    def h(m, args, out):
        outs.setdefault(tag, {})[i] = (out[0] if isinstance(out, tuple) else out).float().cpu()
    return h
mods = a.decoder_layers()
for tag in ("ref", "ds"):
    hs = [m.register_forward_hook(hook(i, tag)) for i, m in enumerate(mods)]
    hs += [m.linear_attn.register_forward_hook(hook(100 + i, tag)) for i, m in enumerate(mods) if hasattr(m, "linear_attn")]
    hs += [m.self_attn.register_forward_hook(hook(200 + i, tag)) for i, m in enumerate(mods) if hasattr(m, "self_attn")]
    with torch.inference_mode():
        if tag == "ref":
            lg = a.prefill(ids[None].cuda()).logits[0, -1].float().cpu()
        else:
            ds = a.new_decode_state(2, n + 8)
            lg = ds.fill([1], [ids])[0].cpu()
    for h in hs:
        h.remove()
    outs[tag]["logits"] = lg
for k in sorted(outs["ref"], key=lambda k: (str(type(k)), k)):
    r, d = outs["ref"][k], outs["ds"][k]
    print(k, tuple(r.shape), tuple(d.shape), float((r - d).abs().max()), float(r.abs().max()))
