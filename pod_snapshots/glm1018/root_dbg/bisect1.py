import os, sys, time, traceback
sys.path.insert(0, "/opt/kv_cache"); sys.path.insert(0, "/opt/kv_cache/tools")
import torch
from kvt.registry import load_model
from kvt.chat import GLM5
from kvt.reason import build_ids
from kvt.glm5 import prefill
import glm5_smoke as S
T = int(os.environ.get("BISECT_T", "8192")); C = int(os.environ.get("KVT_PREFILL_CHUNK", "1024"))
b = load_model("glm5.3", device="cuda:0"); m, tok = b.model, b.tokenizer
d, _ = build_ids(tok, S._zebra_items(1)[0], thinking=True, chat=GLM5)
doc = (d * (T // len(d) + 1))[:T]
print("doc", len(doc), "chunk", C, "attn", m.config._attn_implementation, flush=True)
t0 = time.time()
try:
    lg, rc = prefill(m, doc, chunk=C)
    torch.cuda.synchronize()
    print("PREFILL OK", round(time.time()-t0,1), "s", rc.length, float(lg.float().abs().max()), flush=True)
except Exception:
    traceback.print_exc(); sys.exit(3)
