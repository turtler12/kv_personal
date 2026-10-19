import os, sys, time, traceback
sys.path.insert(0, "/opt/kv_cache"); sys.path.insert(0, "/opt/kv_cache/tools")
import torch
from kvt.registry import load_model
from kvt.chat import GLM5
from kvt.reason import build_ids
from kvt.glm5 import prefill
from kvt.glm5_map import cache_features, Moments
import glm5_smoke as S
T = int(os.environ.get("BISECT_T", "8192"))
src = load_model("glm4.7-flash", device="cuda:0").model; tgt_b = load_model("glm5.3", device="cuda:0"); tgt, tok = tgt_b.model, tgt_b.tokenizer
d, _ = build_ids(tok, S._zebra_items(1)[0], thinking=True, chat=GLM5)
doc = (d * (T // len(d) + 1))[:T]
def step(name, fn):
    t0 = time.time()
    try:
        r = fn(); torch.cuda.synchronize(); print("OK", name, round(time.time()-t0,1), flush=True); return r
    except Exception:
        print("FAIL", name, flush=True); traceback.print_exc(); sys.exit(3)
for it in range(2):
    _, src_rc = step(f"flash prefill {it}", lambda: prefill(src, doc))
    sf = step(f"flash features {it}", lambda: cache_features(src, src_rc, positions=slice(0, T, 16)))
    _, tgt_rc = step(f"glm5 prefill {it}", lambda: prefill(tgt, doc))
    tf = step(f"glm5 features {it}", lambda: cache_features(tgt, tgt_rc, positions=slice(0, T, 16), index=True))
    if it == 0:
        dims = [(int(tf["key"][t].shape[-1]), int(tf["value"][t].shape[-1]), 0 if tf["index"][t] is None else int(tf["index"][t].shape[-1])) for t in range(len(tf["key"]))]
        acc = step("moments alloc", lambda: Moments(len(sf["key"]), (64, 512), dims, torch.device("cuda:0")))
    step(f"moments add {it}", lambda: acc.add(sf, tf))
    del src_rc, tgt_rc, sf, tf
    step(f"empty_cache {it}", lambda: torch.cuda.empty_cache())
print("ALL OK", acc.n)
