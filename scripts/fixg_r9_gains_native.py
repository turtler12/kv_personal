"""fixmaps-gemma R6n: per-layer k_g gains to the NATIVE key RMS on the 32 generic select docs (R6 machinery, no constant).
plain g_l = RMS(native) / RMS(overlay); centered g_c = cRMS(native) / cRMS(overlay), cRMS about the per-channel row mean."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import fixg_r5_mlp as R
from kvt.maps.overlay import load_overlay

ROOT = Path("/root/kvt/fixg/r5g")
OVL = "/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors"
meta = json.loads((ROOT / "docs.json").read_text())
ho = [d for d in meta["docs"] if d["split"] == "heldout"]
assert len(ho) == 32, len(ho)
mlps, _ = load_overlay(Path(OVL))
dev = torch.device("cuda:0")
plain, cent, recs = {}, {}, []
for layer in sorted(k[0] for k in mlps):
    res = mlps[(layer, "k_g")]
    res = type(res)(up=res.up.to(dev), b1=res.b1.to(dev), down=res.down.to(dev), activation=res.activation)
    X, N, C, _ = R._layer_data(ROOT / "data", ho, layer, dev)
    O = torch.empty_like(C, dtype=torch.float32)
    for s in R._chunks(X.shape[0], 32768):
        O[s] = (C[s] + res(X[s], torch.bfloat16)).float()
    st = {}
    for k, t in (("can", C.float()), ("ovl", O), ("nat", N.float())):
        mu = t.double().mean(0)
        st[k] = {"rms": float(t.double().pow(2).mean().sqrt()), "crms": float((t.double() - mu).pow(2).mean().sqrt()),
                 "mean_rms": float(mu.pow(2).mean().sqrt())}
    plain[str(layer)] = st["nat"]["rms"] / st["ovl"]["rms"]
    cent[str(layer)] = st["nat"]["crms"] / st["ovl"]["crms"]
    rec = {"layer": layer, "rows": int(X.shape[0]), "docs": len(ho), "stats": st, "gain_plain": plain[str(layer)],
           "gain_centered": cent[str(layer)]}
    recs.append(rec)
    print(json.dumps(rec), flush=True)
    del X, N, C, O
    torch.cuda.empty_cache()
out = {"target": "native", "overlay": OVL, "split": "heldout (generic select docs, generic-mix-v4-gemma4)",
       "docs_sha": meta.get("sha"), "gains_plain": plain, "gains_centered": cent,
       "gains_plain_r4": {k: round(v, 4) for k, v in plain.items()},
       "gains_centered_r4": {k: round(v, 4) for k, v in cent.items()}, "layers": recs}
Path("/root/kvt/fixg/r9/gains_native.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["gains_plain_r4"])); print(json.dumps(out["gains_centered_r4"]))
