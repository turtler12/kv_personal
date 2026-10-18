"""§6 (pre-registered 61d5b51): reasoning on vs off for code. Per receiver M and bench (deveval, bcb): paired,
cluster-resampled (DevEval repos / BCB library groups; reason_ci.ClusterBoot, 10,000 resamples, seed 0)."""
import json, sys; sys.path.insert(0, "/opt/kv_cache/tools"); sys.path.insert(0, "/opt/kv_cache")
import numpy as np
from plot_1013_p1 import arm_items
import reason_ci as RC
out = {}
for M in sys.argv[1:]:
    marm = "A->B@file:G2n8sup1k" if M == "8B" else "A->B@rc-8660e1807241"
    for bench in ("deveval", "bcb"):
        items = RC.load_bench(bench).load()
        ids = [it.id for it in items]; cl = [RC.item_cluster(bench, it) for it in items]
        got, miss = {}, {}
        for mode, b in (("off", bench), ("on", bench + "_think")):
            for lab, pair, arm in (("1.7B", "1.7B-none", "A"), (M, f"{M}-none", "A"), ("map", f"1.7B-{M}", marm)):
                r = arm_items(b, "gen", pair, arm, cfg="rc-8660e1807241")
                v = r["vals"]
                if not all(i in v for i in ids):
                    miss[f"{lab}_{mode}"] = r.get("error") or f"{sum(i in v for i in ids)}/{len(ids)}"
                else:
                    got[f"{lab}_{mode}"] = np.array([float(v[i]) for i in ids])
        if miss:
            print(f"{M} {bench}: pending {miss}"); continue
        boot = RC.ClusterBoot(cl)
        g = got
        res = {k: boot.mean(v).to_dict() for k, v in g.items()}
        res["(a) M on-off"] = boot.mean(g[f"{M}_on"] - g[f"{M}_off"]).to_dict()
        res["1.7B on-off"] = boot.mean(g["1.7B_on"] - g["1.7B_off"]).to_dict()
        res["(b) map on-off"] = boot.mean(g["map_on"] - g["map_off"]).to_dict()
        res["(c-off) map-1.7B"] = boot.mean(g["map_off"] - g["1.7B_off"]).to_dict()
        res["(c-on) map-1.7B"] = boot.mean(g["map_on"] - g["1.7B_on"]).to_dict()
        res["DiD (c-on)-(c-off)"] = boot.mean((g["map_on"] - g["1.7B_on"]) - (g["map_off"] - g["1.7B_off"])).to_dict()
        res["M-1.7B on"] = boot.mean(g[f"{M}_on"] - g["1.7B_on"]).to_dict()
        out[f"{M}/{bench}"] = res
        f = lambda d, s=True: RC.Stat(d["est"], d["lo"], d["hi"]).fmt(signed=s)
        print(f"{M} {bench}: " + "; ".join(f"{k} {f(v, ' ' in k)}" for k, v in res.items()))
json.dump(out, open("/root/rs/think_code.json", "w"), indent=1)
