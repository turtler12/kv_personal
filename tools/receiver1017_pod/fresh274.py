"""ZebraLogic fresh 274 (items 200-473 of the canonical order): 1.7B / 32B natives, 1.7B->32B map (+ 8B sup1k map and
8B native if their rows cover the items), paired, puzzle-clustered (reason_ci.ClusterBoot)."""
import sys; sys.path.insert(0, "/opt/kv_cache/tools"); sys.path.insert(0, "/opt/kv_cache")
import numpy as np
from plot_1013_p1 import arm_items
import reason_ci as RC
items = RC.load_bench("zebralogic").load()[200:474]
ids = [it.id for it in items]; cl = [RC.item_cluster("zebralogic", it) for it in items]
arms = {"1.7B": arm_items("zebralogic", "on", "1.7B-none", "A")["vals"],
        "32B": arm_items("zebralogic", "on", "32B-none", "A")["vals"],
        "8B": arm_items("zebralogic", "on", "8B-none", "A")["vals"],
        "map 1.7B->32B": arm_items("zebralogic", "on", "1.7B-32B", "A->B@rc-8660e1807241", cfg="rc-8660e1807241")["vals"],
        "map 1.7B->8B (sup1k)": arm_items("zebralogic", "on", "1.7B-8B", "A->B@file:G2n8sup1k", cfg="rc-8660e1807241")["vals"]}
have = {k: v for k, v in arms.items() if all(i in v for i in ids)}
print("complete arms:", list(have), "| partial:", {k: sum(i in v for i in ids) for k, v in arms.items() if k not in have})
boot = RC.ClusterBoot(cl)
vec = {k: np.array([float(v[i]) for i in ids]) for k, v in have.items()}
for k in vec: print(f"{k:22s} {boot.mean(vec[k]).fmt(signed=False)}")
for a, b in (("map 1.7B->32B", "1.7B"), ("map 1.7B->32B", "32B"), ("map 1.7B->8B (sup1k)", "1.7B"), ("32B", "1.7B")):
    if a in vec and b in vec: print(f"{a} - {b}: {boot.mean(vec[a] - vec[b]).fmt()}")
