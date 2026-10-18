"""§5: ZebraLogic task maps (1013 recipe rc-d20f4e599ee7, decode M) vs 1.7B / the 1.7B->M generic map / M native,
on the 200 eval items and the fresh 274 (items 200-473); paired, puzzle-clustered."""
import json, sys; sys.path.insert(0, "/opt/kv_cache/tools"); sys.path.insert(0, "/opt/kv_cache")
import numpy as np
from plot_1013_p1 import arm_items
import reason_ci as RC
allit = RC.load_bench("zebralogic").load()[:474]
out = {}
for M in sys.argv[1:]:
    arms = {"1.7B": arm_items("zebralogic", "on", "1.7B-none", "A")["vals"],
            M: arm_items("zebralogic", "on", f"{M}-none", "A")["vals"],
            "generic": arm_items("zebralogic", "on", f"1.7B-{M}", "A->B@rc-8660e1807241", cfg="rc-8660e1807241")["vals"],
            "task": arm_items("zebralogic", "on", f"1.7B-{M}", "A->B@rc-d20f4e599ee7", cfg="rc-d20f4e599ee7")["vals"]}
    for name, sl in (("eval200", slice(0, 200)), ("fresh274", slice(200, 474))):
        items = allit[sl]; ids = [it.id for it in items]
        miss = {k: sum(i not in v for i in ids) for k, v in arms.items()}
        if any(miss.values()):
            print(M, name, "missing", miss); continue
        boot = RC.ClusterBoot([RC.item_cluster("zebralogic", it) for it in items])
        vec = {k: np.array([float(v[i]) for i in ids]) for k, v in arms.items()}
        res = {k: boot.mean(v).to_dict() for k, v in vec.items()}
        for a, b in (("task", "1.7B"), ("task", "generic"), ("task", M), ("generic", "1.7B")):
            res[f"{a} − {b}"] = boot.mean(vec[a] - vec[b]).to_dict()
        res["task gap recovered"] = boot.ratio(vec["task"] - vec["1.7B"], vec[M] - vec["1.7B"]).to_dict()
        out[f"{M}/{name}"] = res
        f = lambda d, s=True: RC.Stat(d["est"], d["lo"], d["hi"]).fmt(signed=s)
        print(f"{M} {name}: " + "; ".join(f"{k} {f(v, ' − ' in k)}" for k, v in res.items()))
json.dump(out, open("/root/rs/task_zebra.json", "w"), indent=1)
