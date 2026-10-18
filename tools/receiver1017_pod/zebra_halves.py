import sys; sys.path.insert(0, "/opt/kv_cache/tools"); sys.path.insert(0, "/opt/kv_cache")
from plot_1013_p1 import arm_items
import reason_ci as RC
items = RC.load_bench("zebralogic").load()[:200]
ids = [it.id for it in items]
for m in ["1.7B", "4B", "8B", "14B", "32B"]:
    v = arm_items("zebralogic", "on", f"{m}-none", "A")["vals"]
    a = sum(v[i] for i in ids[:100]) / 100; b = sum(v[i] for i in ids[100:]) / 100
    print(f"{m}: first100 {a:.3f}  items100-199 {b:.3f}")
