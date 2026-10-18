"""first-N comparison: natives vs the 1.7B->M map and the 8B sup1k map (QuALITY-off first 50 rows of the doc order,
ZebraLogic first 10)."""
import sys; sys.path.insert(0, "/opt/kv_cache/tools"); sys.path.insert(0, "/opt/kv_cache")
from plot_1013_p1 import arm_items
import reason_ci as RC
from kvt.analysis import doc_clusters
M = sys.argv[1]
q_ids = list(doc_clusters(["quality_d50q10"]))[:50]
z_ids = [it.id for it in RC.load_bench("zebralogic").load()[:10]]
def show(bench, regime, ids, label, pair, arm, cfg=None):
    v = arm_items(bench, regime, pair, arm, cfg=cfg)["vals"]
    have = [i for i in ids if i in v]
    print(f"{bench:15s} {label:22s} {sum(v[i] for i in have)/max(1,len(have)):.3f} (n={len(have)})")
for bench, regime, ids in (("quality_d50q10", "off", q_ids), ("zebralogic", "on", z_ids)):
    for m in ("1.7B", M, "8B"):
        show(bench, regime, ids, f"native {m}", f"{m}-none", "A")
    show(bench, regime, ids, f"map 1.7B->{M}", f"1.7B-{M}", "A->B@rc-8660e1807241", cfg="rc-8660e1807241")
    show(bench, regime, ids, "map 1.7B->8B (sup1k)", "1.7B-8B", "A->B@file:G2n8sup1k" if regime == "on" else "A->B@rc-8660e1807241", cfg="rc-8660e1807241")
