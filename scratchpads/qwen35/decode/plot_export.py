"""Step 1 of the Qwen3.5 pair plot (pod, podrun dir, KVT_HOT = the DECODE root): every plotted number of the screen6
evals for native:source, one map, native:receiver (+ qonly:receiver on the long-doc evals), read with THIS branch's
kvt.analysis (exact result files, retry merged, ClusterBoot with globals [plot]), written as JSON. Step 2
(plot_lily.py) draws it with lily's own kvt.analysis.plot (Bar / Group / Table / _footer / render), so the PNG is the
final_plots/<source>_<target>.png look.

    python scratchpads/qwen35/decode/plot_export.py --map sup1k_s2=2cee080e56b9482b --out <json>
"""
import argparse
import json

PAIR = "qwen3.5-0.8b__qwen3.5-4b"
EVALS = ("arc", "math500", "zebralogic", "quality_off", "longbench2_off", "deveval")
QONLY = ("quality_off", "longbench2_off")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="<map name>=<run_key>")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from kvt import paths
    from kvt.analysis.plot import _chance
    from kvt.analysis.results import item_list_of, pairing, values
    from kvt.analysis.stats import ClusterBoot
    from kvt.config import load
    from kvt.config.schema import BackendId
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.benches.sources import filter_tokenizer
    from kvt.evals.protocol import eval_items
    from kvt.evals.run import wanted_items
    from kvt.maps.artifact import SlotMap
    from kvt.scoring.base import score_file_name, scorer_info

    pair = load.load_pair(PAIR)
    evals, rules, models = load.load_evals(), load.load_globals(), load.load_models()
    st = rules.plot
    name, key = a.map.split("=", 1)
    digest = SlotMap.load(paths.hot(paths.map_file_rel(pair.name, key))).digest()
    out = {"pair": PAIR, "source": pair.source, "receiver": pair.receiver, "map": name, "map_run_key": key,
           "map_digest": digest, "n": a.n, "stats": {"n_boot": st.n_boot, "boot_seed": st.boot_seed}, "evals": []}
    for eid in EVALS:
        spec = evals.evals[eid]
        ftok = filter_tokenizer(rules) if bench(spec.bench).uses_filter else None
        items = wanted_items(eid, eval_items(spec, bench(spec.bench), "eval", ftok, rules=rules), a.n, shard=None,
                             n_shards=1)
        il = item_list_of(items)
        want = [it.id for it in items]
        arms = {"native:source": ArmId(kind="native", label="native:source", model=pair.source,
                                       backend=BackendId(kind="hf")),
                f"map:{name}": ArmId(kind="mapped", label=f"map:{name}", model=pair.receiver,
                                     backend=BackendId(kind="hf"), source=pair.source, pair=pair.name,
                                     map_digest=digest, map_dtype=spec.map_dtype, map_run_key=key),
                "native:receiver": ArmId(kind="native", label="native:receiver", model=pair.receiver,
                                         backend=BackendId(kind="hf"))}
        if eid in QONLY:
            arms["qonly:receiver"] = ArmId(kind="qonly", label="qonly:receiver", model=pair.receiver,
                                           backend=BackendId(kind="hf"))
        bars, locks = [], set()
        for lab, arm in arms.items():
            v = values(spec, arm, wanted=want, models=models, rules=rules, bench_version=bench(spec.bench).version)
            locks |= {x for x in v.harness_locks} if v.values else set()
            stat = None
            if v.values:
                ids, cl = pairing(spec, il, set(v.values))
                s = ClusterBoot(ids, cl, n_boot=st.n_boot, seed=st.boot_seed).mean_ci(v.values)
                stat = {"n": s.n, "mean": s.mean, "lo": s.lo, "hi": s.hi, "items_sha": s.items_sha,
                        "clusters": s.clusters}
            bars.append({"arm": lab, "stat": stat, "have": len(v.values), "want": len(want), "env": v.env,
                         "result_key": v.result_key, "retry_pending": v.retry_pending})
        harness = spec.scorer is not None and scorer_info(spec.scorer).harness
        out["evals"].append({
            "eval": eid, "bench": spec.bench, "thinking": spec.thinking, "scorer": spec.scorer,
            "score_file": score_file_name(spec.scorer) if spec.scorer else None,
            "harness_lock": (sorted(map(str, locks))[0] if harness and locks else None),
            "N": len(want), "clusters": len({il.docs[i] for i in want}), "chance": _chance(spec, il, want),
            "bars": bars})
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("EXPORT", a.out)


if __name__ == "__main__":
    main()
