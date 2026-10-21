"""Screen driver (pod, branch qwen35-mapper): run + score evals for arms of the Qwen3.5 pair, the first n eval items,
through the same code the pipeline's eval / score steps run (``kvt.evals.run.run_eval``, ``kvt.scoring.score``).

    python scratchpads/qwen35/decode/run_screen.py --evals quality_off,deveval --arms native:source,native:receiver
    python scratchpads/qwen35/decode/run_screen.py --evals quality_off --arms map:sup1k --map-key <run_key>
    python scratchpads/qwen35/decode/run_screen.py --report --arms native:source,map:s1@<key1>,map:s2@<key2>,native:receiver
    python scratchpads/qwen35/decode/run_screen.py --restore     # copy the eval data pins from durable once

Mapped arms read the map at ``maps/<pair>/<run_key>/`` on hot (its digest from the SlotMap file). Prints one
``SCREEN {json}`` line per (eval, arm) with the score file's summary.
"""

from __future__ import annotations

import argparse
import json
import time

PAIR = "qwen3.5-0.8b__qwen3.5-4b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="quality_off,deveval")
    ap.add_argument("--arms", default="native:source,native:receiver")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--map-key", help="run key of map:sup1k (maps/<pair>/<run_key>/ on hot)")
    ap.add_argument("--restore", action="store_true", help="copy data/eval-raw + data/eval-hf-datasets to hot")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--report", action="store_true", help="no runs: per-arm means, paired differences vs the "
                    "natives and gap recovered, 95%% document-clustered bootstrap CIs (globals [plot])")
    a = ap.parse_args()

    if a.restore:
        from kvt.store.sync import restore_report

        rep = restore_report(["data/eval-raw", "data/eval-hf-datasets"])
        print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} refused")
        return

    from kvt import paths
    from kvt.config import load
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.benches.sources import filter_tokenizer
    from kvt.evals.protocol import eval_items
    from kvt.evals.run import run_eval, wanted_items
    from kvt.maps.artifact import SlotMap

    pair = load.load_pair(PAIR)
    evals, rules, models = load.load_evals(), load.load_globals(), load.load_models()
    for eid in a.evals.split(","):
        spec = evals.evals[eid]
        ftok = filter_tokenizer(rules) if bench(spec.bench).uses_filter else None
        items = wanted_items(eid, eval_items(spec, bench(spec.bench), "eval", ftok, rules=rules), a.n, shard=None,
                             n_shards=1)
        arms = {}
        for label in a.arms.split(","):
            kind, name = label.split(":", 1)
            if kind == "map":   # map:<name> (the --map-key map), map:<name>@<run_key>[=<digest> (map file gone)]
                key = name.split("@", 1)[1] if "@" in name else a.map_key
                if not key:
                    raise SystemExit("map arms need --map-key or map:<name>@<run_key>")
                key, _, digest = key.partition("=")
                if not digest:
                    digest = SlotMap.load(paths.hot(paths.map_file_rel(pair.name, key))).digest()
                arm = ArmId(kind="mapped", label=label, model=pair.receiver, backend=BackendId(kind="hf"),
                            source=pair.source, pair=pair.name, map_digest=digest, map_dtype=spec.map_dtype,
                            map_run_key=key)
            else:
                model = {"source": pair.source, "receiver": pair.receiver}[name]
                arm = ArmId(kind=kind, label=label, model=model, backend=BackendId(kind="hf"))   # type: ignore[arg-type]
            arms[label] = arm
            if a.report:
                continue
            t0 = time.time()
            base = run_eval(spec, arm, pair, n=a.n, items="eval", shard=None, n_shards=1, speed=SpeedConfig(),
                            rules=rules, code_commit="qwen35-mapper-worktree")
            res: dict[str, object] = {"eval": eid, "arm": label, "n": a.n, "result": str(base),
                                      "run_s": round(time.time() - t0, 1)}
            if not a.no_score and spec.scorer is not None:
                from kvt.scoring.score import score_result

                s = score_result(spec, base, items={it.id: it for it in items}, rules=rules,
                                 ids={it.id for it in items})
                res["scored"] = {"rows": s.rows, "new": s.new, "pending": s.pending}
            from kvt.analysis.results import values

            v = values(spec, arm, wanted=[it.id for it in items], models=models, rules=rules,
                       bench_version=bench(spec.bench).version)
            res |= {"mean": sum(v.values.values()) / max(1, len(v.values)), "valued": len(v.values),
                    "pending": v.pending, "retry_pending": v.retry_pending}
            print("SCREEN " + json.dumps(res, default=str), flush=True)
        if a.report:
            report(spec, items, arms, models=models, rules=rules)


def report(spec, items, arms, *, models, rules) -> None:  # noqa: ANN001
    """One ``REPORT {json}`` line: each arm's mean, paired differences and the gap recovered on the shared items."""
    from kvt.analysis.results import item_list_of, pairing, values
    from kvt.analysis.stats import ClusterBoot
    from kvt.evals.benches import bench

    vals = {lab: values(spec, arm, wanted=[it.id for it in items], models=models, rules=rules,
                        bench_version=bench(spec.bench).version).values for lab, arm in arms.items()}
    common = set.intersection(*(set(v) for v in vals.values()))
    ids, clusters = pairing(spec, item_list_of(items), common)
    boot = ClusterBoot(ids, clusters, n_boot=rules.plot.n_boot, seed=rules.plot.boot_seed)
    out: dict[str, object] = {"eval": spec.id, "n": len(ids), "clusters": boot.G,
                              "arms": {lab: boot.mean_ci(v).to_json() for lab, v in vals.items()},
                              "map_digests": {lab: arm.map_digest for lab, arm in arms.items() if arm.map_digest}}
    for ref in vals:   # every paired difference, same resamples
        out[f"minus_{ref}"] = {lab: boot.diff_ci(v, vals[ref]).to_json() for lab, v in vals.items() if lab != ref}
    if {"native:source", "native:receiver"} <= vals.keys():
        out["gap_recovered"] = {lab: (g.to_json() if (g := boot.gap_recovered(
            v, vals["native:source"], vals["native:receiver"], require_sig=False, require_positive=False)) else None)
            for lab, v in vals.items() if not lab.startswith("native:")}
    print("REPORT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
