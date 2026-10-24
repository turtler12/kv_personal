"""Paired comparison of arms per eval (branch mrcr-investigate): mean [95% doc-clustered bootstrap CI] of every arm,
and paired differences vs the native 1.7B source and vs the canonical map, on the D29 screen items of the pipeline's
canonical map node (the same items for every arm). Arms: ``native:<model>``, ``map:<name>`` (pipeline nodes),
``probe:<tag>`` (/root/kvt/probe/<tag>). ``--by <meta field>`` adds per-cell means (RULER ``task``, LoCoMo
``category``). Stats = kvt.analysis.stats.ClusterBoot (n_boot 10,000, seed 0, as the plots of record).

  python scratchpads/mrcr/compare.py --evals mrcr@off ruler@off --arms native:qwen3-1.7b native:qwen3-8b \
      map:sup1k_tok map:task_mrcr_tok
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path


def scores(base: Path, probe: bool) -> dict[str, float]:
    files = [str(base.parents[4] / "scores.jsonl")] if probe else glob.glob(str(base.parent / (base.stem + ".scores"))
                                                                               + "/*.jsonl")
    out: dict[str, float] = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if "id" in r and r.get("pass", "first") == "first":
                v = r.get("score")
                out[r["id"]] = float(v if v is not None else bool(r.get("correct")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--ref-map", default="sup1k_tok")
    ap.add_argument("--source", default="native:qwen3-1.7b")
    ap.add_argument("--evals", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--by", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--probe-only", action="store_true", help="items = the probe arms' common ids (a slice)")
    a = ap.parse_args()
    from kvt.analysis.stats import ClusterBoot
    from kvt.pipeline.runner import planned

    p = planned(Path(a.pipeline), None)
    report = {}
    for ev in a.evals:
        ref = p.node(f"eval-{a.pair}/map:{a.ref_map}/{ev}/screen").body()
        items = ref.wanted()
        vals: dict[str, dict[str, float]] = {}
        for arm in a.arms:
            kind, name = arm.split(":", 1)
            if kind == "probe":
                fs = [f for f in glob.glob(f"/root/kvt/probe/{name}/results/{ev}/*/*/*.jsonl") if ".shard" not in f]
                if not fs:
                    continue
                vals[arm] = scores(Path(fs[0]), True)
            else:
                key = (f"native-{name}/hf/native/{ev}/eval/screen" if kind == "native"
                       else f"eval-{a.pair}/map:{name}/{ev}/screen")
                try:
                    base = p.node(key).body().base()
                except Exception:  # noqa: BLE001 - an arm without this eval
                    continue
                if base is None:
                    continue
                vals[arm] = scores(base, False)
        if a.probe_only:
            from kvt.pipeline.steps import eval_items_of
            items = eval_items_of(p.ctx, ref.spec, "eval")
        ids = [it.id for it in items if all(it.id in v for v in vals.values())]
        docs = {it.id: it.doc for it in items}
        boot = ClusterBoot(ids, docs, n_boot=10000, seed=0)
        print(f"\n== {ev}: {len(ids)} paired items ({len(items)} in the D29 set)")
        rows = {}
        for arm, v in vals.items():
            m = boot.mean_ci(v)
            line = f"  {arm:24s} {m.mean:.3f} [{m.lo:.3f},{m.hi:.3f}]"
            row = {"mean": m.to_json()}
            for other in (a.source, f"map:{a.ref_map}"):
                if other in vals and other != arm:
                    d = boot.diff_ci(v, vals[other])
                    line += f"   vs {other.split(':')[1]}: {d.mean:+.3f} [{d.lo:+.3f},{d.hi:+.3f}]{'*' if d.sig else ' '}"
                    row[f"vs {other}"] = d.to_json()
            print(line)
            rows[arm] = row
        if a.by:
            cells = defaultdict(list)
            for it in items:
                if it.id in ids:
                    cells[it.meta.get(a.by, "?")].append(it.id)
            keys = sorted(cells)
            print(f"  by {a.by}: " + " | ".join(f"{k}({len(cells[k])})" for k in keys))
            for arm, v in vals.items():
                print(f"    {arm:22s} " + " ".join(f"{sum(v[i] for i in cells[k]) / len(cells[k]):6.2f}" for k in keys))
        report[ev] = rows
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
