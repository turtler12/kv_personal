"""Resolve the stage-1 inputs of qwen3.5-0.8b__qwen3.5-4b:sup1k on CPU: pool stats, doc set, groups, moment bytes,
bands per nu (blocks). Writes results/pool_stats.json."""
import json
import statistics
import sys
from pathlib import Path

from kvt import paths
from kvt.data.sources import read_pin
from kvt.fit import config_context, fit_inputs
from kvt.methods.reldepth_ridge import reldepth_bands
from kvt.stats.moments import accumulator_bytes

out = {}
for pin in ("generic-mix-v1-qwen3.5",):
    man, sha, rows = read_pin(pin)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r["n_tokens"])
    allt = [r["n_tokens"] for r in rows]
    out[pin] = {"sha256": sha, "docs": len(rows),
                "per_family": {f: {"docs": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)}
                               for f, v in fams.items()},
                "all": {"min": min(allt), "median": statistics.median(allt), "max": max(allt)},
                "first232_family_counts": {f: sum(1 for r in rows[:232] if r["family"] == f) for f in fams},
                "first232_tokens": {"min": min(allt[:232]), "median": statistics.median(allt[:232])}}
print(json.dumps(out, indent=1))
fi = fit_inputs(config_context(("qwen3.5-0.8b__qwen3.5-4b",)), "qwen3.5-0.8b__qwen3.5-4b", "sup1k")
s1 = fi.method.stage1
print("stage1", s1)
print("docs", fi.docs.spec, len(fi.docs.train), len(fi.docs.select), fi.docs.sha,
      "lens", sorted({len(d.ids) for d in (*fi.docs.train, *fi.docs.select)}))
print("route", fi.route)
for g in fi.groups:
    print("group", g.name, g.layers, g.widths, g.n_features)
print("moment bytes GiB", accumulator_bytes(fi.groups, fi.route, fi.tgt_cache, target_cov=False) / 2**30)
print("stats_key", fi.stats_key, "stage1_key", fi.stage1_key)
for nu in range(1, 7):
    b = reldepth_bands(fi.src_cache, fi.tgt_cache, fi.route, fi.groups, nu)
    print(nu, {s: {t: [fi.groups[[g.name for g in fi.groups].index(s)].layers[i] for i in band]
                   for t, band in list(b[s].items())[:3]} for s in ("k", "k_pre")})
out["docset"] = {"spec": fi.docs.spec, "n_train": len(fi.docs.train), "n_select": len(fi.docs.select),
                 "sha": fi.docs.sha, "stats_key": fi.stats_key,
                 "train_family_counts": {f: sum(1 for d in fi.docs.train if d.family == f) for f in out[pin]["per_family"]},
                 "select_family_counts": {f: sum(1 for d in fi.docs.select if d.family == f) for f in out[pin]["per_family"]}}
Path("scratchpads/qwen35/results").mkdir(parents=True, exist_ok=True)
Path("scratchpads/qwen35/results/pool_stats.json").write_text(json.dumps(out, indent=1))
