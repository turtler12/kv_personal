"""PAIRS key-equality dump: every step id + step digest (screen pass and full pass) of the named pipelines, the
resolved method / control digest of every job map / control, and the plan issues."""
import dataclasses
import json
import sys
from pathlib import Path

from kvt.config.keys import h16, plain
from kvt.pipeline import dag

res = {}
for name in sys.argv[2:]:
    ctx = dag.load_context(Path("configs/pipelines") / f"{name}.toml")
    for full in (False, True):
        c = dataclasses.replace(ctx, pipeline=dataclasses.replace(ctx.pipeline, pass_="full" if full else "screen"))
        d = dag.nodes(c)
        res[f"{name}:{'full' if full else 'first'}"] = {
            "steps": {str(k): n.digest for k, n in d.steps.items()},
            "args": {str(k): plain(n.spec.args) for k, n in d.steps.items()},
            "issues": sorted(str(i) for i in d.issues)}
    recipes = {}
    for j in ctx.pipeline.jobs:
        p = ctx.pairs[j.pair]
        for m in j.maps:
            recipes[f"map {j.pair}/{m}"] = h16(plain(p.maps[m].method))
        for cn in j.controls:
            recipes[f"control {j.pair}/{cn}"] = h16(plain(p.controls[cn].control))
    res[f"{name}:recipes"] = recipes
    try:
        pl = dag.plan(ctx)
        res[f"{name}:plan_errors"] = sorted(str(i) for i in pl.errors())
    except Exception as e:  # noqa: BLE001
        res[f"{name}:plan_errors"] = [f"plan raised {type(e).__name__}: {e}"]
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, sort_keys=True))
print({k: (len(v["steps"]) if "steps" in v else len(v)) for k, v in res.items()})
