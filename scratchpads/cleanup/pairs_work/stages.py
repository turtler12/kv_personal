"""PAIRS: step counts and paid steps of the ladder's 4-stage flow."""
import dataclasses
from pathlib import Path

from kvt.pipeline import dag

ctx = dag.load_context(Path("configs/pipelines/ladder-qwen1.7b.toml"))
prev = set()
for ev, ps, th in ((("screen6",), "screen", ("off",)), (("screen6",), "full", ("off",)),
                   (("core13",), "screen", ("off",)), (("core13",), "full", ("off",)),
                   (("core13",), "screen", ("off", "on")), (("core13",), "full", ("off", "on"))):
    jobs = tuple(dataclasses.replace(j, evals=ev, think=th) for j in ctx.pipeline.jobs)
    c = dataclasses.replace(ctx, pipeline=dataclasses.replace(ctx.pipeline, evals=ev, think=th, pass_=ps, jobs=jobs))
    d = dag.plan(c)
    keys = set(map(str, d.steps))
    paid = [k for k, n in d.steps.items() if any(t.startswith("openrouter:") for t in n.res.tokens)]
    print(ev, th, ps, "steps", len(keys), "new vs previous stage", len(keys - prev), "paid", len(paid), "errors",
          len(d.errors()))
    prev = keys
