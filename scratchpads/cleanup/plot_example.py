"""Throwaway (PLOT agent, not part of kvt): draw the Qwen ladder screen plot with the CURRENT plot code from the ladder's
results on durable (read only; nothing is written there), with the jobs' evals widened to core13 so the evals the
screen did not run show up as omitted. Usage on the dev pod (KVT_HOT holding copies of the eval-raw /
eval-hf-datasets pins):  python scratchpads/cleanup/plot_example.py <out.png> <plot name> [durable root]. Until the PAIRS converter
exists the results sit under the old eval ids, so result files are looked up under those (``old_id``)."""

import dataclasses
import json
import sys
from pathlib import Path

import copy

from kvt.analysis import results
from kvt.analysis.plot import PairArtifacts, PlotInputs, build_table, render
from kvt.config.load import load_pipeline
from kvt.evals.arms import ArtifactRef

LONG_QA = {"quality", "contractnli", "bamboo", "longhealth", "longbench2"}


def old_id(spec) -> str:  # noqa: ANN001 - the pre-refactor eval id the ladder's results are stored (and keyed) under
    d, on = spec.dataset, spec.thinking
    if d == "zebralogic":
        return "zebralogic" if on else "zebralogic_cot"
    if d in LONG_QA:
        return f"{d}_{'think' if on else 'off'}"
    return f"{d}_think" if on else d


_base = results.result_base


def result_base(spec, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202 - same file, old eval id (no converter yet)
    old = copy.copy(spec)
    object.__setattr__(old, "id", old_id(spec))
    return _base(old, *a, **kw)


results.result_base = result_base
out = Path(sys.argv[1])
dur = Path(sys.argv[3] if len(sys.argv) > 3 else "/workspace/kvt")
pipe = load_pipeline(Path("configs/pipelines/ladder-qwen1.7b.toml"))
pipe = dataclasses.replace(pipe, jobs=tuple(dataclasses.replace(j, evals=("core13",)) for j in pipe.jobs))
arts = {}
for pair_dir in sorted((dur / "maps").iterdir()):
    maps = {}
    for rec in pair_dir.glob("*/record.json"):
        r = json.loads(rec.read_text())
        maps[r["map_name"]] = ArtifactRef(key=rec.parent.name, digest=r["digest"])
    arts[pair_dir.name] = PairArtifacts(maps=maps)
cfg = next(p for p in pipe.plots if p.name == sys.argv[2])
table = build_table(cfg, pipe, phase="screen", inputs=PlotInputs.default(arts, root=dur))
render(table, out)
for g in table.groups:
    print(f"{g.section:14s} {g.label:16s} {g.eval_id:16s} reasoning={'on ' if g.reasoning else 'off'} "
          f"output={g.output:5s} bars with rows={sum(b.have > 0 for b in g.bars)}/{len(g.bars)}")
print("omitted:", table.omitted)
print("\n".join(table.footer))
print("->", out)
