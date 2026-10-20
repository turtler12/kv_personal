"""The bitwise plot-table gate (PLAN phase 4.4): every bar of every plot of record, computed twice and compared EXACTLY
on (n, mean, lo, hi, item-set sha):

* **old** = the old plot command itself (``~/kvt_ref/tools/<tool>.py``, ``kvt.migrate.legacy_collect`` captures its
  numbers) in a separate process of the old venv, with the old ``KVT_*`` roots on the hot mirror of the legacy files
  (critic #32: never on the network volume);
* **new** = ``kvt.analysis.plot.build_table`` (the one result reader + ``ClusterBoot``) over the migrated tree, with the
  migrated maps / controls from ``migration/map_digests.json``.

Old groups map to evals by the manifest's ``[benches]`` (old bench name -> eval id; ``plots.groups`` decides the rest)
and old rows to new bars by ``plots.arms`` (default ``A`` / ``B`` / ``Bq`` -> ``native:source`` / ``native:receiver``
/ ``qonly:receiver``). The report (``migration/gate-<plot>.json`` + a summary) lists every compared bar, every
mismatch with both values, old bars without a new bar and new bars without an old one. Chance lines and captions
are outside the gate (checked by eye on the PNGs).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.migrate.spec import Manifest, PlotOfRecord
from kvt.store.atomic import write_json_atomic

DEFAULT_ARMS = {"A": "native:source", "B": "native:receiver", "Bq": "qonly:receiver"}
COLLECTOR = Path(__file__).with_name("legacy_collect.py")
FIELDS = ("n", "mean", "lo", "hi", "items_sha")
PASS_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER")   # the only variables the old process inherits


class GateError(RuntimeError):
    """The old collector failed or the gate inputs are inconsistent."""


# ------------------------------------------------------------------------------------------------- old side
def substitute(text: str, *, mirror: Path, tmp: Path) -> str:
    """``{mirror}`` -> the hot mirror, ``{tmp}`` -> the gate scratch dir, ``{overlay:<name>}`` -> its overlay dir."""
    text = re.sub(r"\{overlay:([A-Za-z0-9_.-]+)\}", lambda m: str(tmp / "overlay" / m.group(1)), text)
    return text.replace("{mirror}", str(mirror)).replace("{tmp}", str(tmp))


def build_overlay(plot: PlotOfRecord, *, mirror: Path, workdir: Path) -> None:
    """``<workdir>/overlay/<name>``: links to every mirrored file of the plot's overlay roots (first root wins)."""
    for name, roots in plot.overlay.items():
        dst_root = workdir / "overlay" / name
        for r in roots:
            src_root = mirror / r
            if not src_root.is_dir():
                continue
            for src in sorted(src_root.rglob("*")):
                if not src.is_file():
                    continue
                dst = dst_root / src.relative_to(src_root)
                if dst.exists() or dst.is_symlink():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)


def run_old(plot: PlotOfRecord, *, old_python: Path, kvt_ref: Path, mirror: Path, workdir: Path,
            extra_env: Mapping[str, str] | None = None, timeout_s: int = 7200) -> dict[str, Any]:
    """Run the old collector for one plot (separate process, old venv, ``cwd`` outside the repo); its JSON."""
    workdir.mkdir(parents=True, exist_ok=True)
    build_overlay(plot, mirror=mirror, workdir=workdir)
    spec = {"kvt_ref": str(kvt_ref), "tool": plot.tool,
            "argv": [substitute(a, mirror=mirror, tmp=workdir) for a in plot.argv]}
    spec_path, out_path = workdir / f"{plot.name}.spec.json", workdir / f"{plot.name}.old.json"
    spec_path.write_text(json.dumps(spec))
    # a clean environment: nothing of this process' roots or venv leaks into the old code
    env = {k: os.environ[k] for k in PASS_ENV if k in os.environ}
    env.update(dict(extra_env or {}))
    env.update({k: substitute(v, mirror=mirror, tmp=workdir) for k, v in plot.env.items()})
    env.update({"PYTHONPATH": str(kvt_ref), "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
                "MPLBACKEND": "Agg"})
    proc = subprocess.run([str(old_python), str(COLLECTOR), "--spec", str(spec_path), "--out", str(out_path)],
                          cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout_s)
    (workdir / f"{plot.name}.old.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        raise GateError(f"{plot.name}: old collector exited {proc.returncode} (log {workdir}/{plot.name}.old.log)")
    return json.loads(out_path.read_text())


# ------------------------------------------------------------------------------------------------- new side
def new_table(plot: PlotOfRecord, *, items_of: Callable[[Any], Any], bench_version: Callable[[str], str],
              artifacts: Mapping[str, Any], root: Path, configs: Path | None = None) -> dict[str, Any]:
    """``build_table`` of the plot's NEW config over the migrated tree (full phase), as JSON."""
    from kvt.analysis.plot import PlotInputs, build_table
    from kvt.config.schema import JobConfig, PipelineConfig, PlotConfig, SpeedConfig

    if plot.kind == "pair":
        cfg = PlotConfig(name=plot.name, kind="pair", pair=plot.pair, source=None, receivers=(), map=None)
        jobs: tuple[JobConfig, ...] = (JobConfig(pair=str(plot.pair), maps=plot.maps, controls=plot.controls,
                                                 evals=()),)
    else:
        cfg = PlotConfig(name=plot.name, kind="ladder", pair=None, source=plot.source, receivers=plot.receivers,
                         map=plot.map)
        jobs = tuple(JobConfig(pair=f"{plot.source}__{r}", maps=(str(plot.map),), controls=(), evals=())
                     for r in plot.receivers)
    pipe = PipelineConfig(name="migration-gate", gpus=0, retries=0, retry_backoff_s=(), push_every_s=1,
                          push_moments_every_s=1, push_resume_every_s=1, allow_paid=False, screen_n=None, jobs=jobs,
                          plots=(cfg,), speed=SpeedConfig())
    inputs = PlotInputs(artifacts=artifacts, items_of=items_of, bench_version=bench_version, root=root,
                        configs=configs)
    return build_table(cfg, pipe, phase="full", inputs=inputs).to_json()


def plot_artifacts(digests: Mapping[str, Any]) -> dict[str, Any]:
    """``PairArtifacts`` per pair from ``migration/map_digests.json``."""
    from kvt.analysis.plot import PairArtifacts
    from kvt.evals.arms import ArtifactRef

    pairs = set(digests.get("maps", {})) | set(digests.get("controls", {}))
    return {p: PairArtifacts(
        maps={n: ArtifactRef(key=v["run_key"], digest=v["digest"]) for n, v in digests.get("maps", {}).get(p, {}).items()},
        controls={n: ArtifactRef(key=v["control_key"], digest=v["digest"])
                  for n, v in digests.get("controls", {}).get(p, {}).items()}) for p in pairs}


# ------------------------------------------------------------------------------------------------- compare
def old_to_eval(manifest: Manifest, plot: PlotOfRecord, group: str, suffixes: Sequence[str] = ("_bos",)) -> str | None:
    """The eval id of an old ``<regime>/<bench>`` group (``plots.groups``, else the [benches] entry whose old name is
    the bench and whose mode fits the regime; a choice suffix such as ``_bos`` is ignored)."""
    if group in plot.groups:
        return plot.groups[group]
    _regime, _, bench = group.partition("/")
    names = [bench] + [bench[: -len(s)] for s in suffixes if bench.endswith(s)]
    hits = [eid for eid, old in manifest.benches.items() if old in names]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class BarCheck:
    group: str
    eval_id: str | None
    old_arm: str
    new_arm: str | None
    old: Mapping[str, Any]
    new: Mapping[str, Any] | None
    mismatches: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.new is not None and not self.mismatches

    def to_json(self) -> dict[str, Any]:
        return {"group": self.group, "eval": self.eval_id, "old_arm": self.old_arm, "new_arm": self.new_arm,
                "old": dict(self.old), "new": None if self.new is None else dict(self.new),
                "mismatches": list(self.mismatches), "ok": self.ok}


def _same(a: Any, b: Any) -> bool:
    """Exact equality; NaN (old) and None (new JSON of a non-finite value) both mean "no value"."""
    def na(x: Any) -> bool:
        return x is None or (isinstance(x, float) and x != x)

    return (na(a) and na(b)) or (not na(a) and not na(b) and a == b)


def compare(manifest: Manifest, plot: PlotOfRecord, old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Bar-by-bar exact comparison (module doc)."""
    arms = {**DEFAULT_ARMS, **plot.arms}
    new_groups = {g["eval"]: g for g in new.get("groups", [])}
    checks: list[BarCheck] = []
    unmapped: list[str] = []
    used: set[tuple[str, str]] = set()
    for gname, g in old.get("groups", {}).items():
        eid = old_to_eval(manifest, plot, gname)
        ng = new_groups.get(eid) if eid else None
        if ng is None:
            unmapped.append(gname)
        bars = {b["arm"]: b for b in (ng["bars"] + ([ng["qonly"]] if ng.get("qonly") else []))} if ng else {}
        for r in g["rows"]:
            new_arm = arms.get(r["arm"])
            o = {"n": r["n"], "mean": r["est"], "lo": r["lo"], "hi": r["hi"], "items_sha": r.get("ids_sha",
                                                                                                   g["ids_sha"])}
            b = bars.get(new_arm) if new_arm else None
            st = b.get("stat") if b else None
            if st is None:
                checks.append(BarCheck(gname, eid, r["arm"], new_arm, o, None,
                                       ("no new bar" if b is None else f"new bar {b.get('status')}",)))
                continue
            used.add((str(eid), str(new_arm)))
            nv = {"n": st["n"], "mean": st["mean"], "lo": st["lo"], "hi": st["hi"], "items_sha": st["items_sha"]}
            mism = tuple(k for k in FIELDS if not _same(o[k], nv[k]))
            checks.append(BarCheck(gname, eid, r["arm"], new_arm, o, nv, mism))
    extra = [f"{g['eval']}:{b['arm']}" for g in new.get("groups", []) for b in g["bars"]
             if b.get("stat") is not None and (g["eval"], b["arm"]) not in used]
    ok = sum(c.ok for c in checks)
    return {"plot": plot.name, "bars": len(checks), "ok": ok, "failed": len(checks) - ok,
            "unmapped_old_groups": unmapped, "new_bars_without_old": extra,
            "checks": [c.to_json() for c in checks]}


# ------------------------------------------------------------------------------------------------- driver
def run_gate(manifest: Manifest, *, old_python: Path, kvt_ref: Path, items_of: Callable[[Any], Any],
             bench_version: Callable[[str], str], out_root: Path | None = None, mirror: Path | None = None,
             plots: Sequence[str] | None = None, configs: Path | None = None,
             fetch: Callable[[str], Any] | None = None, extra_env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run the gate over the manifest's plots of record (``plots`` restricts by name); writes
    ``migration/gate-<plot>.json`` and ``migration/gate.json`` (the summary) under ``out_root`` (hot). ``fetch(glob)``
    mirrors a plot's extra legacy files first; ``extra_env`` (e.g. the old ``HF_HOME``) goes to every old process."""
    root = Path(out_root) if out_root is not None else paths.hot_root()
    mirror = Path(mirror) if mirror is not None else paths.hot_only() / "legacy"
    mig = root / paths.migration_rel()
    dpath = mig / "map_digests.json"
    digests = json.loads(dpath.read_text()) if dpath.exists() else {}
    arts = plot_artifacts(digests)
    summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="kvt-gate-") as td:
        for plot in manifest.plots:
            if plots is not None and plot.name not in plots:
                continue
            try:
                for pattern in plot.fetch:
                    if fetch is None:
                        raise GateError(f"{plot.name}: fetch globs need a legacy fetcher")
                    fetch(pattern)
                old = run_old(plot, old_python=old_python, kvt_ref=kvt_ref, mirror=mirror,
                              workdir=Path(td) / plot.name, extra_env=extra_env)
                new = new_table(plot, items_of=items_of, bench_version=bench_version, artifacts=arts, root=root,
                                configs=configs)
                res = compare(manifest, plot, old, new)
            except Exception as e:  # noqa: BLE001 - one broken plot must not hide the others
                res = {"plot": plot.name, "error": f"{type(e).__name__}: {e}", "bars": 0, "ok": 0, "failed": 1}
            write_json_atomic(mig / f"gate-{plot.name}.json", res, allow_nan=True)
            summary[plot.name] = {k: res.get(k) for k in ("bars", "ok", "failed", "error")}
    summary["passed"] = all(v.get("failed") == 0 and not v.get("error") for v in summary.values() if isinstance(v, dict))
    write_json_atomic(mig / "gate.json", summary, allow_nan=True)
    return summary
