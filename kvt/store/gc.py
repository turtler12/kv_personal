"""``kvt gc``: delete hot caches that no pending step of any ``configs/pipelines/*.toml`` plan needs."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

from kvt import paths

CACHE_KINDS = frozenset({"stats", "fit", "control"})


def size_of(p: Path) -> int:
    """Bytes under ``p`` (a file or a tree)."""
    if p.is_file():
        return p.stat().st_size
    n = 0
    for d, _, files in os.walk(p):
        for f in files:
            try:
                n += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return n


def pending_uses(plans: list[Path], gpus: object = None) -> tuple[set[str], set[str], set[str]]:
    """(resume rels, stats rels, teacher receivers) the not-done stats / fit / control nodes of ``plans`` use."""
    from kvt.pipeline.dag import load_context, plan
    from kvt.pipeline.runner import _receiver

    resume: set[str] = set()
    stats: set[str] = set()
    recv: set[str] = set()
    for p in plans:
        dag = plan(load_context(p, gpus=gpus))   # type: ignore[arg-type]
        for n in dag.steps.values():
            if n.key.kind not in CACHE_KINDS or n.done():
                continue
            resume.update(n.resume_rels())
            stats.update(r for r in (*n.inputs(), *n.outputs()) if r.startswith("stats/"))
            if (r := _receiver(n)) is not None:
                recv.add(r)
    return resume, stats, recv


def candidates(plans: list[Path], *, compile_caches: bool = False, gpus: object = None,
               log: Callable[[str], None] = print) -> list[Path]:
    """Hot paths ``kvt gc`` deletes: teacher memos and resume units / stage-1 moments no pending node uses, the slot
    cache, displaced restore files (and with ``compile_caches`` the inductor / triton caches)."""
    hh = paths.hot_only()
    out = [hh / "slots", paths.restore_displaced_dir(), hh / "push_snapshot"]
    if compile_caches:
        out += [hh / "inductor", hh / "triton"]
    try:
        resume, stats, recv = pending_uses(plans, gpus)
    except Exception as e:  # noqa: BLE001 - a plan that cannot be built: keep every resume unit, moments file, memo
        log(f"gc: could not plan every pipeline ({e!r}); keeping resume units, stage-1 moments and teacher memos")
        return [p for p in out if p.exists()]
    tdir = paths.teacher_dir()
    if tdir.is_dir():
        out += [d for d in sorted(tdir.iterdir()) if d.name not in {paths.teacher_path(r, "x").parent.name
                                                                    for r in recv}]
    rroot = paths.hot("resume")
    if rroot.is_dir():
        out += [j for o in sorted(rroot.iterdir()) if o.is_dir() for j in sorted(o.iterdir())
                if f"resume/{o.name}/{j.name}" not in resume]
    sroot = paths.hot("stats")
    if sroot.is_dir():
        out += [k / paths.STATS_MOMENTS for pr in sorted(sroot.iterdir()) if pr.is_dir() for k in sorted(pr.iterdir())
                if f"stats/{pr.name}/{k.name}" not in stats and (k / paths.STATS_MOMENTS).is_file()]
    return [p for p in out if p.exists()]


def gc(plans: list[Path], *, dry_run: bool, compile_caches: bool = False, gpus: object = None,
       log: Callable[[str], None] = print) -> int:
    """Delete (or with ``dry_run`` list) :func:`candidates`; returns the bytes freed."""
    total = 0
    for p in candidates(plans, compile_caches=compile_caches, gpus=gpus, log=log):
        n = size_of(p)
        total += n
        log(f"{'would remove' if dry_run else 'remove'} {p} ({n / 2**30:.2f} GB)")
        if not dry_run:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
    log(f"gc: {'would free' if dry_run else 'freed'} {total / 2**30:.2f} GB")
    return total
