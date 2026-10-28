"""``kvt run|up|status|wait|stop|step|fit|score|plot|compare|weights|push|restore|gc|list|show|smoke|perf``.

Handlers import their modules lazily (``kvt --help`` loads no torch). ``kvt step``, ``kvt perf`` and ``kvt fit``
re-launch themselves under ``torchrun`` when their layout is tensor parallel (rank 0 writes and prints).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kvt.pipeline.base import Resources

Handler = Callable[[argparse.Namespace], int]
LIST_KINDS = ("models", "endpoints", "prompts", "evals", "suites", "methods", "controls", "pairs", "pipelines",
              "steps")


# ------------------------------------------------------------------------------------------------- handlers
def _run(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import run

    return run(a.pipelines, plan_only=a.plan, takeover=a.takeover, kinds=a.only, match=a.match,
               restore=not a.no_restore, gpus=a.gpus)


def _up(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import up

    return up(a.pipelines, takeover=a.takeover)


def _status(a: argparse.Namespace) -> int:
    from kvt.pipeline.status import show

    return show(a.pipeline, as_json=a.json)


def _wait(a: argparse.Namespace) -> int:
    from kvt.pipeline.wait import wait

    return wait(a.pipeline, until=a.until, timeout_s=a.timeout, stall_s=60.0 * a.stall)


def _stop(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import stop

    return stop(a.pattern, mode=a.mode)


def _in_group(fn: Callable[[], int]) -> int:
    """``fn()`` inside the tensor-parallel group when launched by torchrun (joined first, left after)."""
    from kvt.pipeline.tensor_parallel import join

    join()
    try:
        return fn()
    finally:
        from kvt.dist import tp

        tp.shutdown()


def _tp_env(res: Resources) -> dict[str, str]:
    """Environment of the ``torchrun`` launch of a ``tp`` > 1 node, as the runner sets it (source sharding, CPU
    threads)."""
    import os

    from kvt import paths
    from kvt.models.placement import SOURCE_TP_ENV

    env = dict(os.environ)
    env[SOURCE_TP_ENV] = "1" if res.source_tp else "0"
    env[paths.ENV_TWO_PHASE] = "1" if res.two_phase else "0"
    if "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, res.cpu_threads // max(1, res.tp)))
    return env


def _relaunch(degree: int, env: dict[str, str] | None = None) -> None:
    """Re-exec this plain process under ``torchrun`` with ``degree`` ranks when ``degree`` > 1 and not already a
    rank."""
    import os
    import sys

    from kvt.pipeline.tensor_parallel import launched, torchrun_argv

    if degree > 1 and not launched():
        argv = torchrun_argv([sys.executable, "-m", "kvt", *sys.argv[1:]], degree)
        print(f"kvt {sys.argv[1] if len(sys.argv) > 1 else ''}: tensor parallel {degree}, re-launched under torchrun",
              flush=True)
        os.execve(argv[0], argv, os.environ if env is None else env)


def _step(a: argparse.Namespace) -> int:
    from kvt.models.placement import Gpus
    from kvt.pipeline.tensor_parallel import launched

    gpus = Gpus.parse(a.gpus) if a.gpus else None
    if not a.from_runner and not launched():  # by hand: run a TP node as the runner would launch it
        from kvt.pipeline.ledger import Ledger
        from kvt.pipeline.runner import launch_res, planned

        node = planned(a.pipeline, gpus).node(a.step_key)
        res = launch_res(node, Ledger().layout(a.step_key)) if node.res.layouts else node.res   # a moldable fit
        import os

        os.environ.update(_tp_env(res))
        _relaunch(res.tp, _tp_env(res))
    from kvt.pipeline.steps import run_step

    return _in_group(lambda: run_step(a.pipeline, a.step_key, from_runner=a.from_runner, gpus=gpus))


def _fit(a: argparse.Namespace) -> int:
    """``kvt fit --pair P --map M --nu 2,4,8``: a stage-1 nu sweep of that map's recipe."""
    nus = tuple(int(x) for x in a.nu.split(","))
    from kvt.perf import perf_degree

    _relaunch(perf_degree(a.pair, map_name=a.map, preset=None))

    def body() -> int:
        from kvt.config.schema import SpeedConfig
        from kvt.dist import tp
        from kvt.fit import config_context, fit_inputs, nu_sweep

        fi = fit_inputs(config_context((a.pair,), maps=(a.map,)), a.pair, a.map)
        out = nu_sweep(fi, nus, speed=SpeedConfig().over(fi.pair.speed),
                       log=(lambda s: print(s, flush=True)) if tp.is_main else (lambda s: None))
        if tp.is_main:
            print(out)
        return 0

    return _in_group(body)


def _score(a: argparse.Namespace) -> int:
    """Write the format-lenient side scores of every result file a pipeline's score steps cover (CPU, incremental)."""
    from kvt.analysis.results import read_scores, score_path
    from kvt.pipeline.dag import load_context, nodes
    from kvt.pipeline.steps import ScoreBody
    from kvt.scoring.base import LENIENT

    if not a.lenient:
        print("kvt score writes side scores only (--lenient); strict scores: kvt run P --only score")
        return 2
    ctx = load_context(a.pipeline, gpus=_host_gpus())
    seen: set[Path] = set()
    for n in nodes(ctx).steps.values():
        if n.key.kind != "score" or n.spec.args.get("scorer") not in LENIENT:
            continue
        body = n.body()
        assert isinstance(body, ScoreBody) and body.spec.scorer is not None
        base = body.base()
        if base is None or base in seen or not any(base.parent.glob(base.name.removesuffix(".jsonl") + "*.jsonl")):
            continue
        seen.add(base)
        body.score_lenient(print)
        got = [read_scores(score_path(base, f))[1].values() for f in (body.scorer, LENIENT[body.spec.scorer])]
        print(f"  {n.key.name}: " + ", ".join(f"{k} {sum(bool(r.get('correct')) for r in rs)}/{len(rs)}"
                                              for k, rs in zip(("strict", "lenient"), got, strict=True)))
    print(f"{len(seen)} result file(s); redraw with: kvt plot {a.pipeline} --phase <screen|full>")
    return 0


def _plot(a: argparse.Namespace) -> int:
    """Draw plots of a pipeline over whatever results exist (read-only: no claim, no push), or ``--redraw`` from CSV."""
    import shutil

    from kvt import paths
    from kvt.config.load import load_pipeline

    pipe = load_pipeline(a.pipeline)
    names = [a.plot] if a.plot else [p.name for p in pipe.plots]
    rc = 0
    if not a.redraw:
        from kvt.pipeline.dag import load_context
        from kvt.pipeline.steps import plot_body

        ctx = load_context(a.pipeline)
    for name in names:
        from kvt.analysis.plot import (
            breakdown_path,
            by_bucket_path,
            by_length_path,
            draw,
            draw_by_bucket,
            draw_by_length,
        )

        png = paths.hot(paths.run_plot_rel(pipe.name, name, a.phase, "png"))
        bl = by_length_path(png)
        if a.redraw:
            if not png.with_suffix(".csv").exists():
                print(f"{png.with_suffix('.csv')}: no CSV yet (draw without --redraw first)")
                rc = 1
                continue
            for p in (png, breakdown_path(png)):
                if p.with_suffix(".csv").exists():
                    draw(p.with_suffix(".csv"), p)
            if bl.with_suffix(".csv").exists():
                draw_by_length(bl.with_suffix(".csv"), bl)
            if by_bucket_path(png).with_suffix(".csv").exists():
                draw_by_bucket(by_bucket_path(png).with_suffix(".csv"), by_bucket_path(png))
        else:
            plot_body(ctx, name, a.phase).draw(record=False)
        pngs = (png, breakdown_path(png), by_bucket_path(png), *sorted(png.parent.glob(f"{bl.stem}*.png")))
        print("\n".join(str(p) for p in pngs if p.exists()))
        if a.export is not None:
            for src in (s for s in dict.fromkeys((*(x for p in pngs for x in (p, p.with_suffix(".csv"))),
                                                  bl.with_suffix(".csv"))) if s.exists()):
                dst = paths.durable_root() / a.export / f"{pipe.name}-{src.stem}{src.suffix}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                print(f"  -> {dst}")
    return rc


def _compare(a: argparse.Namespace) -> int:
    """Per eval: n, mean [95% CI] per arm and the paired difference vs a base arm, from the plot's numbers."""
    from kvt.analysis.plot import build_table, compare
    from kvt.pipeline.dag import load_context
    from kvt.pipeline.steps import plot_body

    ctx = load_context(a.pipeline)
    name = a.plot or ctx.pipeline.plots[0].name
    body = plot_body(ctx, name, a.phase)
    inputs = body.inputs_of_plot()
    table = build_table(body.cfg, ctx.pipeline, phase=a.phase, inputs=inputs, breakdown=a.breakdown)
    print(f"{table.title}  [{name}, {a.phase}]")
    for line in compare(table, inputs, base=a.base, evals=a.evals or (), arms=a.arms or ()):
        print(line)
    return 0


def _host_gpus():  # noqa: ANN202 - a kvt.models.placement.Gpus, or None (then the plan detects with torch)
    """This host's GPUs from ``nvidia-smi`` (no CUDA context), for plans that only name artifacts."""
    from kvt.models.placement import Gpus
    from kvt.pipeline.status import smi

    try:
        mib = [int(r[0]) for r in smi("memory.total", timeout=60)]
    except ValueError:
        return None
    return Gpus(count=len(mib), mem=min(mib) << 20) if mib else None


def _plan_light(pipeline: Path):  # noqa: ANN202
    from kvt.pipeline.dag import load_context, plan

    return plan(load_context(pipeline, gpus=_host_gpus()))


def _weights(a: argparse.Namespace) -> int:
    """Fetch the pinned weights of one model, or of every ``weights`` node of a pipeline's DAG (in parallel)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from kvt.config.load import load_model
    from kvt.pipeline.steps import fetch_weights

    if a.model is not None:
        names = [a.model]
    else:
        names = [str(n.spec.args["model"]) for n in _plan_light(a.pipeline).steps.values() if n.key.kind == "weights"]

    def one(name: str) -> None:
        print(f"{name}: {fetch_weights(load_model(name))}", flush=True)

    with ThreadPoolExecutor(max(1, len(names))) as ex:
        for f in [ex.submit(one, n) for n in names]:
            f.result()
    return 0


def _push(a: argparse.Namespace) -> int:
    from kvt.store.sync import push

    print(f"push: {push(a.relpaths or None)} files")
    return 0


def _restore(a: argparse.Namespace) -> int:
    if a.pipeline is not None:
        from kvt.pipeline.runner import restore_pipeline

        rep = restore_pipeline(_plan_light(a.pipeline))
    else:
        from kvt.store.sync import restore_report

        rep = restore_report(a.relpaths)
    print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} skipped")
    return 0


def _gc(a: argparse.Namespace) -> int:
    from kvt.config.load import config_root
    from kvt.store.gc import gc

    plans = sorted(p for p in (config_root() / "pipelines").glob("*.toml") if not p.stem.startswith("_"))
    gc(plans, dry_run=a.dry_run, compile_caches=a.compile_caches, gpus=_host_gpus())
    return 0


def _names(kind: str) -> list[str]:
    from kvt.config import load
    from kvt.pipeline.steps import STEP_KINDS

    root = load.config_root()
    if kind in ("methods", "controls"):
        return [p if t is None else f"{p} --task {t}" for p, t in load.preset_instances(kind)]   # type: ignore[arg-type]
    if kind in ("pairs", "pipelines"):
        return sorted(p.stem for p in (root / kind).glob("*.toml") if not p.stem.startswith("_"))
    if kind == "steps":
        return [f"{k}: {v.doc}" for k, v in STEP_KINDS.items()]
    reg = {"models": load.load_models, "endpoints": load.load_endpoints, "prompts": load.load_prompt_sets}
    if kind in reg:
        return sorted(reg[kind]())
    evals = load.load_evals()
    return sorted(evals.evals if kind == "evals" else evals.suites)


def _list(a: argparse.Namespace) -> int:
    print("\n".join(_names(a.kind)))
    return 0


def _show(a: argparse.Namespace) -> int:
    """The fully resolved config as JSON (a pipeline also prints its plan)."""
    from kvt.config import load
    from kvt.config.keys import plain

    kind, name = a.kind, a.name
    if kind == "pipelines":
        from kvt.pipeline.dag import load_context, plan, plan_lines

        path = load.pipeline_path(name)
        print(json.dumps(plain(load.load_pipeline(path)), indent=1, sort_keys=True))
        print("\n".join(plan_lines(plan(load_context(path)))))
        return 0
    get = {"models": load.load_model, "prompts": load.load_prompts, "pairs": load.load_pair,
           "endpoints": lambda n: load.load_endpoints()[n], "evals": lambda n: load.load_evals().evals[n],
           "suites": lambda n: load.load_evals().suites[n],
           "methods": lambda n: load.load_method(n, task=a.task), "controls": lambda n: load.load_control(n, task=a.task)}
    print(json.dumps(plain(get[kind](name)), indent=1, sort_keys=True))
    return 0


def _smoke(a: argparse.Namespace) -> int:
    from kvt import smoke

    if a.model is not None:
        from kvt.config.load import load_model

        got = smoke.smoke_model(load_model(a.model), length=a.length)
    else:
        got = smoke.smoke_pair_map(a.pair, a.map, length=a.length)
    print(json.dumps(got, indent=1, sort_keys=True, default=str))
    return 0 if got["pass"] else 1


def _perf(a: argparse.Namespace) -> int:
    from kvt.perf import perf, perf_degree
    from kvt.pipeline.tensor_parallel import launched

    nus = tuple(int(x) for x in a.nu.split(",")) if a.nu else ()
    if (a.stage == "nu") != bool(nus):
        raise SystemExit("kvt perf: --nu goes with --stage nu (and only there)")
    speed = None
    if a.speed_of is not None:
        from kvt.config.load import load_pipeline

        speed = load_pipeline(a.speed_of).speed
    if a.stage != "loop" and not launched():
        _relaunch(perf_degree(a.pair, map_name=a.map, preset=a.preset, speed=speed))

    def body() -> int:
        from kvt.dist import tp

        got = json.dumps(perf(a.pair, a.stage, n=a.n, map_name=a.map, preset=a.preset, steps=a.steps, nus=nus,
                              speed=speed), indent=1, default=str)
        if tp.is_main:
            if a.out is not None:
                a.out.write_text(got + "\n")
            print(got)
        return 0

    return _in_group(body)


# ------------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvt", description="Cross-model KV-cache transfer toolkit.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def cmd(name: str, handler: Handler, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(handler=handler)
        return sp

    sp = cmd("run", _run, "Build the DAG of one or more pipelines and run it (resumable).")
    sp.add_argument("pipelines", type=Path, nargs="+", metavar="pipeline",
                    help="pipeline TOML (several: one runner, one DAG, steps they share run once)")
    sp.add_argument("--plan", action="store_true", help="build and check the DAG, show what changed since the last "
                    "run, run nothing")
    sp.add_argument("--gpus", metavar="NxGB", help="with --plan: plan for N GPUs of GB each (e.g. 2x288) instead of "
                    "this host's")
    sp.add_argument("--takeover", action="store_true", help="take over a FRESH claim of another pod (a stale one "
                    "is taken over automatically)")
    sp.add_argument("--only", action="append", default=[], metavar="KIND",
                    help="run only these step kinds and their dependencies (repeatable)")
    sp.add_argument("--match", default="*", help="run only steps whose logical id matches this glob (and their "
                    "dependencies), e.g. '<source>__<receiver>/*'")
    sp.add_argument("--no-restore", action="store_true", help="skip the restore before running")

    sp = cmd("up", _up, "Start the pod's runner detached for one or more pipelines (log <hot>/_hot/runner-<p>.log).")
    sp.add_argument("pipelines", type=Path, nargs="+", metavar="pipeline", help="pipeline TOML")
    sp.add_argument("--takeover", action="store_true", help="take over a fresh claim of another pod")

    sp = cmd("status", _status, "Show the runner's status.json: steps, progress, eval x arm table, alerts.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML (or its name)")
    sp.add_argument("--json", action="store_true")

    sp = cmd("wait", _wait, "Block until the pipeline (or --until steps) is done; exit non-zero at once on a failed "
             "step (1), a dead or exited runner (3) or a stall (4), printing the log tail; 124 on --timeout.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML (or its name)")
    sp.add_argument("--until", default="done", metavar="done|GLOB", help="'done' (the default: every needed step) "
                    "or a glob over step keys / labels, e.g. 'eval-*' or '*mrcr*'")
    sp.add_argument("--timeout", type=float, metavar="S", help="give up after S seconds (exit 124)")
    sp.add_argument("--stall", type=float, default=20.0, metavar="MIN", help="exit 4 when no event and no log output "
                    "for MIN minutes (default 20)")

    sp = cmd("stop", _stop, "Stop the runner (its pipeline, or '*') or running steps matching a glob.")
    sp.add_argument("pattern", help="the runner's pipeline TOML / name or '*' (stop the runner), or a step-key / kind "
                    "glob")
    mode = sp.add_mutually_exclusive_group()
    mode.add_argument("--finalize", dest="mode", action="store_const", const="finalize",
                      help="keep the best checkpoint and finish")
    mode.add_argument("--pause", dest="mode", action="store_const", const="pause",
                      help="exit, keep resume state (the default)")
    sp.set_defaults(mode="pause")

    sp = cmd("step", _step, "Run one DAG step (claims the pipeline and pushes, unless launched by the runner).")
    sp.add_argument("step_key", help="<kind>-<logical id>, as kvt run --plan lists it")
    sp.add_argument("--pipeline", type=Path, required=True, help="pipeline TOML")
    sp.add_argument("--from-runner", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--gpus", metavar="NxGB", help=argparse.SUPPRESS)  # the runner's GPUs

    sp = cmd("fit", _fit, "A stage-1 nu sweep of one map: stage 1 of --map at every --nu from one moments pass, scored "
             "by the held-out boundary NLL + NRMSE on its select docs (table + knee plot under "
             "stats/<pair>/<stats_key>/); a pipeline's fits: kvt run P --only fit.")
    sp.add_argument("--stage1-only", action="store_true", help="implied (accepted for old command lines)")
    sp.add_argument("--pair", required=True, help="the pair")
    sp.add_argument("--map", required=True, help="the pair's reldepth_ridge map whose recipe is swept")
    sp.add_argument("--nu", required=True, help="comma-separated nu values, e.g. 2,4,8,16")

    sp = cmd("score", _score, "Write format-lenient MATH-500 side scores for a pipeline's existing results (CPU).")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--lenient", action="store_true", help="the format-lenient side score (unboxed final answers "
                    "verified too); the plot draws it as a light grey segment")

    sp = cmd("plot", _plot, "Draw a pipeline's plots over the results that exist (read-only), or --redraw from CSV.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("plot", nargs="?", help="a [[plots]] name (default: every plot)")
    sp.add_argument("--phase", choices=("screen", "full"), default="full")
    sp.add_argument("--redraw", action="store_true", help="re-render the PNG from its CSV only (~1 s)")
    sp.add_argument("--export", nargs="?", const="final_plots", default=None, metavar="DIR",
                    help="also copy PNG + CSV to <durable>/DIR (default final_plots)")

    sp = cmd("compare", _compare, "Per eval: n, mean [95%% CI] per arm, paired diff vs --base (*: CI excludes 0).")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--plot", help="the [[plots]] entry whose pairs / arms to compare (default: the first)")
    sp.add_argument("--phase", choices=("screen", "full"), default="full")
    sp.add_argument("--evals", nargs="*", help="eval id globs")
    sp.add_argument("--arms", nargs="*", help="arm key / label globs")
    sp.add_argument("--base", help="base arm key / label glob (default: the receiver native)")
    sp.add_argument("--breakdown", action="store_true", help="also one block per plot_split category of an eval")

    sp = cmd("weights", _weights, "Download pinned model weights into their own HF caches.")
    target = sp.add_mutually_exclusive_group(required=True)
    target.add_argument("--pipeline", type=Path)
    target.add_argument("--model")

    sp = cmd("push", _push, "Mirror hot to durable (single writer, never deletes or truncates).")
    sp.add_argument("relpaths", nargs="*", help="relpaths to push (default: everything changed)")

    sp = cmd("restore", _restore, "Copy durable artifacts to hot (serial reader, never deletes).")
    sp.add_argument("relpaths", nargs="*")
    sp.add_argument("--pipeline", type=Path, help="restore what this pipeline's DAG needs")

    sp = cmd("gc", _gc, "Delete hot caches no pending step of any configs/pipelines plan needs; print GB freed.")
    sp.add_argument("--dry-run", action="store_true", help="only list what would be removed")
    sp.add_argument("--compile-caches", action="store_true", help="also the inductor / triton caches")

    sp = cmd("list", _list, "List configs of one kind (or the step kinds).")
    sp.add_argument("kind", choices=LIST_KINDS)

    sp = cmd("show", _show, "Print one resolved config as JSON.")
    sp.add_argument("kind", choices=LIST_KINDS[:-1])
    sp.add_argument("name")
    sp.add_argument("--task", help="the per-bench row of a task template (methods / controls)")

    sp = cmd("smoke", _smoke, "Fidelity smoke of one model (slot round trip) or of a pair's map.")
    target = sp.add_mutually_exclusive_group(required=True)
    target.add_argument("--model")
    target.add_argument("--pair")
    sp.add_argument("--map", help="the pair's map (with --pair)")
    sp.add_argument("--length", type=int, default=4096, help="doc tokens")

    sp = cmd("perf", _perf, "Time pipeline stages at small n on a pair's real models (JSON).")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--stage", required=True, choices=("stage1", "nu", "stage2", "answers", "eval", "loop", "all"))
    sp.add_argument("--n", type=int, default=8, help="docs / examples / rows / items per stage")
    what = sp.add_mutually_exclusive_group(required=True)
    what.add_argument("--map", help="the pair's map whose recipe is timed (configs/recipes.toml; or --preset)")
    what.add_argument("--preset", help="time this method preset on the pair's models instead of a pair map")
    sp.add_argument("--steps", type=int, default=6, help="stage-2 optimizer steps")
    sp.add_argument("--nu", help="comma-separated nu values of --stage nu")
    sp.add_argument("--out", type=Path, help="also write the JSON here")
    sp.add_argument("--speed-of", type=Path, metavar="PIPELINE",
                    help="run with this pipeline TOML's [speed] (its steps' moments_device, tensor_parallel, "
                         "prefill_chunk ...) instead of the defaults; the pair's own speed still over it")
    return p


COMPILE_CACHE = "inductor"
"""``<hot>/_hot/inductor``: torch Inductor's compile cache (Triton kernels under it), one per pod."""


def _compile_cache() -> None:
    """Point torch's Inductor/Triton compile cache at hot disk so all kvt processes reuse compiled graphs.

    Location only; compiled code is identical wherever stored. Skipped when ``KVT_HOT`` is unset."""
    import os

    from kvt import paths

    try:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(paths.hot_only() / COMPILE_CACHE)
    except paths.RootNotSet:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch to the subcommand; return the process exit code."""
    args = build_parser().parse_args(argv)
    _compile_cache()
    return int(args.handler(args))
