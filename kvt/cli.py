"""``kvt run|status|stop|step|answers|fit|eval|score|plot|compare|weights|push|restore|list|show|smoke|perf|bench|migrate``.

argparse parses every subcommand and each handler imports its module only when it runs, so ``kvt --help`` loads no
torch. Work on artifacts goes through a pipeline: ``kvt run P`` runs its DAG, ``kvt step <key> --pipeline P`` runs one
node by hand (pipeline claim + push included) and ``kvt answers|fit|eval|score P [--match GLOB]`` run every node of
that kind by hand, in dependency order (their dependencies must be done). ``kvt list`` / ``kvt show`` describe the
configs.

``kvt step``, ``kvt perf`` and ``kvt fit --stage1-only`` launched by ``torchrun`` (a tensor-parallel step,
``kvt.pipeline.tensor_parallel``) join the tensor-parallel group first (every rank runs the command; rank 0 writes and
prints). Launched plainly, each re-launches itself under ``torchrun`` when its layout is tensor parallel: ``kvt step``
when the node's planned ``Resources.tp`` > 1, ``kvt perf`` / ``kvt fit --stage1-only`` when the map recipe's training
layout under the pair's ``tensor_parallel`` is (:func:`kvt.perf.perf_degree`, as a pipeline plans its stats / fit
nodes). ``kvt answers|fit|eval|score P`` run a tensor-parallel node as a ``torchrun ... kvt step`` child, the others
in-process. The runner launches its steps under ``torchrun`` itself (``--from-runner``: no re-launch).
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

    return run(a.pipeline, plan_only=a.plan, takeover=a.takeover, replan=a.replan, kinds=a.only,
               restore=not a.no_restore, gpus=a.gpus)


def _status(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import status

    return status(a.pipeline, as_json=a.json)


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
    """The environment of the ``torchrun`` launch of a node of resources ``res`` (``tp`` > 1), as the runner sets it:
    the plan's source sharding (``placement.SOURCE_TP_ENV``) and, unless set, the node's CPU threads split between
    the ranks."""
    import os

    from kvt.models.placement import SOURCE_TP_ENV

    env = dict(os.environ)
    env[SOURCE_TP_ENV] = "1" if res.source_tp else "0"
    if "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, res.cpu_threads // max(1, res.tp)))
    return env


def _relaunch(degree: int, env: dict[str, str] | None = None) -> None:
    """Replace this plain process by its ``torchrun`` launch of ``degree`` ranks (same command line) when
    ``degree`` > 1 and it is not a ``torchrun`` rank already; else return."""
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
    if not a.from_runner and not launched():   # by hand: a tensor-parallel node runs as the runner would launch it
        from kvt.pipeline.runner import planned

        res = planned(a.pipeline, gpus).node(a.step_key).res
        _relaunch(res.tp, _tp_env(res))
    from kvt.pipeline.steps import run_step

    return _in_group(lambda: run_step(a.pipeline, a.step_key, from_runner=a.from_runner, gpus=gpus))


KIND_COMMANDS = {"answers": ("answers",), "fit": ("stats", "fit"), "eval": ("native", "eval"), "score": ("score",)}


def _kind(a: argparse.Namespace) -> int:
    """Every not-done node of the command's kinds (``KIND_COMMANDS``) matching ``--match``, by hand."""
    import fnmatch

    from kvt.pipeline.dag import load_context, plan
    from kvt.pipeline.steps import run_step

    dag = plan(load_context(a.pipeline))
    kinds = KIND_COMMANDS[a.command]
    keys = [k for k in dag.topo() if k.kind in kinds and fnmatch.fnmatchcase(k.name, a.match)]
    rc = 0
    for k in keys:
        if dag.steps[k].done():
            print(f"{k}: done")
            continue
        res = dag.steps[k].res
        if res.tp > 1:   # tensor parallel: a torchrun child of kvt step, as the runner launches it
            import subprocess
            import sys

            from kvt.pipeline.tensor_parallel import torchrun_argv

            print(f"{k}: running (tensor parallel {res.tp})", flush=True)
            argv = torchrun_argv([sys.executable, "-m", "kvt", "step", str(k), "--pipeline", str(a.pipeline)], res.tp)
            got = subprocess.run(argv, env=_tp_env(res), check=False).returncode
            if got:
                raise SystemExit(f"{k}: failed (torchrun exit {got})")
            continue
        print(f"{k}: running", flush=True)
        rc = run_step(a.pipeline, str(k), from_runner=False) or rc
    return rc


def _fit(a: argparse.Namespace) -> int:
    """``kvt fit P`` (the pipeline's stats + fit nodes, :func:`_kind`) or ``kvt fit --pair P --map M --stage1-only
    --nu 2,4,8`` (a stage-1 nu sweep of that map's recipe, :func:`kvt.fit.nu_sweep`)."""
    if not a.stage1_only:
        if a.pipeline is None or a.nu is not None or a.pair is not None:
            raise SystemExit("kvt fit: give a pipeline, or --pair P --map M --stage1-only --nu N,N,...")
        return _kind(a)
    if a.pipeline is not None or None in (a.pair, a.map, a.nu):
        raise SystemExit("kvt fit --stage1-only needs --pair, --map and --nu (and no pipeline)")
    nus = tuple(int(x) for x in a.nu.split(","))
    from kvt.perf import perf_degree

    _relaunch(perf_degree(a.pair, map_name=a.map, preset=None))   # the fit node's training layout, as planned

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
        png = paths.hot(paths.run_plot_rel(pipe.name, name, a.phase, "png"))
        if a.redraw:
            from kvt.analysis.plot import draw

            if not png.with_suffix(".csv").exists():
                print(f"{png.with_suffix('.csv')}: no CSV yet (draw without --redraw first)")
                rc = 1
                continue
            draw(png.with_suffix(".csv"), png)
        else:
            plot_body(ctx, name, a.phase).draw(record=False)
        print(png)
        if a.export is not None:
            for src in (png, png.with_suffix(".csv")):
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
    table = build_table(body.cfg, ctx.pipeline, phase=a.phase, inputs=inputs)
    print(f"{table.title}  [{name}, {a.phase}]")
    for line in compare(table, inputs, base=a.base, evals=a.evals or (), arms=a.arms or ()):
        print(line)
    return 0


def _weights(a: argparse.Namespace) -> int:
    """Fetch the pinned weights of one model, or of every ``weights`` node of a pipeline's DAG (serially)."""
    from kvt.config.load import load_model
    from kvt.pipeline.steps import fetch_weights

    if a.model is not None:
        names = [a.model]
    else:
        from kvt.pipeline.dag import load_context, plan

        names = [str(n.spec.args["model"]) for n in plan(load_context(a.pipeline)).steps.values()
                 if n.key.kind == "weights"]
    for name in names:
        print(f"{name}: {fetch_weights(load_model(name))}", flush=True)
    return 0


def _push(a: argparse.Namespace) -> int:
    from kvt.store.sync import push

    print(f"push: {push(a.relpaths or None)} files")
    return 0


def _restore(a: argparse.Namespace) -> int:
    if a.pipeline is not None:
        from kvt.pipeline.dag import load_context, plan
        from kvt.pipeline.runner import restore_pipeline

        rep = restore_pipeline(plan(load_context(a.pipeline)))
    else:
        from kvt.store.sync import restore_report

        rep = restore_report(a.relpaths)
    print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} skipped")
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

        path = load.config_root() / "pipelines" / f"{name}.toml"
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
    if a.speed_of is not None:              # a pipeline's [speed] (moments_device, tensor_parallel, prefill_chunk ...)
        from kvt.config.load import load_pipeline

        speed = load_pipeline(a.speed_of).speed
    if a.stage != "loop" and not launched():   # tensor parallel: every rank runs perf, rank 0 prints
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


def _bench(a: argparse.Namespace) -> int:
    from kvt.bench import bench

    print(json.dumps(bench(a.pair, a.map, a.eval), indent=1, sort_keys=True, default=str))
    return 0


def _migrate(a: argparse.Namespace) -> int:
    from kvt.migrate.cli import main as migrate_main

    return migrate_main(a.args)


# ------------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvt", description="Cross-model KV-cache transfer toolkit.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def cmd(name: str, handler: Handler, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(handler=handler)
        return sp

    sp = cmd("run", _run, "Build the DAG of a pipeline and run it (resumable).")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--plan", action="store_true", help="build and check the DAG on CPU, diff the frozen plan, run "
                    "nothing")
    sp.add_argument("--gpus", metavar="NxGB", help="with --plan: plan for N GPUs of GB each (e.g. 2x288) instead of "
                    "this host's")
    sp.add_argument("--replan", action="store_true",
                    help="accept a plan that differs from the frozen plan.json (with --only: write the full plan)")
    sp.add_argument("--takeover", action="store_true", help="take over this pipeline's claim from another pod "
                    "(and ignore other pipelines' claims on its outputs)")
    sp.add_argument("--only", action="append", default=[], metavar="KIND",
                    help="run only these step kinds and their dependencies (repeatable)")
    sp.add_argument("--no-restore", action="store_true", help="skip the restore before running")

    sp = cmd("status", _status, "Show the DAG, running steps and GPU use.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--json", action="store_true")

    sp = cmd("stop", _stop, "Stop running steps matching a glob.")
    sp.add_argument("pattern", help="step-key or kind glob ('*' also stops the runner)")
    mode = sp.add_mutually_exclusive_group(required=True)
    mode.add_argument("--finalize", dest="mode", action="store_const", const="finalize",
                      help="keep the best checkpoint and finish")
    mode.add_argument("--pause", dest="mode", action="store_const", const="pause", help="exit, keep resume state")

    sp = cmd("step", _step, "Run one DAG step (claims the pipeline and pushes, unless launched by the runner).")
    sp.add_argument("step_key", help="<kind>-<logical id>, as kvt run --plan lists it")
    sp.add_argument("--pipeline", type=Path, required=True, help="pipeline TOML")
    sp.add_argument("--from-runner", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--gpus", metavar="NxGB", help=argparse.SUPPRESS)   # the runner's GPUs (see runner.step_command)

    sp = cmd("fit", _fit, "Run the stats and fit steps of a pipeline by hand, or a stage-1 nu sweep of one map.")
    sp.add_argument("pipeline", type=Path, nargs="?", help="pipeline TOML")
    sp.add_argument("--match", default="*", help="glob on the step's logical id (e.g. '<source>__<receiver>/*')")
    sp.add_argument("--stage1-only", action="store_true",
                    help="nu sweep: stage 1 of --map at every --nu from one moments pass, scored by the held-out "
                         "boundary NLL + NRMSE on its select docs (table + knee plot under stats/<pair>/<stats_key>/)")
    sp.add_argument("--pair", help="the pair (with --stage1-only)")
    sp.add_argument("--map", help="the pair's reldepth_ridge map whose recipe is swept (with --stage1-only)")
    sp.add_argument("--nu", help="comma-separated nu values, e.g. 2,4,8,16 (with --stage1-only)")

    for name, help_ in (("answers", "Generate the answer sets of a pipeline by hand."),
                        ("eval", "Run the native and mapped / control eval steps of a pipeline by hand."),
                        ("score", "Run the score steps of a pipeline by hand.")):
        sp = cmd(name, _kind, help_)
        sp.add_argument("pipeline", type=Path, help="pipeline TOML")
        sp.add_argument("--match", default="*", help="glob on the step's logical id (e.g. '<source>__<receiver>/*')")

    sp = cmd("plot", _plot, "Draw a pipeline's plots over the results that exist (read-only), or --redraw from CSV.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("plot", nargs="?", help="a [[plots]] name (default: every plot)")
    sp.add_argument("--phase", choices=("screen", "full"), default="full")
    sp.add_argument("--redraw", action="store_true", help="re-render the PNG from its CSV only (~1 s)")
    sp.add_argument("--export", nargs="?", const="final_plots", default=None, metavar="DIR",
                    help="also copy PNG + CSV to <durable>/DIR (default final_plots)")

    sp = cmd("compare", _compare, "Per eval: n, mean [95%% CI] per arm, paired difference vs --base (* = CI excludes 0).")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--plot", help="the [[plots]] entry whose pairs / arms to compare (default: the first)")
    sp.add_argument("--phase", choices=("screen", "full"), default="full")
    sp.add_argument("--evals", nargs="*", help="eval id globs")
    sp.add_argument("--arms", nargs="*", help="arm key / label globs")
    sp.add_argument("--base", help="base arm key / label glob (default: the receiver native)")

    sp = cmd("weights", _weights, "Download pinned model weights into their own HF caches.")
    target = sp.add_mutually_exclusive_group(required=True)
    target.add_argument("--pipeline", type=Path)
    target.add_argument("--model")

    sp = cmd("push", _push, "Mirror hot to durable (single writer, never deletes or truncates).")
    sp.add_argument("relpaths", nargs="*", help="relpaths to push (default: everything changed)")

    sp = cmd("restore", _restore, "Copy durable artifacts to hot (serial reader, never deletes).")
    sp.add_argument("relpaths", nargs="*")
    sp.add_argument("--pipeline", type=Path, help="restore what this pipeline's DAG needs")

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

    sp = cmd("bench", _bench, "Prefill-speedup benchmark of a mapped arm (rule 6).")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--map", required=True)
    sp.add_argument("--eval", required=True)

    sp = cmd("migrate", _migrate, "One-time migration of legacy artifacts (kvt/migrate/cli.py).")
    sp.add_argument("args", nargs=argparse.REMAINDER)
    return p


COMPILE_CACHE = "inductor"
"""``<hot>/_hot/inductor``: torch Inductor's compile cache (Triton kernels under it), one per pod."""


def _compile_cache() -> None:
    """Point torch's Inductor compile cache (and so Triton's) at hot disk instead of its /tmp default. Every
    ``kvt`` process and the step processes it launches (they inherit the variable) then reuse the compiled decode and
    fused prefill graphs that any earlier process of the pod built, also after /tmp is wiped. This sets the location
    only (no kvt knob is read): compiled code is the same wherever it is stored. Skipped when ``KVT_HOT`` is unset."""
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
