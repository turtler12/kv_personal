"""``kvt run|status|stop|step|plot|weights|push|restore|list|show|smoke|bench|migrate``.

argparse parses every subcommand and each handler imports its module only when it runs, so ``kvt --help`` loads no
torch. Work on artifacts goes through a pipeline: ``kvt run P`` runs its DAG, ``kvt step <key> --pipeline P`` runs one
node by hand (WRITER claim + push included). ``kvt list`` / ``kvt show`` describe the configs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

Handler = Callable[[argparse.Namespace], int]
LIST_KINDS = ("models", "endpoints", "prompts", "evals", "suites", "methods", "controls", "pairs", "pipelines",
              "steps")


# ------------------------------------------------------------------------------------------------- handlers
def _run(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import run

    return run(a.pipeline, plan_only=a.plan, takeover=a.takeover, replan=a.replan, kinds=a.only,
               restore=not a.no_restore)


def _status(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import status

    return status(a.pipeline, as_json=a.json)


def _stop(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import stop

    return stop(a.pattern, mode=a.mode)


def _step(a: argparse.Namespace) -> int:
    from kvt.pipeline.steps import run_step

    return run_step(a.pipeline, a.step_key, from_runner=a.from_runner)


def _plot(a: argparse.Namespace) -> int:
    """One plot of a pipeline: its ``plot-<plot>/<phase>`` step, run by hand."""
    from kvt.pipeline.steps import run_step

    return run_step(a.pipeline, f"plot-{a.plot}/{a.phase}", from_runner=False)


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
    from kvt.smoke import smoke_model

    print(json.dumps(smoke_model(a.model), indent=1, sort_keys=True, default=str))
    return 0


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
    sp.add_argument("--replan", action="store_true", help="accept a plan that differs from the frozen plan.json")
    sp.add_argument("--takeover", action="store_true", help="take over the WRITER of another pod")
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

    sp = cmd("step", _step, "Run one DAG step (claims the WRITER and pushes, unless launched by the runner).")
    sp.add_argument("step_key", help="<kind>-<logical id>, as kvt run --plan lists it")
    sp.add_argument("--pipeline", type=Path, required=True, help="pipeline TOML")
    sp.add_argument("--from-runner", action="store_true", help=argparse.SUPPRESS)

    sp = cmd("plot", _plot, "Draw one plot (pair | ladder) of a pipeline: its plot step, by hand.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("plot", help="a [[plots]] name of the pipeline")
    sp.add_argument("--phase", choices=("screen", "full"), default="full")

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

    sp = cmd("smoke", _smoke, "GPU smoke of one model.")
    sp.add_argument("--model", required=True)

    sp = cmd("bench", _bench, "Prefill-speedup benchmark of a mapped arm (rule 6).")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--map", required=True)
    sp.add_argument("--eval", required=True)

    sp = cmd("migrate", _migrate, "One-time migration of legacy artifacts (kvt/migrate/cli.py).")
    sp.add_argument("args", nargs=argparse.REMAINDER)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch to the subcommand; return the process exit code."""
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
