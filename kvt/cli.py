"""``kvt run|status|stop|step|weights|answers|fit|eval|score|plot|push|restore|smoke|bench|migrate``.

Skeleton: argparse parses every subcommand, and each handler imports its owning module only when it runs, so
``kvt --help`` stays cheap and loads no torch. Handlers whose owner exposes a matching entry point call it. The rest
raise :class:`NotImplementedError` naming the owner, until phase 3 wires them (fit / eval / score / weights /
answers / DAG-driven restore) or agent K lands ``kvt/migrate``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

Handler = Callable[[argparse.Namespace], int]


def _todo(what: str, owner: str) -> Handler:
    def handler(_: argparse.Namespace) -> int:
        raise NotImplementedError(f"kvt {what}: not wired yet (owner: {owner})")
    return handler


# ------------------------------------------------------------------------------------------------- handlers
def _run(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import run

    return run(a.pipeline, plan_only=a.plan, takeover=a.takeover)


def _status(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import status

    return status(a.pipeline, as_json=a.json)


def _stop(a: argparse.Namespace) -> int:
    from kvt.pipeline.runner import stop

    return stop(a.pattern, mode=a.mode)


def _step(a: argparse.Namespace) -> int:
    from kvt.pipeline.steps import run_step

    return run_step(a.step_key)


def _fit(a: argparse.Namespace) -> int:
    from kvt.config.load import load_pair
    from kvt.fit import fit

    pair = load_pair(a.pair)
    print(fit(pair, a.map, speed=pair.speed))
    return 0


def _plot(a: argparse.Namespace) -> int:
    from kvt import paths
    from kvt.analysis.plot import plot
    from kvt.config.load import load_pipeline

    pipe = load_pipeline(a.pipeline)
    for cfg in pipe.plots:
        out = paths.hot(paths.run_plot_rel(pipe.name, cfg.name, a.phase))
        print(plot(cfg, pipe, phase=a.phase, out=out))
    return 0


def _push(a: argparse.Namespace) -> int:
    from kvt.store.sync import push

    return push(a.relpaths or None)


def _restore(a: argparse.Namespace) -> int:
    if a.pipeline is not None:
        raise NotImplementedError("kvt restore --pipeline: DAG-driven restore is wired in phase 3")
    from kvt.store.sync import restore

    return restore(a.relpaths)


def _smoke(a: argparse.Namespace) -> int:
    import json

    from kvt.smoke import smoke_model

    print(json.dumps(smoke_model(a.model), indent=1, sort_keys=True, default=str))
    return 0


def _bench(a: argparse.Namespace) -> int:
    import json

    from kvt.bench import bench

    print(json.dumps(bench(a.pair, a.map, a.eval), indent=1, sort_keys=True, default=str))
    return 0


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
    sp.add_argument("--plan", action="store_true", help="build and check the DAG on CPU, run nothing")
    sp.add_argument("--takeover", action="store_true", help="take over the WRITER of another pod")

    sp = cmd("status", _status, "Show the DAG, running steps, GPU use and ETA.")
    sp.add_argument("pipeline", type=Path, help="pipeline TOML")
    sp.add_argument("--json", action="store_true")

    sp = cmd("stop", _stop, "Stop running steps matching a glob.")
    sp.add_argument("pattern", help="step-key glob")
    mode = sp.add_mutually_exclusive_group(required=True)
    mode.add_argument("--finalize", dest="mode", action="store_const", const="finalize",
                      help="keep the best checkpoint and finish")
    mode.add_argument("--pause", dest="mode", action="store_const", const="pause", help="exit, keep resume state")

    sp = cmd("step", _step, "Run one DAG step (the runner's subprocess entry point).")
    sp.add_argument("step_key", help="<kind>-<hash16>")

    sp = cmd("weights", _todo("weights", "phase 3 (pod_setup weight download)"),
             "Download pinned model weights into their hot caches.")
    target = sp.add_mutually_exclusive_group(required=True)
    target.add_argument("--pipeline", type=Path)
    target.add_argument("--model")

    sp = cmd("answers", _todo("answers", "phase 3 (wiring of kvt/gen/answers.py and kvt/gen/parity.py)"),
             "Build / extend answer sets, or write the OpenRouter parity report.")
    sp.add_argument("action", choices=("build", "parity"))
    sp.add_argument("--pair", required=True)
    sp.add_argument("--n", type=int)

    sp = cmd("fit", _fit, "Fit one named map of a pair (stage 1 -> stage 2 -> SlotMap + record).")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--map", required=True)

    sp = cmd("eval", _todo("eval", "phase 3 (wiring of kvt/evals/run.py)"), "Run one eval for one arm of a pair.")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--arm", required=True, help="native:|qonly:|map:|control:<name>")
    sp.add_argument("--eval", required=True)
    sp.add_argument("--phase", choices=("screen", "full"), default="full")

    sp = cmd("score", _todo("score", "phase 3 (wiring of kvt/scoring)"), "Score the rows of one result file.")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--arm", required=True)
    sp.add_argument("--eval", required=True)

    sp = cmd("plot", _plot, "Render the plots of a pipeline.")
    sp.add_argument("--pipeline", type=Path, required=True)
    sp.add_argument("--phase", choices=("screen", "full"), default="full")

    sp = cmd("push", _push, "Mirror hot to durable (single writer, never deletes).")
    sp.add_argument("relpaths", nargs="*", help="relpaths to push (default: everything changed)")

    sp = cmd("restore", _restore, "Copy durable artifacts to hot (serial reader, never deletes).")
    sp.add_argument("relpaths", nargs="*")
    sp.add_argument("--pipeline", type=Path, help="restore what this pipeline's DAG needs")

    sp = cmd("smoke", _smoke, "GPU smoke of one model.")
    sp.add_argument("--model", required=True)

    sp = cmd("bench", _bench, "Prefill-speedup benchmark of a mapped arm (rule 6).")
    sp.add_argument("--pair", required=True)
    sp.add_argument("--map", required=True)
    sp.add_argument("--eval", required=True)

    sp = cmd("migrate", _todo("migrate", "agent K (kvt/migrate)"), "One-time migration of legacy artifacts.")
    sp.add_argument("action", choices=("plan", "apply", "verify"))
    sp.add_argument("--only", help="comma list: maps,answers,stats,traces,controls,results,scores")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch to the subcommand; return the process exit code."""
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
