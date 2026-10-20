"""``kvt migrate`` entry points (wired from ``kvt/cli.py``; also ``python -m kvt.migrate.cli``):

    kvt migrate plan|apply|verify [--only maps,answers,stats,traces,controls,results,scores] [--manifest PATH]
                                  [--no-mirror]
    kvt migrate gate --old-python <tf-4.57 venv>/bin/python --kvt-ref <old code dir> [--old-hf-home DIR]
                     [--plots a,b] [--manifest PATH]

``plan`` / ``apply`` / ``verify``: :func:`kvt.migrate.driver.run` (reports under ``<hot>/migration/``; the push writer
mirrors them and the migrated artifacts to durable). ``gate``: :func:`kvt.migrate.gate.run_gate`, the bitwise
plot-table gate (old collector in its own process vs the new reader). Exit code 1 when any entry errored / the gate
failed.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvt migrate", description="One-time migration of legacy artifacts.")
    p.add_argument("action", choices=("plan", "apply", "verify", "gate"))
    p.add_argument("--only", help="comma list of kinds (default: all, in dependency order)")
    p.add_argument("--manifest", type=Path, help="migration manifest (default: kvt/migrate/legacy.toml)")
    p.add_argument("--no-mirror", action="store_true", help="read the legacy root in place (no hot mirror copies)")
    p.add_argument("--old-python", type=Path, help="gate: the old (transformers 4.57) venv's python")
    p.add_argument("--kvt-ref", type=Path, help="gate: the old code directory (~/kvt_ref)")
    p.add_argument("--plots", help="gate: comma list of plot names (default: every plot of record)")
    p.add_argument("--old-hf-home", type=Path, help="gate: HF_HOME of the old bench loaders (datasets + kvt-raw)")
    return p


def handle(args: Any) -> int:
    """Run a parsed ``kvt migrate`` command (``kvt/cli.py`` passes its namespace: ``action``, ``only`` and, when its
    parser declares them, the options of :func:`parser`)."""
    from kvt.migrate import driver
    from kvt.migrate.spec import load_manifest

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    man = load_manifest(getattr(args, "manifest", None))
    if args.action == "gate":
        from kvt.migrate import gate

        if not getattr(args, "old_python", None) or not getattr(args, "kvt_ref", None):
            raise SystemExit("kvt migrate gate needs --old-python and --kvt-ref")
        res = driver.PodResolver()

        def items_of(spec: Any) -> Any:
            from kvt.analysis.results import item_list_of

            return item_list_of(res.items(spec, "eval"))

        plots = None if not getattr(args, "plots", None) else args.plots.split(",")
        from kvt import paths

        legacy = driver.LegacyFiles(man.legacy_root, paths.hot_only() / "legacy")
        hf_home = getattr(args, "old_hf_home", None)
        summary = gate.run_gate(man, old_python=args.old_python, kvt_ref=args.kvt_ref, items_of=items_of,
                                bench_version=lambda b: res.bench(b)[0], plots=plots,
                                fetch=lambda pattern: [legacy.file(rel) for rel in legacy.glob(pattern)],
                                extra_env={"HF_HOME": str(hf_home), "HF_DATASETS_OFFLINE": "1"} if hf_home else None)
        print({k: v for k, v in summary.items()})
        return 0 if summary.get("passed") else 1
    only = None if not args.only else [k.strip() for k in args.only.split(",") if k.strip()]
    reports = driver.run(args.action, only, manifest=man, mirror=not getattr(args, "no_mirror", False))
    print(driver.summary(reports))
    return 1 if any(e.get("status") == "error" for es in reports.values() for e in es) else 0


def main(argv: Sequence[str] | None = None) -> int:
    return handle(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
