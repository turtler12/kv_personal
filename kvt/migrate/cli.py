"""``kvt migrate`` entry points (``python -m kvt.migrate.cli`` until ``kvt/cli.py`` wires it):

    kvt migrate plan|apply|verify [--only answers,maps,stats,traces,controls,results,scores] [--manifest PATH]
                                  [--no-mirror]
    kvt migrate spot [--manifest PATH]

:func:`kvt.migrate.driver.run`: reports under ``<hot>/migration/`` (the push writer mirrors them and the migrated
artifacts to durable). ``spot`` = the spot-check of the manifest's plot numbers of record (SPEC section 10). Exit code
1 when any entry errored.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvt migrate", description="One-time migration of legacy artifacts.")
    p.add_argument("action", choices=("plan", "apply", "verify", "spot"))
    p.add_argument("--only", help="comma list of kinds (default: all, in dependency order)")
    p.add_argument("--manifest", type=Path, help="migration manifest (default: kvt/migrate/legacy.toml)")
    p.add_argument("--no-mirror", action="store_true", help="read the legacy root in place (no hot mirror copies)")
    return p


def handle(args: Any) -> int:
    """Run a parsed ``kvt migrate`` command (``action``, ``only`` and, when declared, the options of :func:`parser`)."""
    from kvt.migrate import driver
    from kvt.migrate.spec import load_manifest

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    only = [k.strip() for k in args.only.split(",") if k.strip()] if getattr(args, "only", None) else None
    reports = driver.run(args.action, only, manifest=load_manifest(getattr(args, "manifest", None)),
                         mirror=not getattr(args, "no_mirror", False))
    print(driver.summary(reports))
    return 1 if any(e.get("status") == "error" for es in reports.values() for e in es) else 0


def main(argv: Sequence[str] | None = None) -> int:
    return handle(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
