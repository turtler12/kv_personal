"""Lineage-bound host-only recovery after verified CPU-only natural queue failures."""

import argparse
import importlib.util
import time
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_linked_large import complete_priority


def verify_boundary(root, mode):
    if mode == "large":
        for window in (65536, 131072):
            if read(root / "profiles" / str(window) / "outcome.json")["status"] != "complete":
                raise ValueError("completed earlier window required")
        if (root / "profiles/262144/intent.json").exists():
            raise ValueError("remaining window was already attempted")
    elif mode == "budget":
        if (
            any(root.glob("standalone/*/*/intent.json"))
            or any(root.glob("stock-small/*/intent.json"))
            or any(root.glob("profiles/*/intent.json"))
        ):
            raise ValueError("budget recovery is only allowed before first model intent")
        if not (root / "request-freeze.json").exists() or not (root / "release-intent.json").exists():
            raise ValueError("original immutable cap selection required")
    else:
        raise ValueError("unknown recovery mode")


def run(declaration_path):
    declaration = read(declaration_path)
    config_path, module_path = Path(declaration["config"]), Path(declaration["module"])
    if sha(config_path) != declaration["config_sha256"] or sha(module_path) != declaration["module_sha256"]:
        raise ValueError("recovery physical lineage changed")
    config = read(config_path)
    root = Path(config["output"])
    verify_boundary(root, declaration["mode"])
    save(
        root / "status.json",
        dict(
            stage="waiting_anchor_confirmation_priority",
            recovery=str(declaration_path),
            no_new_model_calls_in_recovery_wait=True,
        ),
    )
    while not complete_priority(Path(declaration["priority_status"])):
        time.sleep(30)
    verify_boundary(root, declaration["mode"])
    spec = importlib.util.spec_from_file_location("natural_cpu_recovery", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.run(config)
    except BaseException as exc:
        save(
            root / "status.json",
            dict(stage="failed", error=repr(exc), recovery=str(declaration_path), automatic_retry=False),
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, required=True)
    run(parser.parse_args().declaration)
