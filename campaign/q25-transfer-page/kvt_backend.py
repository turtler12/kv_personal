"""Thin adapter between the campaign protocol and GPU-specific KVT resources.

The resource factory is intentionally the same ``module:function`` contract used
by ``campaign/q25-full-benchmark/kvt_factory.py``.  In addition to its normal
models/tokenizers/mapper entries it must expose ``performance_backend`` with the
four methods delegated below.  Keeping CUDA code in the deployment resource
module avoids duplicating cache mapping details and makes the campaign testable.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


def _load_full_factory_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "q25-full-benchmark" / "kvt_factory.py"
    spec = importlib.util.spec_from_file_location("q25_full_kvt_factory_shared", path)
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class KVTBackend:
    def __init__(self, args: Any) -> None:
        if args.resource_factory:
            os.environ["Q25_FULL_RESOURCES"] = args.resource_factory
        shared = _load_full_factory_module()
        factory = shared._resource_factory()
        from core import ARMS
        selected = [ARMS[name] for name in args.arms]
        resources = factory(arms=selected, sweep_path=str(args.sweep), provenance={"purpose": "transfer-page"})
        if "performance_backend" not in resources:
            raise RuntimeError(
                "resource factory must return performance_backend for phase-level timing; "
                "see campaign/q25-transfer-page/README.md"
            )
        self.impl = resources["performance_backend"]
        self.shared_factory_path = str(Path(shared.__file__).resolve())

    def metadata(self):
        value = dict(self.impl.metadata())
        value["shared_q25_factory"] = self.shared_factory_path
        return value

    def feasibility(self, arm, context_length, config):
        return self.impl.feasibility(arm, context_length, config)

    def prepare(self, arm, context_length, config):
        return self.impl.prepare(arm, context_length, config)

    def measure(self, arm, context_length, config):
        return self.impl.measure(arm, context_length, config)

    def close(self):
        return self.impl.close()


def create_backend(args: Any) -> KVTBackend:
    return KVTBackend(args)
