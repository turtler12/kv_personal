"""Publish the repaired CPU-only paired-source comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
PUBLISHER_SHA256 = "e16dc617808328f83ecc4594dcff0e7be750b275af58b4f0eb42de71ee53db87"
PUBLISHER_BYTES = 10864
ADAPTER_SHA256 = "b54e71745dbb1bd3ef6d740491a54871102e68e8e163681438843560aaade65c"
ADAPTER_BYTES = 3608


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_file(path: Path, digest: str, size: int, label: str) -> None:
    if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
        raise ValueError(f"approved {label} changed")


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_comparison(retrieved_root: Path, output: Path, *, run_version: int = 2) -> dict[str, Any]:
    """Reuse the frozen publisher and inject only the reviewed compatibility adapter."""
    publisher_path = HERE / "run_comparison.py"
    adapter_path = HERE / "compare_arms_v2.py"
    _validate_file(
        publisher_path, PUBLISHER_SHA256, PUBLISHER_BYTES, "comparison publisher",
    )
    _validate_file(
        adapter_path, ADAPTER_SHA256, ADAPTER_BYTES, "compatibility adapter",
    )
    publisher = _load("paired_source_frozen_comparison_publisher", publisher_path)
    compatibility = _load("paired_source_comparison_compatibility", adapter_path)
    return publisher.run_comparison(
        retrieved_root, output, run_version=run_version,
        compare_fn=compatibility.compare_arms,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieved-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    result = run_comparison(
        args.retrieved_root, args.output, run_version=args.run_version,
    )
    print(json.dumps({
        "output": str(args.output.resolve()),
        "advance_larger_development": result.get("advance_larger_development"),
        "quality_certified": False,
        "promotion_allowed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = ["run_comparison"]
