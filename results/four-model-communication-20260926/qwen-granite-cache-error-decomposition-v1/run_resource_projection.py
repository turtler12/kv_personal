"""Reproduce the accepted-E metadata-only resource projection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

import project_resources

HERE = Path(__file__).resolve().parent
EVALUATION = HERE.parent / "qwen-granite-direct-map-quality-v1" / "evaluation-v1"
INPUTS = {
    "config": (
        "protocol-gh200-v1.json",
        "a13b1feeefe404136c70011f5438624a05c29ce1fa66831f3e9cd9c37a631393",
    ),
    "data": (
        "upload-v1/data.json",
        "27e09c16c59ebe45b5c342fe08df9ee90cbbfc8a40dfde15a815f2bc818e7012",
    ),
    "acceptance": (
        "evaluation-independent-acceptance-v1.json",
        "cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4",
    ),
    "comparison": (
        "comparison-v1.json",
        "84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e",
    ),
    "comparison_review": (
        "comparison-independent-review-v1.json",
        "4965aad872f18d9b3fe77c4d17fdccaf057900eadd0cf7ecd99a3b67bafc1cd9",
    ),
    "result": (
        "retrieved-evaluation-v1/run-v1/result.json",
        "f264b85d2234128e358f48d816a981016b0045b4b4a39499d2075a7f81480d83",
    ),
    "native_manifest": (
        "retrieved-evaluation-v1/run-v1/native/references.json",
        "1c2389eb4c994fac5dbd26b2406d8236d25928324ff82115b3edb9cd1f8a9e8c",
    ),
    "resources": (
        "retrieved-evaluation-v1/run-v1/resources.jsonl",
        "a50cdfdc3585c312a513742c37580c9b0b3b98e7bde5f0eccd779df948c68338",
    ),
}


class ProjectionRunError(RuntimeError):
    """Raised when accepted metadata cannot reproduce the projection."""


def _read_bound(path: Path, expected_sha256: str) -> tuple[bytes, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ProjectionRunError(f"projection input is not regular: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)

        def identity(value: os.stat_result) -> tuple[int, int, int]:
            return value.st_dev, value.st_ino, value.st_size

        digest = hashlib.sha256(raw).hexdigest()
        if (
            identity(before) != identity(after)
            or identity(after) != identity(path.lstat())
            or len(raw) != after.st_size
            or digest != expected_sha256
        ):
            raise ProjectionRunError(f"projection input binding changed: {path}")
        return raw, {"path": str(path), "bytes": len(raw), "sha256": digest}
    finally:
        os.close(descriptor)


def _decode_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProjectionRunError(f"{label} is not JSON") from error
    if not isinstance(value, dict):
        raise ProjectionRunError(f"{label} is not an object")
    return value


def build_projection(
    evaluation_root: Path = EVALUATION,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read only the eight accepted metadata files and reproduce the projection."""

    raw_inputs: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    for label, (relative, sha256) in INPUTS.items():
        raw_inputs[label], bindings[label] = _read_bound(
            evaluation_root / relative, sha256
        )
    decoded = {
        label: _decode_object(raw_inputs[label], label)
        for label in INPUTS
        if label != "resources"
    }
    resources = []
    for index, raw_line in enumerate(raw_inputs["resources"].splitlines()):
        row = _decode_object(raw_line, f"resources[{index}]")
        resources.append(row)

    config = decoded["config"]
    acceptance = decoded["acceptance"]
    review = decoded["comparison_review"]
    result = decoded["result"]
    projection = project_resources.project_resources(
        config=config,
        config_binding=acceptance["config"],
        data=decoded["data"],
        data_binding=config["data"],
        acceptance=acceptance,
        acceptance_binding=review["evaluation_acceptance"],
        comparison=decoded["comparison"],
        comparison_binding=review["comparison"],
        comparison_review=review,
        result=result,
        result_binding=acceptance["result"],
        native_manifest=decoded["native_manifest"],
        native_manifest_binding=result["native_references"],
        resources=resources,
        resources_binding=result["resources"],
    )
    source_raw, source_binding = _read_bound(
        HERE / "project_resources.py",
        "e67a70c8d740da8a8b1eed8116dc3e6b4c252f9ffa3c489c24ad85bb11dd2313",
    )
    if not source_raw:
        raise ProjectionRunError("projection source is empty")
    input_record = {
        "schema": "qwen-granite-cache-error-decomposition-resource-inputs/v1",
        "inputs": bindings,
        "projector": source_binding,
        "metadata_files_read": len(bindings),
        "tensor_files_read": 0,
        "tensor_files_hashed": 0,
        "network_used": False,
        "gpu_used": False,
    }
    return projection, input_record


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def write_projection(output_root: Path = HERE) -> tuple[Path, Path]:
    projection, inputs = build_projection()
    paths = (
        output_root / "resource-projection-v1.json",
        output_root / "resource-projection-inputs-v1.json",
    )
    for path, value in zip(paths, (projection, inputs), strict=True):
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
    return paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=HERE)
    args = parser.parse_args()
    write_projection(args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
