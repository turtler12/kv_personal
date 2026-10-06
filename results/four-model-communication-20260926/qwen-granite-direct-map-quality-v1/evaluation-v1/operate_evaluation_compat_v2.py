"""Reviewed run-only compatibility for the frozen evaluation operator helper order."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from types import ModuleType
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parent
SELF = ROOT / "operate_evaluation_compat_v2.py"
TEST = ROOT / "test_operate_evaluation_compat_v2.py"
REVIEW = ROOT / "operator-compatibility-code-review-v2.json"
ORIGINAL = ROOT / "operate_evaluation.py"
ORIGINAL_TEST = ROOT / "test_operate_evaluation.py"
ORIGINAL_REVIEW = ROOT / "dispatch-code-review-v1.json"
CPU_RECEIPT = ROOT / "root-validate-v1.json"
CPU_STDOUT = ROOT / "root-validate-v1.json.raw.stdout"
CLAIM = ROOT / "operator-compatibility-v2.claim"

ORIGINAL_HELPERS = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
)
SORTED_HELPERS = tuple(sorted(ORIGINAL_HELPERS))
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class Snapshots:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[bytes, tuple[int, int, int, int]]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        path = path.resolve()
        if path not in self._values:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("regular compatibility prerequisite required")
                chunks: list[bytes] = []
                while chunk := os.read(descriptor, 1 << 20):
                    chunks.append(chunk)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            current = path.lstat()
            raw = b"".join(chunks)
            if (
                _identity(before) != _identity(after)
                or _identity(after) != _identity(current)
                or len(raw) != after.st_size
            ):
                raise ValueError("compatibility prerequisite changed during read")
            self._values[path] = raw, _identity(after)
        raw = self._values[path][0]
        return raw, _binding(raw, path)

    def revalidate(self) -> None:
        for path, (_, identity) in self._values.items():
            if _identity(path.lstat()) != identity:
                raise ValueError("compatibility prerequisite changed: " + str(path))


def _object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(label + " must be an object")
    return value


def _same(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and set(left) == {"path", "bytes", "sha256"}
        and left == right
    )


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " flags changed")


def _last_json(raw: bytes, label: str) -> dict[str, Any]:
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError(label + " returned no JSON")
    return _object(lines[-1], label)


def validate_cpu_observation(receipt_raw: bytes, stdout_raw: bytes) -> dict[str, Any]:
    receipt = _object(receipt_raw, "CPU receipt")
    cpu = _last_json(stdout_raw, "CPU validation")
    _false_flags(cpu, "CPU validation")
    if (
        receipt.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-validate-observation/v1"
        or receipt.get("stage") != "validate"
        or receipt.get("returncode") != 0
        or receipt.get("error_type") is not None
        or receipt.get("error") is not None
        or receipt.get("stdout") != stdout_raw.decode("utf-8")
        or cpu.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-cpu-validation/v1"
        or cpu.get("config_sha256") != receipt.get("config_sha256")
        or cpu.get("cpu_validation_passed") is not True
        or cpu.get("evaluation_cases_verified") != 64
        or cpu.get("source_files_statted") != 64
        or cpu.get("checkpoint_files_statted") != 3
        or cpu.get("tensor_values_loaded") != 0
        or cpu.get("imported_helpers") != list(SORTED_HELPERS)
        or set(cpu.get("imported_helpers", ())) != set(ORIGINAL_HELPERS)
        or cpu.get("torch_imported") is not True
        or cpu.get("cuda_initialized") is not False
    ):
        raise ValueError("exact sorted-helper CPU validation is absent")
    return cpu


def _validate_review(
    review: Mapping[str, Any], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    _false_flags(review, "compatibility review")
    files = review.get("files")
    if (
        set(review)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "files",
            "original_operator",
            "original_test",
            "original_review",
            "cpu_receipt",
            "cpu_stdout",
            *FLAGS,
        }
        or review.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-operator-compatibility-review/v2"
        or review.get("verdict") != "APPROVE_SORTED_CPU_HELPER_ORDER_COMPATIBILITY"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review.get("reviewed_by")
        or not isinstance(files, Mapping)
        or set(files) != {SELF.name, TEST.name}
        or not _same(files.get(SELF.name), bindings["self"])
        or not _same(files.get(TEST.name), bindings["test"])
        or not _same(review.get("original_operator"), bindings["original"])
        or not _same(review.get("original_test"), bindings["original_test"])
        or not _same(review.get("original_review"), bindings["original_review"])
        or not _same(review.get("cpu_receipt"), bindings["cpu_receipt"])
        or not _same(review.get("cpu_stdout"), bindings["cpu_stdout"])
    ):
        raise ValueError("exact operator compatibility review is absent")


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short compatibility claim write")
        offset += written


def _publish_claim(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def prepare(
    *, root: Path = ROOT, claim_path: Path | None = CLAIM
) -> tuple[ModuleType, Snapshots]:
    paths = {
        "self": root / SELF.name,
        "test": root / TEST.name,
        "review": root / REVIEW.name,
        "original": root / ORIGINAL.name,
        "original_test": root / ORIGINAL_TEST.name,
        "original_review": root / ORIGINAL_REVIEW.name,
        "cpu_receipt": root / CPU_RECEIPT.name,
        "cpu_stdout": root / CPU_STDOUT.name,
    }
    snapshots = Snapshots()
    cached = {name: snapshots.get(path) for name, path in paths.items()}
    bindings = {name: value[1] for name, value in cached.items()}
    _validate_review(_object(cached["review"][0], "compatibility review"), bindings)
    validate_cpu_observation(cached["cpu_receipt"][0], cached["cpu_stdout"][0])

    original = ModuleType("direct_map_evaluation_operator_compat_v2")
    original.__file__ = str(paths["original"])
    exec(
        compile(cached["original"][0], str(paths["original"]), "exec"),
        original.__dict__,
    )
    if tuple(original.HELPERS) != ORIGINAL_HELPERS:
        raise ValueError("frozen operator helper universe changed")
    setattr(original, "HELPERS", list(SORTED_HELPERS))

    if claim_path is not None:
        claim = {
            "schema": "qwen-granite-direct-map-quality-evaluation-operator-compatibility-claim/v2",
            "stage": "run",
            "original_helper_order": list(ORIGINAL_HELPERS),
            "accepted_cpu_helper_order": list(SORTED_HELPERS),
            "files": {
                name: bindings[name]
                for name in (
                    "self",
                    "test",
                    "review",
                    "original",
                    "original_test",
                    "original_review",
                    "cpu_receipt",
                    "cpu_stdout",
                )
            },
            **FLAGS,
        }
        snapshots.revalidate()
        _publish_claim(claim_path, claim)
    return original, snapshots


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("run",))
    parser.add_argument("--observation", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    original, snapshots = prepare()
    original_act = original._act
    original_publish = original._publish

    def guarded_act(original_snapshots: Any, action: Any) -> Any:
        snapshots.revalidate()
        return original_act(original_snapshots, action)

    def guarded_publish(path: Path, value: Mapping[str, Any]) -> None:
        snapshots.revalidate()
        original_publish(path, value)

    setattr(original, "_act", guarded_act)
    setattr(original, "_publish", guarded_publish)
    forwarded = [args.stage]
    if args.observation is not None:
        forwarded += ["--observation", str(args.observation)]
    original.main(forwarded)
    snapshots.revalidate()


if __name__ == "__main__":
    main(sys.argv[1:])
