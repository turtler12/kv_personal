#!/usr/bin/env python3
"""Run the reviewed metadata preflight with the additive helper-order driver."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
MAPPER = ROOT / "actual_metadata_preflight_v2.py"
MAPPER_TEST = ROOT / "test_actual_metadata_preflight_v2.py"
MAPPER_REVIEW = ROOT / "actual-metadata-preflight-code-review-v2.json"
MAPPER_SHA256 = "d21e647e511538e21f91a4e901456504264cc3ebb61dcba2b2cf26449c69a1be"
MAPPER_TEST_SHA256 = "bba330b77818dd69213c548c55f1ce0141db7a866cab7df123d51fa8a78b21b1"
DRIVER = ROOT / "training_phase_v2.py"
DRIVER_TEST = ROOT / "test_training_phase_v2.py"
DRIVER_SHA256 = "c2531c27478c43cbbfc30cf9f82b02ed974aa0eddb21fa3000c4e887b6f36a4b"
DRIVER_TEST_SHA256 = "d9f41f759c06442746df9665d7a7cacde8525d4303833c25f2e48912753c74b5"
PRODUCER_REVIEW = ROOT / "producer-code-review-v2.json"
MAIN_REVIEW = ROOT / "training-code-review-v2.json"
V2_FAILURE = ROOT / "actual-metadata-preflight-v2-failure.json"
V2_FAILURE_SHA256 = "d5dfb23c9d2def734a0b94386aebbbb2f3c2a136186cc26783f3a5cf30fff688"
FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
CODE_NAMES = (
    "training_phase.py",
    "bounded_launcher.py",
    "collect_training.py",
    "dispatch_training.py",
)


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def snapshot(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("regular reviewed input required")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
    finally:
        os.close(descriptor)

    def identity(row: os.stat_result) -> tuple[int, int, int, int]:
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise RuntimeError("reviewed input changed during same-FD read")
    return raw


def load_mapper() -> ModuleType:
    bootstrap = ModuleType("direct_map_actual_metadata_preflight_v3_bootstrap")
    bootstrap.__file__ = str(MAPPER)
    mapper_raw = snapshot(MAPPER)
    test_raw = snapshot(MAPPER_TEST)
    review_raw = snapshot(MAPPER_REVIEW)
    review = json.loads(review_raw)
    if (
        hashlib.sha256(mapper_raw).hexdigest() != MAPPER_SHA256
        or hashlib.sha256(test_raw).hexdigest() != MAPPER_TEST_SHA256
        or set(review)
        != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-component-code-review/v1"
        or review.get("verdict") != "APPROVE_EXACT_ROSTER_METADATA_LOCAL_MAPPING"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or review.get("files")
        != {
            MAPPER.name: _binding(mapper_raw, MAPPER),
            MAPPER_TEST.name: _binding(test_raw, MAPPER_TEST),
        }
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise RuntimeError("exact reviewed v2 metadata mapper is absent")
    exec(compile(mapper_raw, str(MAPPER), "exec"), bootstrap.__dict__)
    return bootstrap


def reviewed_v2_code(base: ModuleType, builder: Any, fixed: Mapping[str, bytes]):
    if not MAIN_REVIEW.is_file():
        raise RuntimeError("reviewed additive training driver receipt is absent")
    review = json.loads(base.read_regular(MAIN_REVIEW))
    producer_review = json.loads(base.read_regular(PRODUCER_REVIEW))
    code = {
        "training_phase.py": base.read_regular(DRIVER),
        **{
            name: base.read_regular(ROOT / name)
            for name in CODE_NAMES
            if name != "training_phase.py"
        },
    }
    if (
        hashlib.sha256(code["training_phase.py"]).hexdigest() != DRIVER_SHA256
        or hashlib.sha256(base.read_regular(DRIVER_TEST)).hexdigest()
        != DRIVER_TEST_SHA256
        or set(producer_review)
        != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or producer_review.get("schema")
        != "qwen-granite-direct-map-quality-training-component-code-review/v1"
        or producer_review.get("verdict")
        != "APPROVE_VERIFIED_DEPENDENCY_ORDER_TRAINING_PRODUCER_V2"
        or producer_review.get("approved") is not True
        or producer_review.get("files")
        != {
            DRIVER.name: _binding(code["training_phase.py"], DRIVER),
            DRIVER_TEST.name: _binding(base.read_regular(DRIVER_TEST), DRIVER_TEST),
        }
        or any(producer_review.get(key) is not False for key in FLAGS)
        or set(review)
        != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != set(code) | set(builder.REQUIRED_LOCAL_CODE)
        or review["files"]["training_phase.py"]
        != _binding(code["training_phase.py"], DRIVER)
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise RuntimeError("exact reviewed additive training driver is absent")
    roles = {"driver": "training_phase.py", "launcher": "bounded_launcher.py"}
    builder._validate_reviewed_code(code, roles, review, fixed)
    return code, roles, review


def main() -> None:
    mapper = load_mapper()
    base = mapper.load_frozen_preflight()
    mapper.install_roster_mapping(base)
    failure_raw = base.read_regular(V2_FAILURE)
    failure = json.loads(failure_raw)
    if (
        hashlib.sha256(failure_raw).hexdigest() != V2_FAILURE_SHA256
        or failure.get("schema")
        != "qwen-granite-direct-map-quality-local-preflight-v2-failure/v1"
        or failure.get("verdict") != "FAIL_REVIEWED_HELPER_IMPORT_ORDER"
        or failure.get("code", {}).get("sha256") != MAPPER_SHA256
        or failure.get("tensor_values_loaded") != 0
        or failure.get("tensor_files_hashed") != 0
        or failure.get("gpu_started") is not False
    ):
        raise RuntimeError("v2 helper-order failure evidence changed")
    base.CODE_REVIEW = MAIN_REVIEW
    base.require_review = lambda builder, fixed: reviewed_v2_code(base, builder, fixed)
    base.main()


if __name__ == "__main__":
    main()
