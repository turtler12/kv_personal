from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest


SUBJECT = Path("/private/tmp/p_direct_map_training_actual_preflight_20261006.py")


def load() -> Any:
    spec = importlib.util.spec_from_file_location("p_training_preflight_test", SUBJECT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def review(
    subject: Any, builder: Path, test: Path, builder_raw: bytes, test_raw: bytes
) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-direct-map-quality-training-component-code-review/v1",
        "verdict": "APPROVE_IN_MEMORY_ONE_ARM_TRAINING_BUILDER",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            builder.name: subject.binding(builder_raw, builder),
            test.name: subject.binding(test_raw, test),
        },
        **dict.fromkeys(subject.FLAGS, False),
    }


def write_fixture(
    subject: Any, tmp_path: Path, builder_raw: bytes
) -> tuple[Path, Path, Path]:
    builder = tmp_path / "build_training_bundle.py"
    test = tmp_path / "test_build_training_bundle.py"
    receipt = tmp_path / "builder-code-review-v1.json"
    test_raw = b"TESTED = True\n"
    builder.write_bytes(builder_raw)
    test.write_bytes(test_raw)
    receipt.write_text(
        json.dumps(
            review(subject, builder, test, builder_raw, test_raw), sort_keys=True
        )
    )
    return builder, test, receipt


def test_actual_reviewed_builder_compiles_only_cached_reviewed_bytes() -> None:
    subject = load()
    builder = subject.load_reviewed_builder()
    assert callable(builder.fixed_files)
    assert callable(builder.build_payload)


def test_invalid_review_never_executes_builder(tmp_path: Path) -> None:
    subject = load()
    marker = tmp_path / "executed"
    raw = f"open({str(marker)!r}, 'w').write('bad')\n".encode()
    builder, test, receipt = write_fixture(subject, tmp_path, raw)
    value = json.loads(receipt.read_text())
    value["files"][builder.name]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(value, sort_keys=True))
    with pytest.raises(RuntimeError, match="reviewed builder"):
        subject.load_reviewed_builder(builder, test, receipt)
    assert not marker.exists()


def test_same_size_replacement_before_compile_never_executes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    subject = load()
    marker = tmp_path / "executed"
    replacement = f"open({str(marker)!r}, 'w').write('bad')\n".encode()
    original = b"VALUE = 1\n" + b" " * (len(replacement) - len(b"VALUE = 1\n"))
    assert len(original) == len(replacement)
    builder, test, receipt = write_fixture(subject, tmp_path, original)
    replacement_path = tmp_path / "replacement.py"
    replacement_path.write_bytes(replacement)
    original_snapshot = subject.snapshot_regular

    def swapping_snapshot(path: Path):
        observed = original_snapshot(path)
        if path == receipt:
            os.replace(replacement_path, builder)
        return observed

    monkeypatch.setattr(subject, "snapshot_regular", swapping_snapshot)
    with pytest.raises(RuntimeError, match="changed before compilation"):
        subject.load_reviewed_builder(builder, test, receipt)
    assert not marker.exists()
