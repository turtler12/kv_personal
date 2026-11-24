from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "tools/finalize_local_release.py"
SPEC = importlib.util.spec_from_file_location("finalize_local_release", MODULE)
assert SPEC and SPEC.loader
finalizer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(finalizer)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provider_roots(tmp_path: Path) -> tuple[Path, Path]:
    mapped = tmp_path / "lambda-mixed-mapped"
    native = tmp_path / "h200-preserved"
    (mapped / "shards").mkdir(parents=True)
    (native / "native").mkdir(parents=True)
    (mapped / "base.jsonl").write_text('{"rid":"lambda-base","arm":"mapped"}\n')
    (mapped / "shards" / "lambda.jsonl").write_text('{"rid":"lambda-shard","arm":"mapped"}\n')
    (mapped / "shards" / "h200-evidence.jsonl").write_text(
        '{"rid":"h200-mapped-evidence","arm":"mapped"}\n'
    )
    (native / "native" / "h200-tp2.jsonl").write_text('{"rid":"h200-native","arm":"native"}\n')
    return mapped, native


def test_materializes_directly_from_provider_roots(tmp_path: Path) -> None:
    mapped, native = provider_roots(tmp_path)
    destination = tmp_path / "release"
    receipt = finalizer.finalize_local_release(mapped, native, destination)

    assert (destination / "lambda-mapped/base.jsonl").read_bytes() == (mapped / "base.jsonl").read_bytes()
    assert (destination / "lambda-mapped/shards/lambda.jsonl").read_bytes() == (
        mapped / "shards/lambda.jsonl"
    ).read_bytes()
    assert (destination / "lambda-mapped/shards/h200-evidence.jsonl").read_bytes() == (
        mapped / "shards/h200-evidence.jsonl"
    ).read_bytes()
    assert (destination / "h200-native/native/h200-tp2.jsonl").read_bytes() == (
        native / "native/h200-tp2.jsonl"
    ).read_bytes()
    assert not (destination / "mapped-union").exists()
    assert receipt["network_contact"] is False
    assert json.loads((destination / "RELEASE.json").read_text()) == receipt
    paths = {entry["path"]: entry for entry in receipt["files"]}
    assert paths["lambda-mapped/base.jsonl"]["sha256"] == digest(mapped / "base.jsonl")
    assert paths["h200-native/native/h200-tp2.jsonl"]["sha256"] == digest(
        native / "native/h200-tp2.jsonl"
    )


def test_refuses_to_clobber_existing_release(tmp_path: Path) -> None:
    mapped, native = provider_roots(tmp_path)
    destination = tmp_path / "release"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("unchanged")
    with pytest.raises(finalizer.FinalizationError, match="refusing to overwrite"):
        finalizer.finalize_local_release(mapped, native, destination)
    assert marker.read_text() == "unchanged"


def test_rejects_symlinks_and_overlapping_roots(tmp_path: Path) -> None:
    mapped, native = provider_roots(tmp_path)
    (mapped / "bad.jsonl").unlink(missing_ok=True)
    (mapped / "bad.jsonl").symlink_to(mapped / "base.jsonl")
    with pytest.raises(finalizer.FinalizationError, match="regular file"):
        finalizer.finalize_local_release(mapped, native, tmp_path / "release")
    with pytest.raises(finalizer.FinalizationError, match="distinct and non-overlapping"):
        finalizer.finalize_local_release(mapped, mapped, tmp_path / "other-release")


def test_failure_removes_partial_staging_and_preserves_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapped, native = provider_roots(tmp_path)
    source_bytes = {path: path.read_bytes() for root in (mapped, native) for path in root.rglob("*") if path.is_file()}
    destination = tmp_path / "release"
    original = finalizer.copy_verified
    calls = 0

    def fail_second(source: Path, output: Path) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise finalizer.FinalizationError("injected copy failure")
        return original(source, output)

    monkeypatch.setattr(finalizer, "copy_verified", fail_second)
    with pytest.raises(finalizer.FinalizationError, match="injected"):
        finalizer.finalize_local_release(mapped, native, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".release.*.tmp"))
    assert {path: path.read_bytes() for path in source_bytes} == source_bytes


def test_destination_cannot_be_inside_or_contain_provider_root(tmp_path: Path) -> None:
    mapped, native = provider_roots(tmp_path)
    with pytest.raises(finalizer.FinalizationError, match="inside a provider root"):
        finalizer.finalize_local_release(mapped, native, mapped / "release")
    with pytest.raises(finalizer.FinalizationError, match="must not contain a provider root"):
        finalizer.finalize_local_release(mapped, native, tmp_path)
