from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import finalize_local_release
from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums as tool


def test_writes_canonical_sorted_record_compatible_with_finalizer(tmp_path: Path) -> None:
    root = tmp_path / "source"
    (root / "nested").mkdir(parents=True)
    (root / "z.txt").write_bytes(b"z\n")
    (root / "nested" / "a.bin").write_bytes(b"\x00a")
    output = tmp_path / "preserved.json"

    record = tool.write_record(root, output)

    expected_files = [
        {"path": "nested/a.bin", "bytes": 2, "sha256": hashlib.sha256(b"\x00a").hexdigest()},
        {"path": "z.txt", "bytes": 2, "sha256": hashlib.sha256(b"z\n").hexdigest()},
    ]
    assert record == {
        "format": "qwen38-preserved-root-checksums-v1",
        "root": str(root.resolve()),
        "files": expected_files,
        "inventory_sha256": finalize_local_release._canonical_inventory_sha256(expected_files),
    }
    assert output.read_bytes() == (
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    assert finalize_local_release.verify_preservation(root, output, "test") == {
        "root": str(root.resolve()),
        "inventory_sha256": record["inventory_sha256"],
        "files": expected_files,
    }


@pytest.mark.parametrize("kind", ["root_symlink", "nested_symlink", "fifo", "empty"])
def test_rejects_non_real_or_unsafe_source_trees(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "source"
    root.mkdir()
    output = tmp_path / "preserved.json"
    if kind == "root_symlink":
        real = tmp_path / "real"
        real.mkdir()
        (real / "file").write_text("data")
        root.rmdir()
        root.symlink_to(real, target_is_directory=True)
    elif kind == "nested_symlink":
        (root / "file").write_text("data")
        (root / "link").symlink_to(root / "file")
    elif kind == "fifo":
        (root / "file").write_text("data")
        os.mkfifo(root / "pipe")

    with pytest.raises(tool.PreservationError):
        tool.write_record(root, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".preserved.json.*.tmp"))


def test_existing_output_is_never_replaced(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    (root / "file").write_text("data")
    output = tmp_path / "preserved.json"
    output.write_text("keep\n")

    with pytest.raises(tool.PreservationError, match="must not exist"):
        tool.write_record(root, output)
    assert output.read_text() == "keep\n"


def test_source_change_before_commit_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "source"
    root.mkdir()
    source = root / "file"
    source.write_text("before")
    output = tmp_path / "preserved.json"
    original_inventory = tool._inventory
    calls = 0

    def mutate_then_inventory(path: Path) -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        if calls == 2:
            source.write_text("after")
        return original_inventory(path)

    monkeypatch.setattr(tool, "_inventory", mutate_then_inventory)
    with pytest.raises(tool.PreservationError, match="changed before.*commit"):
        tool.write_record(root, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".preserved.json.*.tmp"))


def test_output_inside_source_is_rejected_without_modifying_source(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    source = root / "file"
    source.write_text("data")

    with pytest.raises(tool.PreservationError, match="outside"):
        tool.write_record(root, root / "preserved.json")
    assert source.read_text() == "data"
    assert sorted(path.name for path in root.iterdir()) == ["file"]
