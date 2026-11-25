from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import snapshot_lambda_mapped_families as tool


def _rowlog(path: Path, key: str, *, shard: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"result_key": key}
    if shard is not None:
        header["shard"] = shard
    path.write_text(json.dumps({"header": header}) + "\n" + json.dumps({"rid": f"row-{key}-{shard}"}) + "\n")


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "lambda"
    cells = []
    specs = [(0, "mrcr", "aaa"), (1, "longbench", "bbb"), (2, "mrcr", "aaa")]
    for index, eval_name, key in specs:
        relative = Path("results") / f"{eval_name}@off" / "mapped" / "pair" / f"{key}.jsonl"
        cells.append({
            "index": index,
            "arm": "map:recipe-a" if key == "aaa" else "map:recipe-b",
            "eval_id": f"{eval_name}@off",
            "result_key": key,
            "canonical_result_relative": relative.as_posix(),
        })
        if not (root / relative).exists():
            _rowlog(root / relative, key)
            _rowlog(root / relative.with_name(f"{key}.shard0.jsonl"), key, shard=0)
    cells.append({"index": 3, "arm": "native:receiver", "eval_id": "mrcr@off"})
    plan = tmp_path / "tp2.json"
    plan.write_text(json.dumps({
        "format": tool.PLAN_FORMAT,
        "source_commit": "abc123",
        "cell_count": len(cells),
        "cells": cells,
    }, indent=2, sort_keys=True) + "\n")
    return root, plan


def _bytes(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_snapshots_unique_mapped_families_without_mutating_source(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    before = _bytes(root)
    output = tmp_path / "snapshot.json"

    manifest = tool.snapshot(source_root=root, plan_path=plan, output=output)

    assert json.loads(output.read_text()) == manifest
    assert manifest["mapped_cell_count"] == 3
    assert manifest["mapped_family_count"] == 2
    assert manifest["artifact_count"] == 4
    assert manifest["families"][0]["cell_indexes"] == [1]
    assert manifest["families"][1]["cell_indexes"] == [0, 2]
    assert manifest["checksum_passes"] == 2
    assert manifest["source_mutated"] is False
    assert manifest["network_contact"] is False
    assert manifest["execution_performed"] is False
    assert _bytes(root) == before


def test_fails_closed_on_missing_shard_symlink_and_bad_header(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    shard = next(root.rglob("aaa.shard0.jsonl"))
    shard.unlink()
    with pytest.raises(tool.SnapshotError, match="no shard"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "one.json")
    assert not (tmp_path / "one.json").exists()

    root, plan = _fixture(tmp_path / "link")
    base = next(root.rglob("aaa.jsonl"))
    target = base.with_suffix(".real")
    base.rename(target)
    base.symlink_to(target)
    with pytest.raises(tool.SnapshotError, match="regular file"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "two.json")

    root, plan = _fixture(tmp_path / "parent-link")
    mapped = next(root.rglob("mapped"))
    real = mapped.with_name("mapped-real")
    mapped.rename(real)
    mapped.symlink_to(real, target_is_directory=True)
    with pytest.raises(tool.SnapshotError, match="parent must not be a symlink"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "parent-link.json")

    root, plan = _fixture(tmp_path / "header")
    base = next(root.rglob("bbb.jsonl"))
    _rowlog(base, "wrong")
    with pytest.raises(tool.SnapshotError, match="result key mismatch"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "three.json")


def test_fails_closed_on_plan_ambiguity_output_overlap_and_overwrite(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    value = json.loads(plan.read_text())
    value["cell_count"] += 1
    plan.write_text(json.dumps(value))
    with pytest.raises(tool.SnapshotError, match="cell count"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "bad.json")

    root, plan = _fixture(tmp_path / "fresh")
    with pytest.raises(tool.SnapshotError, match="outside"):
        tool.snapshot(source_root=root, plan_path=plan, output=root / "snapshot.json")
    output = tmp_path / "existing.json"
    output.write_text("do not replace")
    with pytest.raises(tool.SnapshotError, match="overwrite"):
        tool.snapshot(source_root=root, plan_path=plan, output=output)
    assert output.read_text() == "do not replace"


def test_second_pass_detects_content_drift_before_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, plan = _fixture(tmp_path)
    original = tool._read_exact
    calls = 0

    def drifting(path: Path, label: str):  # type: ignore[no-untyped-def]
        nonlocal calls
        data, info = original(path, label)
        if "second pass" in label and path.name == "aaa.jsonl" and calls == 0:
            calls += 1
            path.write_bytes(data + b'{"rid":"late"}\n')
            return original(path, label)
        return data, info

    monkeypatch.setattr(tool, "_read_exact", drifting)
    output = tmp_path / "drift.json"
    with pytest.raises(tool.SnapshotError, match="between checksum passes"):
        tool.snapshot(source_root=root, plan_path=plan, output=output)
    assert not output.exists()
