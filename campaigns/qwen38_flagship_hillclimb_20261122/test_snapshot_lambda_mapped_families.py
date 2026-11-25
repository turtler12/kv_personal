from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import snapshot_lambda_mapped_families as tool


def _rowlog(path: Path, key: str, *, shard: int | None = None, rids: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"result_key": key}
    if shard is not None:
        header["shard"] = shard
    rows = rids if rids is not None else [f"row-{key}-{shard}"]
    path.write_text(json.dumps({"header": header}) + "\n" + "".join(json.dumps({"rid": rid}) + "\n" for rid in rows))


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
            "source_kind": "missing",
            "id_count": 1,
            "units": [{"id": f"planned-{key}-{index}"}],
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
    assert all(family["shard_absent_base_complete"] is False for family in manifest["families"])
    assert manifest["checksum_passes"] == 2
    assert manifest["source_mutated"] is False
    assert manifest["network_contact"] is False
    assert manifest["execution_performed"] is False
    assert manifest["eval_ids"] is None
    assert _bytes(root) == before


def test_filters_snapshot_to_requested_mrcr_evaluation(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    output = tmp_path / "mrcr-snapshot.json"

    manifest = tool.snapshot(
        source_root=root, plan_path=plan, output=output, eval_ids=["mrcr@off"],
    )

    assert manifest["eval_ids"] == ["mrcr@off"]
    assert manifest["mapped_cell_count"] == 2
    assert manifest["mapped_family_count"] == 1
    assert manifest["artifact_count"] == 2
    assert [(family["eval_id"], family["result_key"]) for family in manifest["families"]] == [
        ("mrcr@off", "aaa")
    ]


def test_eval_filter_fails_closed_on_unknown_or_empty_selection(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    with pytest.raises(tool.SnapshotError, match="absent from mapped plan: 'missing@off'"):
        tool.snapshot(
            source_root=root, plan_path=plan, output=tmp_path / "unknown.json",
            eval_ids=["missing@off"],
        )
    with pytest.raises(tool.SnapshotError, match="non-empty eval IDs"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "empty.json", eval_ids=[])
    assert not (tmp_path / "unknown.json").exists()
    assert not (tmp_path / "empty.json").exists()


def test_accepts_missing_shard_only_when_base_contains_every_planned_rid(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    shard = next(root.rglob("aaa.shard0.jsonl"))
    shard.unlink()
    base = next(root.rglob("aaa.jsonl"))
    _rowlog(base, "aaa", rids=["planned-aaa-0|first", "planned-aaa-2|first"])
    manifest = tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "complete.json")
    family = next(item for item in manifest["families"] if item["result_key"] == "aaa")
    assert family["shard_absent_base_complete"] is True
    assert [artifact["kind"] for artifact in family["artifacts"]] == ["base"]

    root, plan = _fixture(tmp_path / "incomplete")
    next(root.rglob("aaa.shard0.jsonl")).unlink()
    _rowlog(next(root.rglob("aaa.jsonl")), "aaa", rids=["planned-aaa-0|first"])
    with pytest.raises(tool.SnapshotError, match="lacks planned RID 'planned-aaa-2\\|first'"):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "one.json")
    assert not (tmp_path / "one.json").exists()


def test_rejects_duplicate_rid_definitions_across_shared_family_cells(tmp_path: Path) -> None:
    root, plan = _fixture(tmp_path)
    value = json.loads(plan.read_text())
    value["cells"][2]["units"] = value["cells"][0]["units"]
    plan.write_text(json.dumps(value))

    with pytest.raises(
        tool.SnapshotError,
        match="duplicate mapped family RID definition 'planned-aaa-0\\|first'",
    ):
        tool.snapshot(source_root=root, plan_path=plan, output=tmp_path / "duplicate.json")
    assert not (tmp_path / "duplicate.json").exists()


def test_fails_closed_on_shard_symlink_and_bad_header(tmp_path: Path) -> None:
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


def test_second_pass_detects_new_shard_for_base_complete_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, plan = _fixture(tmp_path)
    shard = next(root.rglob("aaa.shard0.jsonl"))
    shard.unlink()
    base = next(root.rglob("aaa.jsonl"))
    _rowlog(base, "aaa", rids=["planned-aaa-0|first", "planned-aaa-2|first"])
    original = tool._read_exact
    created = False

    def drifting(path: Path, label: str):  # type: ignore[no-untyped-def]
        nonlocal created
        data, info = original(path, label)
        if "second pass" in label and path == base and not created:
            created = True
            _rowlog(shard, "aaa", shard=0)
        return data, info

    monkeypatch.setattr(tool, "_read_exact", drifting)
    output = tmp_path / "inventory-drift.json"
    with pytest.raises(tool.SnapshotError, match="shard inventory changed"):
        tool.snapshot(source_root=root, plan_path=plan, output=output)
    assert not output.exists()
