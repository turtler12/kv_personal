from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.union_mapped_tp2_results import (
    UnionError,
    _inventory,
    _shard,
    union_mapped,
)

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"
LOCK = ROOT.parent / "frozen_scoring_parity_20261122" / "item-lock.json"


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _pinned_plan(tmp_path: Path) -> Path:
    plan = json.loads(PLAN.read_text())
    plan["item_lock_sha256"] = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    path = tmp_path / "pinned-plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan))
    return path


def _fixture(tmp_path: Path, plan_path: Path) -> tuple[Path, Path]:
    lambda_root, h200_root = tmp_path / "lambda", tmp_path / "h200"
    inventory = _inventory(plan_path, LOCK)
    for relative, (result_key, rids) in inventory.items():
        base_header = _line({"header": {"format": "kvt-result-v1", "result_key": result_key}})
        shard_header = _line({"header": {"format": "kvt-result-v1", "result_key": result_key, "shard": 0}})
        split = max(1, len(rids) // 2)
        for root, selected in ((lambda_root, rids[:split]), (h200_root, rids[split:])):
            base = root / relative
            shard = root / _shard(relative)
            shard.parent.mkdir(parents=True, exist_ok=True)
            base.write_bytes(base_header)
            rows = []
            for rid in selected:
                item_id, pass_name = rid.rsplit("|", 1)
                rows.append(_line({"rid": rid, "id": item_id, "pass": pass_name, "text": rid}))
            shard.write_bytes(shard_header + b"".join(rows))
    lambda_root.mkdir(exist_ok=True)
    h200_root.mkdir(exist_ok=True)
    return lambda_root, h200_root


def _snapshot(*roots: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()}


def test_unions_exact_mapped_rows_deterministically_and_preserves_sources(tmp_path: Path) -> None:
    plan_path = _pinned_plan(tmp_path)
    lambda_root, h200_root = _fixture(tmp_path, plan_path)
    lambda_before = {path.relative_to(lambda_root): path.read_bytes()
                     for path in lambda_root.rglob("*") if path.is_file()}
    before = _snapshot(lambda_root, h200_root)
    reports = []
    outputs = []
    for name in ("out-a", "out-b"):
        destination = tmp_path / name
        reports.append(union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path,
                                    item_lock=LOCK, destination=destination))
        outputs.append({path.relative_to(destination): path.read_bytes()
                        for path in destination.rglob("*") if path.is_file()})
    assert reports[0] == reports[1]
    assert outputs[0] == outputs[1]
    assert reports[0]["mapped_unit_count"] == 293
    assert len(reports[0]["artifacts"]) == 5
    for artifact in reports[0]["artifacts"]:
        data = (tmp_path / "out-a" / artifact["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == artifact["sha256"]
        assert artifact["rows"] == len(data.splitlines()) - 1
        assert artifact["appended_rows"] >= 0
    assert reports[0]["appended_unit_count"] > 0
    assert json.loads((tmp_path / "out-a" / "union-manifest.json").read_text()) == reports[0]
    for relative, original in lambda_before.items():
        merged = (tmp_path / "out-a" / relative).read_bytes()
        if ".shard" in relative.name:
            assert merged.startswith(original)
        else:
            assert merged == original
    assert before == _snapshot(lambda_root, h200_root)


def test_rejects_missing_unknown_bad_key_duplicate_and_conflict(tmp_path: Path) -> None:
    plan_path = _pinned_plan(tmp_path)
    inventory = _inventory(plan_path, LOCK)
    relative, (result_key, rids) = next(iter(inventory.items()))

    lambda_root, h200_root = _fixture(tmp_path / "missing", plan_path)
    path = h200_root / _shard(relative)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(UnionError, match="coverage is not exact"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "missing-out")

    lambda_root, h200_root = _fixture(tmp_path / "unknown", plan_path)
    path = lambda_root / _shard(relative)
    path.write_bytes(path.read_bytes() + _line({"rid": "unknown|first", "id": "unknown", "pass": "first"}))
    with pytest.raises(UnionError, match="unexpected mapped TP2 row"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "unknown-out")

    lambda_root, h200_root = _fixture(tmp_path / "key", plan_path)
    path = lambda_root / _shard(relative)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(_line({"header": {"format": "kvt-result-v1", "result_key": result_key + "x"}}) + b"".join(lines[1:]))
    with pytest.raises(UnionError, match="wrong result key"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "key-out")

    lambda_root, h200_root = _fixture(tmp_path / "duplicate", plan_path)
    source = lambda_root / _shard(relative)
    target = h200_root / _shard(relative)
    duplicate = source.read_bytes().splitlines(keepends=True)[1]
    target.write_bytes(target.read_bytes() + duplicate)
    report = union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                          destination=tmp_path / "duplicate-out")
    assert report["duplicate_policy"] == "byte-identical-only"
    row = json.loads(duplicate)
    row["text"] = "conflict"
    target.write_bytes(b"".join(target.read_bytes().splitlines(keepends=True)[:-1]) + _line(row))
    with pytest.raises(UnionError, match="conflicting duplicate"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "conflict-out", allow_identical_duplicates=True)


def test_allows_only_explicit_identical_duplicates_and_is_no_clobber(tmp_path: Path) -> None:
    plan_path = _pinned_plan(tmp_path)
    lambda_root, h200_root = _fixture(tmp_path, plan_path)
    relative = next(iter(_inventory(plan_path, LOCK)))
    source = lambda_root / _shard(relative)
    target = h200_root / _shard(relative)
    target.write_bytes(target.read_bytes() + source.read_bytes().splitlines(keepends=True)[1])
    destination = tmp_path / "out"
    report = union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                          destination=destination, allow_identical_duplicates=True)
    assert report["mapped_unit_count"] == 293
    with pytest.raises(UnionError, match="destination already exists"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=destination, allow_identical_duplicates=True)


def test_rejects_symlinks_torn_rows_bad_identity_and_unpinned_lock(tmp_path: Path) -> None:
    plan_path = _pinned_plan(tmp_path)
    lambda_root, h200_root = _fixture(tmp_path / "symlink", plan_path)
    (lambda_root / "bad-link").symlink_to(h200_root)
    with pytest.raises(UnionError, match="refusing symlink"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "symlink-out")

    lambda_root, h200_root = _fixture(tmp_path / "torn", plan_path)
    relative = next(iter(_inventory(plan_path, LOCK)))
    path = lambda_root / _shard(relative)
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    with pytest.raises(UnionError, match="torn RowLog"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "torn-out")

    lambda_root, h200_root = _fixture(tmp_path / "identity", plan_path)
    path = lambda_root / _shard(relative)
    lines = path.read_bytes().splitlines(keepends=True)
    row = json.loads(lines[1])
    row["id"] = "wrong"
    path.write_bytes(lines[0] + _line(row) + b"".join(lines[2:]))
    with pytest.raises(UnionError, match="identity does not match"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=LOCK,
                     destination=tmp_path / "identity-out")

    bad_lock = tmp_path / "bad-lock.json"
    bad_lock.write_bytes(LOCK.read_bytes() + b"\n")
    lambda_root, h200_root = _fixture(tmp_path / "lock", plan_path)
    with pytest.raises(UnionError, match="checksum does not match"):
        union_mapped(lambda_root=lambda_root, h200_root=h200_root, plan_path=plan_path, item_lock=bad_lock,
                     destination=tmp_path / "lock-out")
