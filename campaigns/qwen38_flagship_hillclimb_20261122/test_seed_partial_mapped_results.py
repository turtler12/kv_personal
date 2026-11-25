from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.seed_partial_mapped_results import (
    MANIFEST,
    SeedError,
    seed_partial,
)

RELATIVE = Path("results/parity_demo@off/mapped/sender__receiver/result.jsonl")
SHARD = RELATIVE.with_name("result.shard0.jsonl")


def _line(value: object, *, spaced: bool = False) -> bytes:
    separators = None if spaced else (",", ":")
    return (json.dumps(value, sort_keys=True, separators=separators) + "\n").encode()


def _fixture(tmp_path: Path) -> tuple[Path, Path, bytes, bytes, bytes]:
    lambda_root = tmp_path / "lambda"
    h200_root = tmp_path / "h200"
    header = _line({"header": {"format": "kvt-result-v1", "result_key": "result", "shard": 0}})
    base = _line({"header": {"format": "kvt-result-v1", "result_key": "result"}}, spaced=True)
    lambda_row = _line({"id": "a", "pass": "first", "rid": "a|first", "text": "lambda"}, spaced=True)
    h200_row = _line({"id": "b", "pass": "first", "rid": "b|first", "text": "h200"})
    for root in (lambda_root, h200_root):
        (root / SHARD).parent.mkdir(parents=True, exist_ok=True)
    (lambda_root / RELATIVE).write_bytes(base)
    (lambda_root / SHARD).write_bytes(header + lambda_row)
    (h200_root / SHARD).write_bytes(header + h200_row)
    return lambda_root, h200_root, base, header + lambda_row, h200_row


def _plan(tmp_path: Path, ids: list[str]) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({
        "format": "qwen38-tp2-blocked-plan-v1",
        "cell_count": 1,
        "cells": [{
            "arm": "map:demo",
            "canonical_result_relative": RELATIVE.as_posix(),
            "id_count": len(ids),
            "result_key": "result",
            "source_kind": "missing",
            "units": [{"id": item_id} for item_id in ids],
        }],
    }))
    return path


def test_seeds_partial_root_preserving_lambda_prefix_and_checksums(tmp_path: Path) -> None:
    lambda_root, h200_root, base, shard_prefix, h200_row = _fixture(tmp_path)
    h200_lines = (h200_root / SHARD).read_bytes().splitlines(keepends=True)
    h200_header = json.loads(h200_lines[0])
    h200_header["header"].update(
        {
            "code_commit": "exact-id-continuation",
            "created": "2026-11-24T14:01:58Z",
            "env": {"gpu": "NVIDIA H200", "host": "evidence-host"},
        }
    )
    (h200_root / SHARD).write_bytes(_line(h200_header) + b"".join(h200_lines[1:]))
    source_before = {
        path: path.read_bytes() for root in (lambda_root, h200_root) for path in root.rglob("*") if path.is_file()
    }

    reports = []
    snapshots = []
    for name in ("out-a", "out-b"):
        destination = tmp_path / name
        reports.append(seed_partial(lambda_root, h200_root, destination))
        snapshots.append(
            {path.relative_to(destination): path.read_bytes() for path in destination.rglob("*") if path.is_file()}
        )

    assert reports[0] == reports[1]
    assert snapshots[0] == snapshots[1]
    assert snapshots[0][RELATIVE] == base
    assert snapshots[0][SHARD] == shard_prefix + h200_row
    assert snapshots[0][SHARD].startswith(shard_prefix)
    assert reports[0]["appended_row_count"] == 1
    assert reports[0]["exact_final_coverage_required"] is False
    assert json.loads(snapshots[0][MANIFEST]) == reports[0]
    for artifact in reports[0]["artifacts"]:
        data = snapshots[0][Path(artifact["path"])]
        assert artifact["bytes"] == len(data)
        assert artifact["sha256"] == hashlib.sha256(data).hexdigest()
    assert source_before == {path: path.read_bytes() for path in source_before}


def test_rejects_result_key_and_immutable_identity_conflicts(tmp_path: Path) -> None:
    lambda_root, h200_root, *_ = _fixture(tmp_path / "result-key")
    lines = (h200_root / SHARD).read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header["header"]["result_key"] = "other-result"
    (h200_root / SHARD).write_bytes(_line(header) + b"".join(lines[1:]))
    with pytest.raises(SeedError, match="shard result keys differ"):
        seed_partial(lambda_root, h200_root, tmp_path / "result-key-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "identity")
    lines = (h200_root / SHARD).read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header["header"]["shard"] = 1
    (h200_root / SHARD).write_bytes(_line(header) + b"".join(lines[1:]))
    with pytest.raises(SeedError, match="immutable identities differ"):
        seed_partial(lambda_root, h200_root, tmp_path / "identity-out")


def test_skips_existing_lambda_rids_and_rejects_within_source_conflicts(tmp_path: Path) -> None:
    lambda_root, h200_root, _, shard_prefix, _ = _fixture(tmp_path)
    duplicate = shard_prefix.splitlines(keepends=True)[1]
    (h200_root / SHARD).write_bytes((h200_root / SHARD).read_bytes().splitlines(keepends=True)[0] + duplicate)
    report = seed_partial(lambda_root, h200_root, tmp_path / "identical")
    assert report["appended_row_count"] == 0
    assert report["skipped_existing_rid_count"] == 1
    assert (tmp_path / "identical" / SHARD).read_bytes() == shard_prefix

    lambda_root, h200_root, _, shard_prefix, _ = _fixture(tmp_path / "variant")
    conflict = _line({"id": "a", "pass": "first", "rid": "a|first", "text": "changed"})
    header = (h200_root / SHARD).read_bytes().splitlines(keepends=True)[0]
    (h200_root / SHARD).write_bytes(header + conflict)
    report = seed_partial(lambda_root, h200_root, tmp_path / "variant-out")
    assert report["appended_row_count"] == 0
    assert report["skipped_existing_rid_count"] == 1
    assert (tmp_path / "variant-out" / SHARD).read_bytes() == shard_prefix


def test_base_duplicate_identical_is_not_appended(tmp_path: Path) -> None:
    lambda_root, h200_root, base, shard_prefix, _ = _fixture(tmp_path)
    duplicate = _line({"id": "base", "pass": "first", "rid": "base|first", "text": "already present"})
    (lambda_root / RELATIVE).write_bytes(base + duplicate)
    header = (h200_root / SHARD).read_bytes().splitlines(keepends=True)[0]
    (h200_root / SHARD).write_bytes(header + duplicate)

    report = seed_partial(lambda_root, h200_root, tmp_path / "out")

    assert report["appended_row_count"] == 0
    assert (tmp_path / "out" / RELATIVE).read_bytes() == base + duplicate
    assert (tmp_path / "out" / SHARD).read_bytes() == shard_prefix


def test_nonidentical_base_duplicate_is_skipped_with_provenance(tmp_path: Path) -> None:
    lambda_root, h200_root, base, *_ = _fixture(tmp_path)
    base_row = _line({"id": "base", "pass": "first", "rid": "base|first", "text": "lambda"})
    conflict = _line({"id": "base", "pass": "first", "rid": "base|first", "text": "h200"})
    (lambda_root / RELATIVE).write_bytes(base + base_row)
    header = (h200_root / SHARD).read_bytes().splitlines(keepends=True)[0]
    (h200_root / SHARD).write_bytes(header + conflict)

    report = seed_partial(lambda_root, h200_root, tmp_path / "out")

    assert report["appended_row_count"] == 0
    assert report["skipped_existing_rid_count"] == 1
    assert report["skipped_existing_rids"] == [
        {"evidence_path": SHARD.as_posix(), "lambda_path": RELATIVE.as_posix(), "rid": "base|first"}
    ]
    shard_artifact = next(artifact for artifact in report["artifacts"] if artifact["path"] == SHARD.as_posix())
    assert shard_artifact["skipped_existing_rows"] == 1
    assert (tmp_path / "out" / RELATIVE).read_bytes() == base + base_row
    assert (tmp_path / "out" / SHARD).read_bytes() == (lambda_root / SHARD).read_bytes()


def test_genuinely_missing_row_appends_only_to_evidence_shard(tmp_path: Path) -> None:
    lambda_root, h200_root, base, shard_prefix, h200_row = _fixture(tmp_path)

    report = seed_partial(lambda_root, h200_root, tmp_path / "out")

    assert report["appended_row_count"] == 1
    assert (tmp_path / "out" / RELATIVE).read_bytes() == base
    assert (tmp_path / "out" / SHARD).read_bytes() == shard_prefix + h200_row


def test_complete_lambda_family_covers_all_existing_shards(tmp_path: Path) -> None:
    lambda_root, h200_root, _, shard_prefix, _ = _fixture(tmp_path)
    second_shard = SHARD.with_name("result.shard1.jsonl")
    second_header = _line({"header": {"format": "kvt-result-v1", "result_key": "result", "shard": 1}})
    family_row = _line({"id": "family", "pass": "first", "rid": "family|first", "text": "shared"})
    (lambda_root / second_shard).write_bytes(second_header + family_row)
    (h200_root / SHARD).write_bytes((h200_root / SHARD).read_bytes().splitlines(keepends=True)[0] + family_row)

    report = seed_partial(lambda_root, h200_root, tmp_path / "out")

    assert report["appended_row_count"] == 0
    assert (tmp_path / "out" / SHARD).read_bytes() == shard_prefix
    assert (tmp_path / "out" / second_shard).read_bytes() == second_header + family_row


def test_base_complete_plan_fallback_materializes_deterministic_header_only_shard(tmp_path: Path) -> None:
    lambda_root, h200_root, base, shard, _ = _fixture(tmp_path)
    lambda_row = shard.splitlines(keepends=True)[1]
    (lambda_root / RELATIVE).write_bytes(base + lambda_row)
    (lambda_root / SHARD).unlink()
    (h200_root / SHARD).write_bytes((h200_root / SHARD).read_bytes().splitlines(keepends=True)[0])
    plan = _plan(tmp_path, ["a"])

    outputs = []
    reports = []
    for name in ("out-a", "out-b"):
        destination = tmp_path / name
        reports.append(seed_partial(lambda_root, h200_root, destination, plan_path=plan))
        outputs.append((destination / SHARD).read_bytes())

    expected = _line({"header": {"format": "kvt-result-v1", "result_key": "result", "shard": 0}})
    assert outputs == [expected, expected]
    assert reports[0] == reports[1]
    assert reports[0]["synthetic_header_only_shard_count"] == 1
    assert (tmp_path / "out-a" / RELATIVE).read_bytes() == base + lambda_row


def test_missing_shard_still_fails_without_complete_planned_rid_coverage(tmp_path: Path) -> None:
    lambda_root, h200_root, base, shard, _ = _fixture(tmp_path)
    (lambda_root / RELATIVE).write_bytes(base + shard.splitlines(keepends=True)[1])
    (lambda_root / SHARD).unlink()

    with pytest.raises(SeedError, match="no shard snapshot"):
        seed_partial(lambda_root, h200_root, tmp_path / "no-plan")
    with pytest.raises(SeedError, match="lacks planned RID 'missing\\|first'"):
        seed_partial(lambda_root, h200_root, tmp_path / "incomplete", plan_path=_plan(tmp_path, ["a", "missing"]))


def test_rejects_unexpected_shards_symlinks_and_clobber(tmp_path: Path) -> None:
    lambda_root, h200_root, *_ = _fixture(tmp_path / "unexpected")
    extra = h200_root / SHARD.with_name("result.shard1.jsonl")
    extra.write_bytes((h200_root / SHARD).read_bytes())
    with pytest.raises(SeedError, match="unexpected H200 shard"):
        seed_partial(lambda_root, h200_root, tmp_path / "unexpected-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "symlink")
    target = h200_root / SHARD
    data = target.read_bytes()
    target.unlink()
    real = tmp_path / "evidence.jsonl"
    real.write_bytes(data)
    target.symlink_to(real)
    with pytest.raises(SeedError, match="refusing symlink"):
        seed_partial(lambda_root, h200_root, tmp_path / "symlink-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "clobber")
    destination = tmp_path / "existing"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("untouched")
    with pytest.raises(SeedError, match="destination already exists"):
        seed_partial(lambda_root, h200_root, destination)
    assert marker.read_text() == "untouched"


def test_rejects_torn_conflicting_and_malformed_lambda_snapshots(tmp_path: Path) -> None:
    lambda_root, h200_root, *_ = _fixture(tmp_path / "torn")
    shard = h200_root / SHARD
    shard.write_bytes(shard.read_bytes().rstrip(b"\n"))
    with pytest.raises(SeedError, match="torn RowLog"):
        seed_partial(lambda_root, h200_root, tmp_path / "torn-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "internal-conflict")
    shard = lambda_root / SHARD
    conflicting = _line({"id": "a", "pass": "first", "rid": "a|first", "text": "other"})
    shard.write_bytes(shard.read_bytes() + conflicting)
    with pytest.raises(SeedError, match="conflicting duplicate RID"):
        seed_partial(lambda_root, h200_root, tmp_path / "internal-conflict-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "h200-internal-conflict")
    shard = h200_root / SHARD
    conflicting = _line({"id": "b", "pass": "first", "rid": "b|first", "text": "other"})
    shard.write_bytes(shard.read_bytes() + conflicting)
    with pytest.raises(SeedError, match="conflicting duplicate RID"):
        seed_partial(lambda_root, h200_root, tmp_path / "h200-internal-conflict-out")

    lambda_root, h200_root, *_ = _fixture(tmp_path / "orphan")
    (lambda_root / RELATIVE).unlink()
    with pytest.raises(SeedError, match="unexpected Lambda shard"):
        seed_partial(lambda_root, h200_root, tmp_path / "orphan-out")
