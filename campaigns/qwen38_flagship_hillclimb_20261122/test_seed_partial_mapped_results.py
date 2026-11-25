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


def test_accepts_only_byte_identical_duplicate_rids(tmp_path: Path) -> None:
    lambda_root, h200_root, _, shard_prefix, _ = _fixture(tmp_path)
    duplicate = shard_prefix.splitlines(keepends=True)[1]
    (h200_root / SHARD).write_bytes((h200_root / SHARD).read_bytes().splitlines(keepends=True)[0] + duplicate)
    report = seed_partial(lambda_root, h200_root, tmp_path / "identical")
    assert report["appended_row_count"] == 0
    assert (tmp_path / "identical" / SHARD).read_bytes() == shard_prefix

    lambda_root, h200_root, _, _, _ = _fixture(tmp_path / "conflict")
    conflict = _line({"id": "a", "pass": "first", "rid": "a|first", "text": "changed"})
    header = (h200_root / SHARD).read_bytes().splitlines(keepends=True)[0]
    (h200_root / SHARD).write_bytes(header + conflict)
    with pytest.raises(SeedError, match="conflicting duplicate RID"):
        seed_partial(lambda_root, h200_root, tmp_path / "conflict-out")
    assert not (tmp_path / "conflict-out").exists()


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

    lambda_root, h200_root, *_ = _fixture(tmp_path / "orphan")
    (lambda_root / RELATIVE).unlink()
    with pytest.raises(SeedError, match="unexpected Lambda shard"):
        seed_partial(lambda_root, h200_root, tmp_path / "orphan-out")
