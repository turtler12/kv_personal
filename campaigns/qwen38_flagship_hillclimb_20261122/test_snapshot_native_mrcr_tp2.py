from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import snapshot_native_mrcr_tp2 as tool
from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _fixture(tmp_path: Path) -> tuple[Path, bytes, bytes]:
    source = tmp_path / "source"
    expected = sorted(tool._expected_rids(PLAN))
    header = _line({"header": {"format": "kvt-results-v1", "result_key": tool.NATIVE_RELATIVE.stem}})
    split = 37
    base = header + _line({"rid": "historical|first", "id": "historical", "pass": "first"}) + b"".join(
        _line({"rid": rid, "id": rid.rsplit("|", 1)[0], "pass": rid.rsplit("|", 1)[1]})
        for rid in expected[:split]
    )
    shard = header + b"".join(
        _line({"rid": rid, "id": rid.rsplit("|", 1)[0], "pass": rid.rsplit("|", 1)[1]})
        for rid in expected[split:]
    )
    base_path = source / tool.NATIVE_RELATIVE
    shard_path = source / tool.SHARD_RELATIVE
    base_path.parent.mkdir(parents=True)
    base_path.write_bytes(base)
    shard_path.write_bytes(shard)
    return source, base, shard


def test_snapshots_exact_family_and_standard_checksum_record(tmp_path: Path) -> None:
    source, base, shard = _fixture(tmp_path)
    destination = tmp_path / "snapshot"
    checksum_record = tmp_path / "snapshot-checksums.json"

    report = tool.snapshot(
        source_root=source,
        plan_path=PLAN,
        destination=destination,
        checksum_record=checksum_record,
    )

    assert report["format"] == "qwen38-native-mrcr-tp2-snapshot-v1"
    assert report["completed_logical"] == 98
    assert report["row_normalization"] is False
    assert (destination / tool.NATIVE_RELATIVE).read_bytes() == base
    assert (destination / tool.SHARD_RELATIVE).read_bytes() == shard
    assert sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()) == [
        tool.NATIVE_RELATIVE.as_posix(),
        tool.SHARD_RELATIVE.as_posix(),
    ]
    record = json.loads(checksum_record.read_text())
    assert record["format"] == write_preserved_root_checksums.FORMAT
    assert record["inventory_sha256"] == report["inventory_sha256"]
    assert [item["path"] for item in record["files"]] == [
        tool.NATIVE_RELATIVE.as_posix(),
        tool.SHARD_RELATIVE.as_posix(),
    ]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "torn", "header", "extra_shard", "symlink"])
def test_fails_closed_on_incomplete_or_ambiguous_sources(tmp_path: Path, failure: str) -> None:
    source, _, _ = _fixture(tmp_path)
    base = source / tool.NATIVE_RELATIVE
    shard = source / tool.SHARD_RELATIVE
    if failure == "missing":
        lines = shard.read_bytes().splitlines(keepends=True)
        shard.write_bytes(b"".join(lines[:-1]))
    elif failure == "duplicate":
        shard.write_bytes(shard.read_bytes() + base.read_bytes().splitlines(keepends=True)[2])
    elif failure == "torn":
        shard.write_bytes(shard.read_bytes().rstrip(b"\n"))
    elif failure == "header":
        rows = shard.read_bytes().splitlines(keepends=True)[1:]
        shard.write_bytes(_line({"header": {"result_key": tool.NATIVE_RELATIVE.stem, "marker": "different"}}) + b"".join(rows))
    elif failure == "extra_shard":
        shard.with_name(f"{tool.NATIVE_RELATIVE.stem}.shard1.jsonl").write_bytes(shard.read_bytes())
    else:
        real = shard.with_suffix(".real")
        shard.rename(real)
        shard.symlink_to(real)

    destination = tmp_path / "snapshot"
    checksum_record = tmp_path / "snapshot-checksums.json"
    with pytest.raises(tool.SnapshotError):
        tool.snapshot(
            source_root=source,
            plan_path=PLAN,
            destination=destination,
            checksum_record=checksum_record,
        )
    assert not destination.exists()
    assert not checksum_record.exists()
    assert not list(tmp_path.glob(".snapshot.snapshotting-*"))


def test_never_replaces_outputs_and_rolls_back_on_checksum_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _, _ = _fixture(tmp_path)
    destination = tmp_path / "snapshot"
    checksum_record = tmp_path / "snapshot-checksums.json"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("keep\n")
    with pytest.raises(tool.SnapshotError, match="already exists"):
        tool.snapshot(source_root=source, plan_path=PLAN, destination=destination, checksum_record=checksum_record)
    assert marker.read_text() == "keep\n"

    destination.rmdir() if not any(destination.iterdir()) else marker.unlink()
    destination.rmdir()

    def fail_record(root: Path, output: Path) -> dict[str, object]:
        raise write_preserved_root_checksums.PreservationError("injected")

    monkeypatch.setattr(write_preserved_root_checksums, "write_record", fail_record)
    with pytest.raises(tool.SnapshotError, match="checksum record"):
        tool.snapshot(source_root=source, plan_path=PLAN, destination=destination, checksum_record=checksum_record)
    assert not destination.exists()
    assert not checksum_record.exists()
