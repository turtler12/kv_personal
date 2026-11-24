from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import preserve_completed_h200_outputs as tool
from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums


def _rowlog(key: str, rows: int) -> bytes:
    values = [{"header": {"format": "rowlog-v1", "result_key": key}}]
    values.extend({"rid": f"item-{index}|first", "id": f"item-{index}"} for index in range(rows))
    return b"".join(json.dumps(value, separators=(",", ":")).encode() + b"\n" for value in values)


def _fixture(tmp_path: Path) -> tuple[Path, Path, str, str]:
    root = tmp_path / "live"
    native = root / tool.NATIVE_RELATIVE
    mapped = root / tool.MAPPED_CANONICAL_RELATIVE
    native.parent.mkdir(parents=True)
    mapped.parent.mkdir(parents=True)
    native.write_bytes(_rowlog("5513c3da75df92dd", 2))
    mapped.write_bytes(_rowlog("65bbdeca3de943e1", 1))
    summary = tmp_path / "executor" / "summary.json"
    summary.parent.mkdir()
    summary.write_text(json.dumps({
        "format": tool.SUMMARY_FORMAT,
        "planned_logical": 98,
        "completed_logical": 98,
        "logical_coverage_exact": True,
        "emergent_retry_rows": 0,
        "result_key": "5513c3da75df92dd",
        "rowlog_shard": 0,
        "rowlog_n_shards": 1,
    }))
    return root, summary, hashlib.sha256(native.read_bytes()).hexdigest(), hashlib.sha256(mapped.read_bytes()).hexdigest()


def _preserve(tmp_path: Path, **overrides: object) -> dict[str, object]:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    values = {
        "source_root": root,
        "completion_summary": summary,
        "destination": tmp_path / "preserved",
        "checksum_record": tmp_path / "preserved.checksums.json",
        "expected_native_sha256": native_sha,
        "expected_mapped_sha256": mapped_sha,
    }
    values.update(overrides)
    return tool.preserve(**values)  # type: ignore[arg-type]


def test_preserves_native_canonically_and_mapped_only_as_evidence(tmp_path: Path) -> None:
    receipt = _preserve(tmp_path)
    destination = tmp_path / "preserved"
    native = destination / tool.NATIVE_RELATIVE
    evidence = destination / tool.MAPPED_EVIDENCE_RELATIVE

    assert native.is_file()
    assert evidence.is_file()
    assert not (destination / tool.MAPPED_CANONICAL_RELATIVE).exists()
    assert receipt["mapped_canonical_path_present"] is False
    assert receipt["network_contact"] is False
    record = json.loads((tmp_path / "preserved.checksums.json").read_text())
    assert record["format"] == write_preserved_root_checksums.FORMAT
    assert record["root"] == str(destination.resolve())
    assert [entry["path"] for entry in record["files"]] == sorted([
        tool.NATIVE_RELATIVE.as_posix(), tool.MAPPED_EVIDENCE_RELATIVE.as_posix()
    ])


def test_requires_exact_successful_completion_summary(tmp_path: Path) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    payload = json.loads(summary.read_text())
    payload["completed_logical"] = 97
    summary.write_text(json.dumps(payload))
    with pytest.raises(tool.PreservationError, match="completed_logical"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "checksums",
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()


@pytest.mark.parametrize("which", ["native", "mapped"])
def test_checksum_mismatch_leaves_no_outputs(tmp_path: Path, which: str) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    if which == "native":
        native_sha = "0" * 64
    else:
        mapped_sha = "0" * 64
    with pytest.raises(tool.PreservationError, match="checksum mismatch"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "checksums",
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()
    assert not (tmp_path / "checksums").exists()
    assert not list(tmp_path.glob(".preserved.preserving-*"))


@pytest.mark.parametrize("which", ["root", "native", "mapped", "summary"])
def test_refuses_symlink_inputs(tmp_path: Path, which: str) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    if which == "root":
        real = root
        root = tmp_path / "root-link"
        root.symlink_to(real, target_is_directory=True)
    elif which in {"native", "mapped"}:
        path = root / (tool.NATIVE_RELATIVE if which == "native" else tool.MAPPED_CANONICAL_RELATIVE)
        real = tmp_path / f"{which}-real"
        path.replace(real)
        path.symlink_to(real)
    else:
        real = tmp_path / "summary-real"
        summary.replace(real)
        summary.symlink_to(real)
    with pytest.raises(tool.PreservationError, match="symlink|regular|real directory"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "checksums",
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()


def test_no_clobber_for_root_or_checksum_record(tmp_path: Path) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    destination = tmp_path / "preserved"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("keep")
    with pytest.raises(tool.PreservationError, match="destination already exists"):
        tool.preserve(source_root=root, completion_summary=summary, destination=destination,
                      checksum_record=tmp_path / "checksums", expected_native_sha256=native_sha,
                      expected_mapped_sha256=mapped_sha)
    assert marker.read_text() == "keep"

    marker.unlink()
    destination.rmdir()
    record = tmp_path / "checksums"
    record.write_text("keep")
    with pytest.raises(tool.PreservationError, match="checksum record already exists"):
        tool.preserve(source_root=root, completion_summary=summary, destination=destination,
                      checksum_record=record, expected_native_sha256=native_sha,
                      expected_mapped_sha256=mapped_sha)
    assert record.read_text() == "keep"


def test_source_change_before_commit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    native = root / tool.NATIVE_RELATIVE
    original = tool._copy_pinned
    calls = 0

    def mutate_after_copy(source: Path, destination: Path, expected: str):
        nonlocal calls
        result = original(source, destination, expected)
        calls += 1
        if calls == 2:
            native.write_bytes(native.read_bytes() + b" ")
        return result

    monkeypatch.setattr(tool, "_copy_pinned", mutate_after_copy)
    with pytest.raises(tool.PreservationError, match="native source changed"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "checksums",
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()
    assert not (tmp_path / "checksums").exists()


def test_checksum_writer_failure_rolls_back_committed_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)

    def fail(root: Path, output: Path):
        raise write_preserved_root_checksums.PreservationError("injected")

    monkeypatch.setattr(tool.write_preserved_root_checksums, "write_record", fail)
    with pytest.raises(tool.PreservationError, match="checksum record"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "checksums",
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()
    assert not (tmp_path / "checksums").exists()


def test_checksum_race_never_clobbers_other_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, summary, native_sha, mapped_sha = _fixture(tmp_path)
    record = tmp_path / "checksums"

    def race(root: Path, output: Path):
        output.write_text("other writer\n")
        raise write_preserved_root_checksums.PreservationError("output must not exist")

    monkeypatch.setattr(tool.write_preserved_root_checksums, "write_record", race)
    with pytest.raises(tool.PreservationError, match="checksum record"):
        tool.preserve(source_root=root, completion_summary=summary,
                      destination=tmp_path / "preserved", checksum_record=record,
                      expected_native_sha256=native_sha, expected_mapped_sha256=mapped_sha)
    assert not (tmp_path / "preserved").exists()
    assert record.read_text() == "other writer\n"
