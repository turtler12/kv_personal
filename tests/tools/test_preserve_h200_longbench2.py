from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "tools/preserve_h200_longbench2.py"
SPEC = importlib.util.spec_from_file_location("preserve_h200_longbench2", MODULE)
assert SPEC and SPEC.loader
preserver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preserver)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preserves_pinned_result_and_writes_audit(tmp_path: Path) -> None:
    source = tmp_path / "isolated-longbench2.jsonl"
    destination = tmp_path / "preserved" / source.name
    audit = tmp_path / "audit" / "receipt.json"
    source.write_bytes(b'{"rid":"one","score":1}\n')
    expected = digest(source)
    receipt = preserver.preserve(source, destination, audit, expected)
    assert destination.read_bytes() == source.read_bytes()
    assert digest(destination) == expected
    assert json.loads(audit.read_text()) == receipt
    assert receipt["disposition"] == "created"
    assert receipt["network_contact"] is False


def test_checksum_mismatch_leaves_no_outputs(tmp_path: Path) -> None:
    source = tmp_path / "result.json"
    destination = tmp_path / "copy.json"
    audit = tmp_path / "receipt.json"
    source.write_text("result")
    with pytest.raises(preserver.PreservationError, match="source checksum mismatch"):
        preserver.preserve(source, destination, audit, "0" * 64)
    assert not destination.exists()
    assert not audit.exists()


def test_refuses_symlink_source_and_conflicting_destination(tmp_path: Path) -> None:
    source = tmp_path / "result.json"
    source.write_text("result")
    link = tmp_path / "source-link.json"
    link.symlink_to(source)
    with pytest.raises(preserver.PreservationError, match="regular file"):
        preserver.preserve(link, tmp_path / "copy", tmp_path / "audit", digest(source))
    destination = tmp_path / "copy"
    destination.write_text("different")
    with pytest.raises(preserver.PreservationError, match="existing destination checksum mismatch"):
        preserver.preserve(source, destination, tmp_path / "audit", digest(source))


def test_existing_exact_copy_is_audited_but_receipt_never_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "result.json"
    destination = tmp_path / "copy.json"
    audit = tmp_path / "receipt.json"
    source.write_text("same")
    destination.write_text("same")
    receipt = preserver.preserve(source, destination, audit, digest(source))
    assert receipt["disposition"] == "verified-existing"
    with pytest.raises(preserver.PreservationError, match="refusing to overwrite audit"):
        preserver.preserve(source, destination, audit, digest(source))


def test_rejects_invalid_pin_and_overlapping_paths(tmp_path: Path) -> None:
    source = tmp_path / "result.json"
    source.write_text("result")
    with pytest.raises(preserver.PreservationError, match="64 hexadecimal"):
        preserver.preserve(source, tmp_path / "copy", tmp_path / "audit", "not-a-digest")
    with pytest.raises(preserver.PreservationError, match="must be distinct"):
        preserver.preserve(source, source, tmp_path / "audit", digest(source))


def test_guarded_writes_stay_below_root_and_away_from_canonical_paths(tmp_path: Path) -> None:
    source = tmp_path / "native.shard0.jsonl"
    source.write_text("native evidence")
    root = tmp_path / "preserved"
    root.mkdir()
    canonical = tmp_path / "results" / "mapped.shard0.jsonl"
    outside = tmp_path / "outside.jsonl"
    with pytest.raises(preserver.PreservationError, match="must be below preservation root"):
        preserver.preserve(
            source,
            outside,
            root / "audit.json",
            digest(source),
            preservation_root=root,
            protected_paths=[canonical],
        )
    with pytest.raises(preserver.PreservationError, match="overlaps protected canonical path"):
        preserver.preserve(
            source,
            root / "evidence.jsonl",
            root / "audit.json",
            digest(source),
            preservation_root=root,
            protected_paths=[root],
        )
    assert not outside.exists()
    assert list(root.iterdir()) == []


def test_guarded_writes_reject_symlink_parent_before_copy(tmp_path: Path) -> None:
    source = tmp_path / "mapped-noncanonical.jsonl"
    source.write_text("mapped evidence")
    root = tmp_path / "preserved"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "escape").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(preserver.PreservationError, match="parent must not be a symlink"):
        preserver.preserve(
            source,
            root / "escape" / "copy.jsonl",
            root / "audit.json",
            digest(source),
            preservation_root=root,
            protected_paths=[tmp_path / "canonical-mapped"],
        )
    assert list(elsewhere.iterdir()) == []
    assert not (root / "audit.json").exists()


def test_guarded_preservation_records_root_and_protected_paths(tmp_path: Path) -> None:
    source = tmp_path / "native.shard0.jsonl"
    source.write_text("complete native shard")
    root = tmp_path / "preserved"
    root.mkdir()
    canonical = tmp_path / "canonical" / "mapped.shard0.jsonl"
    receipt = preserver.preserve(
        source,
        root / "native" / source.name,
        root / "audit" / "native.json",
        digest(source),
        preservation_root=root,
        protected_paths=[canonical],
    )
    assert receipt["preservation_root"] == str(root.resolve())
    assert receipt["protected_paths"] == [str(canonical.absolute())]
