from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import preserve_completed_lambda_outputs as tool


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "lambda"
    entries = []
    for index in range(6):
        directory = root / "results" / f"eval{index}@off" / "mapped" / "qwen3.5-4b__qwen3.8-27b"
        directory.mkdir(parents=True)
        base = directory / f"key{index}.jsonl"
        shard = directory / f"key{index}.shard0.jsonl"
        base.write_bytes((json.dumps({"header": {"result_key": f"key{index}"}}) + "\n" + json.dumps({"rid": f"base-{index}", "raw": "  keep  "}) + "\n").encode())
        shard.write_bytes((json.dumps({"header": {"result_key": f"key{index}", "shard": 0}}) + "\n" + json.dumps({"rid": f"shard-{index}", "raw": "<xml>keep</xml>"}) + "\n").encode())
        for label, path in ((f"cell_{index}_base", base), (f"cell_{index}_shard0", shard)):
            entries.append({"label": label, "path": str(path.resolve()), "sha256": _sha(path), "bytes": path.stat().st_size})
    metadata = tmp_path / "executor"
    metadata.mkdir()
    inventory = metadata / "sha256-inventory.json"
    entries.sort(key=lambda entry: entry["label"])
    inventory.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    summary = metadata / "summary.json"
    digest = hashlib.sha256((json.dumps(entries, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    summary.write_text(json.dumps({
        "format": tool.SUMMARY_FORMAT,
        "planned_logical": 4,
        "completed_logical": 4,
        "logical_coverage_exact": True,
        "inventory_sha256": digest,
    }, indent=2, sort_keys=True) + "\n")
    return root, summary, inventory


def test_preserves_byte_exact_families_and_executor_evidence(tmp_path: Path) -> None:
    root, summary, inventory = _fixture(tmp_path)
    destination, record = tmp_path / "preserved", tmp_path / "preserved.checksums.json"
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*.jsonl")}

    receipt = tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                            destination=destination, checksum_record=record)

    assert receipt["base_families"] == 6
    assert receipt["shards"] == 6
    assert receipt["row_normalization"] is False
    assert {path.relative_to(destination): path.read_bytes() for path in (destination / "results").rglob("*.jsonl")} == before
    assert (destination / tool.EVIDENCE_DIR / "summary.json").read_bytes() == summary.read_bytes()
    assert (destination / tool.EVIDENCE_DIR / "sha256-inventory.json").read_bytes() == inventory.read_bytes()
    frozen = json.loads(record.read_text())
    assert frozen["format"] == "qwen38-preserved-root-checksums-v1"
    assert frozen["root"] == str(destination.resolve())


def test_fails_closed_on_incomplete_summary_without_outputs(tmp_path: Path) -> None:
    root, summary, inventory = _fixture(tmp_path)
    value = json.loads(summary.read_text())
    value["completed_logical"] -= 1
    summary.write_text(json.dumps(value))
    destination, record = tmp_path / "preserved", tmp_path / "record.json"
    with pytest.raises(tool.PreservationError, match="did not complete"):
        tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                      destination=destination, checksum_record=record)
    assert not destination.exists()
    assert not record.exists()


def test_fails_closed_on_checksum_drift_and_existing_destination(tmp_path: Path) -> None:
    root, summary, inventory = _fixture(tmp_path)
    destination, record = tmp_path / "preserved", tmp_path / "record.json"
    next(root.rglob("*.shard0.jsonl")).write_text("changed\n")
    with pytest.raises(tool.PreservationError, match="differs from its inventory"):
        tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                      destination=destination, checksum_record=record)
    assert not destination.exists()
    destination.mkdir()
    with pytest.raises(tool.PreservationError, match="destination already exists"):
        tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                      destination=destination, checksum_record=record)


def test_rejects_orphan_shard_and_paths_outside_source_root(tmp_path: Path) -> None:
    root, summary, inventory = _fixture(tmp_path)
    entries = json.loads(inventory.read_text())
    entries = [entry for entry in entries if entry["label"] != "cell_0_base"]
    inventory.write_text(json.dumps(entries))
    digest = hashlib.sha256((json.dumps(entries, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    value = json.loads(summary.read_text())
    value["inventory_sha256"] = digest
    summary.write_text(json.dumps(value))
    with pytest.raises(tool.PreservationError, match="exact six complete base/shard families|orphan"):
        tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                      destination=tmp_path / "preserved", checksum_record=tmp_path / "record.json")

    root, summary, inventory = _fixture(tmp_path / "second")
    entries = json.loads(inventory.read_text())
    entries[0]["path"] = str(summary.resolve())
    entries.sort(key=lambda entry: entry["label"])
    inventory.write_text(json.dumps(entries))
    value = json.loads(summary.read_text())
    value["inventory_sha256"] = hashlib.sha256((json.dumps(entries, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    summary.write_text(json.dumps(value))
    with pytest.raises(tool.PreservationError, match="outside source root"):
        tool.preserve(source_root=root, executor_summary=summary, executor_inventory=inventory,
                      destination=tmp_path / "other", checksum_record=tmp_path / "other.json")
