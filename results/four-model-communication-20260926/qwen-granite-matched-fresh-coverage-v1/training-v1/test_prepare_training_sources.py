from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "matched_fresh_prepare_training_sources", HERE / "prepare_training_sources.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = subject
SPEC.loader.exec_module(subject)


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": subject.sha256_bytes(raw),
    }


def artifacts(tmp_path: Path) -> tuple[Path, Path, Path, Path, dict[str, Any]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    training = [
        {
            "id": f"train-{index:04d}",
            "study_split": "training",
            "article_sha256": f"{index + 1:064x}",
        }
        for index in range(960)
    ]
    validation = [
        {
            "id": f"dev-{index:04d}",
            "study_split": "candidate_validation",
            "article_sha256": f"{index + 2049:064x}",
        }
        for index in range(64)
    ]
    order = [
        {"step": index + 1, "epoch": 1, "case_id": row["id"]}
        for index, row in enumerate(training)
    ]
    data = {
        "schema": subject.DATA_SCHEMA,
        "training_cases": training,
        "validation_cases": validation,
        "training_order": order,
        "training_order_sha256": subject.canonical(order),
        "operative_training_ids": [row["case_id"] for row in order],
        "validation_ids": [row["id"] for row in validation],
    }
    data_path = tmp_path / "cases-v1.json"
    data_binding = dump(data_path, data)
    setattr(subject, "DATA_SHA256", data_binding["sha256"])
    all_rows = [*validation, *training]
    records = []
    for index, row in enumerate(all_rows):
        file_record = {
            "path": f"/remote/run/source/new/{index:04d}.pt",
            "bytes": index + 1,
            "sha256": f"{index + 3000:064x}",
        }
        records.append(
            {
                "case_id": row["id"],
                "order_index": index,
                "study_split": row["study_split"],
                "article_sha256": row["article_sha256"],
                "provenance": "matched_fresh_new_source_capture",
                "content_hash_computed_once_at_finalization": True,
                "file": file_record,
                **subject.FLAGS,
            }
        )
    source = {
        "schema": subject.SOURCE_SCHEMA,
        "records": records,
        "case_ids_sha256": subject.canonical([row["id"] for row in all_rows]),
        "total_cases": 1024,
        "training_cases": 960,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 1024,
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **subject.FLAGS,
    }
    source_path = tmp_path / "combined-manifest.json"
    source_binding = dump(source_path, source)
    physical = {
        "schema": subject.PHYSICAL_SCHEMA,
        "verdict": subject.PHYSICAL_VERDICT,
        "prehash_metadata_validated": True,
        "new_tensor_files_rehashed": 1024,
        "new_tensor_bindings": [row["file"] for row in records],
        "historical_tensor_files_statted": 0,
        "historical_tensor_files_rehashed": 0,
        "historical_tensor_files_transported": 0,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "config": {"path": "/remote/protocol.json", "bytes": 10, "sha256": "a" * 64},
        "result": {"path": "/remote/result.json", "bytes": 20, "sha256": "b" * 64},
        **subject.FLAGS,
    }
    physical_path = tmp_path / "physical.json"
    physical_binding = dump(physical_path, physical)
    acceptance = {
        "schema": subject.ACCEPTANCE_SCHEMA,
        "verdict": subject.ACCEPTANCE_VERDICT,
        "approved": True,
        "config_sha256": "a" * 64,
        "data": data_binding,
        "source_manifest": source_binding,
        "physical_closure": physical_binding,
        "result": physical["result"],
        **subject.FLAGS,
    }
    acceptance_path = tmp_path / "acceptance.json"
    dump(acceptance_path, acceptance)
    return data_path, source_path, acceptance_path, physical_path, source


def test_prepare_exact_train_manifest_excludes_dev_without_tensor_io(
    tmp_path: Path,
) -> None:
    data, source, acceptance, physical, combined = artifacts(tmp_path)
    result = subject.prepare(data, source, acceptance, physical)
    assert set(result) == {
        "schema",
        "source_manifest",
        "records",
        "case_ids",
        "cases",
        "dev_case_ids_excluded",
        "dev_paths_excluded",
        "source_only",
        *subject.FLAGS,
    }
    assert result["case_ids"] == [f"train-{index:04d}" for index in range(960)]
    assert result["records"] == combined["records"][64:]
    assert result["dev_case_ids_excluded"] == [
        f"dev-{index:04d}" for index in range(64)
    ]
    assert result["dev_paths_excluded"] == [
        f"/remote/run/source/new/{index:04d}.pt" for index in range(64)
    ]
    assert not any(Path(path).exists() for path in result["dev_paths_excluded"])
    assert result["source_only"] is True
    assert all(result[key] is False for key in subject.FLAGS)


def test_rejects_source_order_and_dev_leakage(tmp_path: Path) -> None:
    data, source_path, acceptance, physical, source = artifacts(tmp_path)
    source["records"][0], source["records"][960] = (
        source["records"][960],
        source["records"][0],
    )
    dump(source_path, source)
    with pytest.raises(subject.TrainingSourceError, match="manifest"):
        subject.prepare(data, source_path, acceptance, physical)


def test_rejects_unaccepted_or_physically_changed_capture(tmp_path: Path) -> None:
    data, source, acceptance_path, physical_path, _ = artifacts(tmp_path)
    acceptance = json.loads(acceptance_path.read_text())
    acceptance["approved"] = False
    dump(acceptance_path, acceptance)
    with pytest.raises(subject.TrainingSourceError, match="acceptance"):
        subject.prepare(data, source, acceptance_path, physical_path)

    data, source, acceptance_path, physical_path, _ = artifacts(tmp_path / "second")
    physical = json.loads(physical_path.read_text())
    physical["new_tensor_bindings"][0]["sha256"] = "f" * 64
    dump(physical_path, physical)
    acceptance = json.loads(acceptance_path.read_text())
    acceptance["physical_closure"] = {
        **acceptance["physical_closure"],
        "bytes": physical_path.stat().st_size,
        "sha256": subject.sha256_bytes(physical_path.read_bytes()),
    }
    dump(acceptance_path, acceptance)
    with pytest.raises(subject.TrainingSourceError, match="physical source binding"):
        subject.prepare(data, source, acceptance_path, physical_path)


def test_output_is_atomic_and_no_overwrite(tmp_path: Path) -> None:
    data, source, acceptance, physical, _ = artifacts(tmp_path)
    output = tmp_path / "training-source-manifest-v1.json"
    value = subject.prepare(data, source, acceptance, physical)
    subject.write_new(output, value)
    assert json.loads(output.read_text()) == value
    assert not list(tmp_path.glob(".*.tmp"))
    with pytest.raises(FileExistsError):
        subject.write_new(output, value)


def test_data_pin_is_fail_closed(tmp_path: Path) -> None:
    data, source, acceptance, physical, _ = artifacts(tmp_path)
    setattr(subject, "DATA_SHA256", "0" * 64)
    with pytest.raises(subject.TrainingSourceError, match="data changed"):
        subject.prepare(data, source, acceptance, physical)


def test_metadata_reader_rejects_symlink_and_tensor(tmp_path: Path) -> None:
    target = tmp_path / "actual.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        subject.read_json(link)
    with pytest.raises(subject.TrainingSourceError, match="metadata JSON"):
        subject.read_json(tmp_path / "unread.pt")


def test_reader_detects_path_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "actual.json"
    target.write_text("{}")
    original = subject.os.fstat
    calls = 0

    def replaced(fd: int) -> Any:
        nonlocal calls
        result = original(fd)
        calls += 1
        if calls == 2:
            replacement = tmp_path / "new.json"
            replacement.write_text("{}")
            replacement.replace(target)
        return result

    monkeypatch.setattr(subject.os, "fstat", replaced)
    with pytest.raises(subject.TrainingSourceError, match="changed during read"):
        subject.read_json(target)


def test_rejects_dev_path_alias_in_training(tmp_path: Path) -> None:
    data, source_path, acceptance_path, physical_path, source = artifacts(tmp_path)
    source["records"][64]["file"]["path"] = source["records"][0]["file"]["path"]
    dump(source_path, source)
    with pytest.raises(subject.TrainingSourceError, match="provenance"):
        subject.prepare(data, source_path, acceptance_path, physical_path)
