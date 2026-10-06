from __future__ import annotations
import base64
import json
from pathlib import Path
from typing import Any
import pytest
import retrieve_hardest_record_color_training_v1 as transfer

def frozen_config(root: Path) -> None:
    source = Path(__file__).parent / "remote-evidence/hardest-record-color-v1/config.json"
    assert transfer.digest(source.read_bytes()) == transfer.TRAIN_CONFIG_SHA256
    target = root / transfer.CANDIDATE / "config.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def write(root: Path, relative: str, value: Any) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def training_fixture(root: Path) -> dict[str, Any]:
    name = transfer.CANDIDATE
    frozen_config(root)
    for field, relative in transfer.TRAIN_ARTIFACTS.items():
        if field == "events_sha256":
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps({"step": step}) + "\n" for step in range(1, 129)))
        else:
            write(root, relative, [{"step": step} for step in range(1, 129)]
                  if field == "coverage_sha256" else {})
    for relative in (f"{name}/prepare/DONE.json", f"{name}/prepare/independent-audit.json",
                     f"{name}/smoke/DONE.json"):
        write(root, relative, {})
    done = {
        "schema_version": "scale72-hardest-record-color/v1", "updates": 128,
        "captures_persisted": False, "development_or_final_evaluated": False,
        **{field: transfer.file_hash(root, relative) for field, relative in transfer.TRAIN_ARTIFACTS.items()},
    }
    write(root, f"{name}/train/DONE.json", done)
    records = []
    for stage in ("prepare", "smoke", "train"):
        record = {"stage": stage, "exit_code": 0,
                  "done_sha256": transfer.file_hash(root, f"{name}/{stage}/DONE.json")}
        write(root, f"{name}-{stage}-exit.json", record)
        if stage == "prepare":
            write(root, f"prepare-{name}-supervisor.json", {
                "status": "complete", "candidate": name,
                "source_manifest_sha256": transfer.TRAIN_SOURCE_SHA256, "completed": [record],
            })
        else:
            records.append(record)
    write(root, f"audit-{name}-supervisor.json", {
        "status": "complete", "candidate": name,
        "source_manifest_sha256": transfer.TRAIN_SOURCE_SHA256,
        "completed": [{"stage": "independent_preparation", "exit_code": 0,
                       "audit_sha256": transfer.file_hash(root, f"{name}/prepare/independent-audit.json")}],
    })
    write(root, f"{name}-supervisor.json", {
        "status": "training_complete_evaluation_pending", "phase": "gpu", "candidate": name,
        "source_version": "hardest-record-color-src-v1",
        "source_manifest_sha256": transfer.TRAIN_SOURCE_SHA256, "completed": records,
    })
    return transfer.collect_training(root)


@pytest.mark.parametrize("status", ["running", "failed", "starting", "validating_training"])
def test_running_training_never_reads_or_returns_aggregate_payloads(tmp_path, status):
    write(tmp_path, f"{transfer.CANDIDATE}-supervisor.json", {"status": status})
    result = transfer.collect_training(tmp_path)
    assert result["complete"] is False and result["files"] == {}
    assert not (tmp_path / transfer.CANDIDATE).exists()


def test_terminal_training_without_done_remains_incomplete(tmp_path):
    write(tmp_path, f"{transfer.CANDIDATE}-supervisor.json", {
        "status": "training_complete_evaluation_pending",
    })
    assert transfer.collect_training(tmp_path)["complete"] is False


def test_training_retrieves_only_six_aggregates_and_six_receipts(tmp_path):
    result = training_fixture(tmp_path)
    assert result["complete"] is True
    assert set(result["files"]) == transfer.TRAIN_FILES
    assert len(result["files"]) == 12
    for item in result["files"].values():
        raw = base64.b64decode(item["base64"])
        assert transfer.digest(raw) == item["sha256"] and len(raw) == item["bytes"]
    # Completion requires no local checkpoint, schedule, frozen data, or final path.
    assert not (tmp_path / transfer.CANDIDATE / "train/checkpoints").exists()
    assert not (tmp_path / transfer.CANDIDATE / "prepare/schedule.json").exists()


@pytest.mark.parametrize("artifact,field,value", [
    ("train/DONE.json", "updates", 127), ("train/DONE.json", "captures_persisted", True),
    ("train/DONE.json", "development_or_final_evaluated", True),
    ("train/DONE.json", "events_sha256", "0" * 64),
])
def test_training_refuses_inconsistent_done(tmp_path, artifact, field, value):
    training_fixture(tmp_path)
    relative = f"{transfer.CANDIDATE}/{artifact}"
    data = transfer.read_json(tmp_path, relative)
    data[field] = value
    write(tmp_path, relative, data)
    with pytest.raises(ValueError):
        transfer.collect_training(tmp_path)


@pytest.mark.parametrize("relative", [
    "hardest-record-color-v1-train-exit.json", "hardest-record-color-v1-smoke-exit.json",
    "hardest-record-color-v1-prepare-exit.json", "audit-hardest-record-color-v1-supervisor.json",
])
def test_training_refuses_unbound_terminal_receipts(tmp_path, relative):
    training_fixture(tmp_path)
    write(tmp_path, relative, {"exit_code": 0})
    with pytest.raises(ValueError):
        transfer.collect_training(tmp_path)


def test_training_aggregate_mutation_is_detected(tmp_path):
    training_fixture(tmp_path)
    path = tmp_path / transfer.TRAIN_ARTIFACTS["events_sha256"]
    path.write_text(path.read_text() + "{}\n")
    with pytest.raises(ValueError, match="aggregate hash"):
        transfer.collect_training(tmp_path)


def test_training_refuses_changed_frozen_config(tmp_path):
    training_fixture(tmp_path)
    write(tmp_path, f"{transfer.CANDIDATE}/config.json", {"mutated": True})
    with pytest.raises(ValueError, match="frozen training config"):
        transfer.collect_training(tmp_path)


def install(result, evidence, expected, monkeypatch):
    monkeypatch.setattr(transfer, "REMOTE_ROOT", result["remote_root"])
    return transfer.install_bundle(result, evidence, expected, "transfer.json", Path(transfer.__file__))


def test_installation_is_hash_verified_immutable_and_idempotent(tmp_path, monkeypatch):
    result = training_fixture(tmp_path / "remote")
    evidence = tmp_path / "local"
    manifest_path = install(result, evidence, transfer.TRAIN_FILES, monkeypatch)
    original = manifest_path.read_bytes()
    assert install(result, evidence, transfer.TRAIN_FILES, monkeypatch).read_bytes() == original
    manifest = json.loads(original)
    assert manifest["checkpoint_or_tensor_payloads_transferred"] is False
    assert manifest["frozen_dataset_contents_transferred"] is False
    assert manifest["final_artifacts_transferred"] is False
    for name, expected in manifest["artifact_sha256"].items():
        assert transfer.file_hash(evidence, name) == expected


@pytest.mark.parametrize("extra", ["../escape.json", "hardest-record-color-v1/train/checkpoints/step-00000.pt",
                                    "hardest-record-color-v1/prepare/schedule.json",
                                    "hardest-record-color-v1/prepare/record-order-augmentations.json",
                                    "hardest-record-color-v1/prepare/hardest-color-negatives.json",
                                    "hardest-record-color-evaluation-v1/final/rows.jsonl"])
def test_non_allowlisted_payloads_fail_before_any_local_write(tmp_path, monkeypatch, extra):
    result = training_fixture(tmp_path / "remote")
    result["files"][extra] = next(iter(result["files"].values()))
    evidence = tmp_path / "local"
    with pytest.raises(ValueError, match="non-allowlisted"):
        install(result, evidence, transfer.TRAIN_FILES, monkeypatch)
    assert not evidence.exists()


@pytest.mark.parametrize("kind", [None, "unknown", "final"])
def test_missing_or_unknown_kind_is_rejected_before_any_write(tmp_path, monkeypatch, kind):
    result = training_fixture(tmp_path / "remote")
    if kind is None:
        result.pop("kind")
    else:
        result["kind"] = kind
    evidence = tmp_path / "local"
    with pytest.raises(ValueError, match="non-allowlisted"):
        install(result, evidence, transfer.TRAIN_FILES, monkeypatch)
    assert not evidence.exists()


@pytest.mark.parametrize("field,replacement", [("sha256", "0" * 64), ("bytes", -1), ("base64", "***")])
def test_bad_transfer_encoding_or_hash_fails_before_writes(tmp_path, monkeypatch, field, replacement):
    result = training_fixture(tmp_path / "remote")
    next(iter(result["files"].values()))[field] = replacement
    with pytest.raises(ValueError):
        install(result, tmp_path / "local", transfer.TRAIN_FILES, monkeypatch)
    assert not (tmp_path / "local").exists()


def test_different_existing_evidence_is_preserved_without_partial_installs(tmp_path, monkeypatch):
    result = training_fixture(tmp_path / "remote")
    evidence = tmp_path / "local"
    relative = sorted(transfer.TRAIN_FILES)[-1]
    write(evidence, relative, {"existing": "preserve"})
    before = (evidence / relative).read_bytes()
    with pytest.raises(ValueError, match="preserve different existing evidence"):
        install(result, evidence, transfer.TRAIN_FILES, monkeypatch)
    assert (evidence / relative).read_bytes() == before
    assert [path for path in evidence.rglob("*") if path.is_file()] == [evidence / relative]


def test_local_symlink_is_rejected(tmp_path, monkeypatch):
    result = training_fixture(tmp_path / "remote")
    evidence, elsewhere = tmp_path / "local", tmp_path / "elsewhere"
    evidence.mkdir()
    elsewhere.mkdir()
    (evidence / transfer.CANDIDATE).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        install(result, evidence, transfer.TRAIN_FILES, monkeypatch)
    assert not list(elsewhere.iterdir())


def test_training_main_does_not_install_while_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "HERE", tmp_path)
    monkeypatch.setattr(transfer, "run_remote", lambda script: {"complete": False, "files": {}})
    assert transfer.main() == 2
    assert not (tmp_path / "remote-evidence").exists()



@pytest.mark.parametrize("relative", ["train/events.jsonl", "train/coverage.json"])
def test_private_training_identity_never_leaves_remote_bundle(tmp_path, relative):
    training_fixture(tmp_path)
    path = tmp_path / transfer.CANDIDATE / relative
    if relative.endswith(".jsonl"):
        path.write_text(json.dumps({"step": 1, "base_id": "PRIVATE_ID"}) + "\n")
    else:
        path.write_text(json.dumps([{"step": 1, "base_id": "PRIVATE_ID"}]))
    with pytest.raises(ValueError, match="private"):
        transfer.bundle_files(tmp_path, {f"{transfer.CANDIDATE}/{relative}"})


def test_remote_script_compiles_without_private_input_dependencies():
    compile(transfer.remote_script(), "remote-training-retrieval", "exec")


def test_incomplete_failure_receipt_returns_only_safe_summary(tmp_path):
    write(tmp_path, f"{transfer.CANDIDATE}-supervisor.json", {
        "status": "failed", "stage": "SECRET_CONTEXT", "pid": 123,
        "error": "SECRET_ANSWER", "traceback": "SECRET_PREFIX", "base_id": "SECRET_ID",
    })
    result = transfer.collect_training(tmp_path)
    assert result["supervisor"]["status"] == "failed"
    assert result["supervisor"]["has_error"] is True
    assert result["supervisor"]["stage"] is None
    assert "SECRET" not in json.dumps(result)


def test_install_rechecks_private_fields_before_any_write(tmp_path, monkeypatch):
    result = training_fixture(tmp_path / "remote")
    relative = f"{transfer.CANDIDATE}/train/coverage.json"
    raw = json.dumps([{"step": 1, "base_id": "PRIVATE_ID"}]).encode()
    result["files"][relative] = {
        "base64": base64.b64encode(raw).decode(), "bytes": len(raw), "sha256": transfer.digest(raw),
    }
    with pytest.raises(ValueError, match="private"):
        install(result, tmp_path / "local", transfer.TRAIN_FILES, monkeypatch)
    assert not (tmp_path / "local").exists()


def test_public_model_metadata_with_null_generation_prefix_is_permitted():
    models = Path(__file__).parent / "remote-evidence/record-order-v1/train/models.json"
    transfer.payload_private_free("train/models.json", models.read_bytes())
    transfer.payload_private_free("train/models.json", b'{"source":{"prefix":null}}')
    with pytest.raises(ValueError, match="private"):
        transfer.private_free({"source": {"prefix": "PRIVATE_CONTEXT"}})
    with pytest.raises(ValueError, match="private"):
        transfer.payload_private_free("train/models.json", b'{"source":{"eos_token_id":[1,2,3]}}')
    with pytest.raises(ValueError, match="private"):
        transfer.payload_private_free("train/events.jsonl", b'{"source":{"eos_token_id":[128001,128008,128009]}}')
