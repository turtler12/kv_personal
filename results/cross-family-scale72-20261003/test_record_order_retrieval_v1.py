from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import inspect_record_order_evaluation_v1 as inspector
import retrieve_record_order_training_v1 as transfer


def frozen_config(root: Path) -> None:
    source = Path(__file__).parent / "remote-evidence/record-order-v1/config.json"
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
        "schema_version": "scale72-record-order/v1", "updates": 128,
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
        "source_version": "record-order-src-v1",
        "source_manifest_sha256": transfer.TRAIN_SOURCE_SHA256, "completed": records,
    })
    return transfer.collect_training(root)


def evaluation_fixture(root: Path, accepted: bool = False) -> dict[str, Any]:
    name = inspector.EVALUATION
    frozen_config(root)
    write(root, f"{transfer.CANDIDATE}/train/DONE.json", {"fixture": True})
    stage = f"{name}/development"
    verdict = "ACCEPTED.json" if accepted else "REJECTED.json"
    for relative in inspector.evaluation_files(verdict):
        if relative.endswith(".jsonl"):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n" * (3840 if relative.endswith("paired-rows.jsonl") else 512))
        else:
            write(root, relative, {})
    source = Path(__file__).parent / "deployment-manifest-record-order-evaluation-v1.json"
    assert transfer.digest(source.read_bytes()) == inspector.EVAL_SOURCE_SHA256
    (root / inspector.EVAL_SOURCE / "deployment-manifest.json").write_bytes(source.read_bytes())
    done = {
        "accepted": accepted, "exit_code": 0 if accepted else 2, "raw_rows": 3840,
        "verdict": verdict, "acceptance_gates_nonempty": True,
        "selection_sha256": transfer.file_hash(root, f"{stage}/selection.json"),
        "paired_rows_sha256": transfer.file_hash(root, f"{stage}/paired-rows.jsonl"),
        "paired_summary_sha256": transfer.file_hash(root, f"{stage}/paired-summary.json"),
        "verdict_sha256": transfer.file_hash(root, f"{stage}/{verdict}"),
    }
    write(root, f"{stage}/DONE.json", done)
    record = {"stage": "development", "exit_code": done["exit_code"],
              "done_sha256": transfer.file_hash(root, f"{stage}/DONE.json")}
    write(root, f"{name}-development-exit.json", record)
    write(root, f"{name}-development-supervisor.json", {
        "campaign": name, "phase": "development", "source_version": inspector.EVAL_SOURCE,
        "training_campaign": transfer.CANDIDATE,
        "training_source_manifest_sha256": transfer.TRAIN_SOURCE_SHA256,
        "verified_training": {"candidate": transfer.CANDIDATE,
                              "config_sha256": transfer.TRAIN_CONFIG_SHA256,
                              "train_done_sha256": transfer.file_hash(root, f"{transfer.CANDIDATE}/train/DONE.json")},
        "evaluation_source_manifest_sha256": transfer.file_hash(
            root, f"{inspector.EVAL_SOURCE}/deployment-manifest.json"),
        "status": "development_complete_independent_audit_pending" if accepted else "development_rejected",
        "completed": [record],
    })
    return inspector.collect_evaluation(root)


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
    "record-order-v1-train-exit.json", "record-order-v1-smoke-exit.json",
    "record-order-v1-prepare-exit.json", "audit-record-order-v1-supervisor.json",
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


def test_evaluation_refuses_coherently_rebound_source_manifest(tmp_path):
    evaluation_fixture(tmp_path)
    relative = f"{inspector.EVAL_SOURCE}/deployment-manifest.json"
    write(tmp_path, relative, {"version": inspector.EVAL_SOURCE, "files": {"changed": "a" * 64}})
    receipt_path = f"{inspector.EVALUATION}-development-supervisor.json"
    receipt = transfer.read_json(tmp_path, receipt_path)
    receipt["evaluation_source_manifest_sha256"] = transfer.file_hash(tmp_path, relative)
    write(tmp_path, receipt_path, receipt)
    with pytest.raises(ValueError, match="frozen evaluation manifest/training proof"):
        inspector.collect_evaluation(tmp_path)


@pytest.mark.parametrize("field", ["candidate", "config_sha256", "train_done_sha256"])
def test_evaluation_refuses_changed_terminal_training_proof(tmp_path, field):
    evaluation_fixture(tmp_path)
    path = f"{inspector.EVALUATION}-development-supervisor.json"
    receipt = transfer.read_json(tmp_path, path)
    receipt["verified_training"][field] = "changed"
    write(tmp_path, path, receipt)
    with pytest.raises(ValueError, match="frozen evaluation manifest/training proof"):
        inspector.collect_evaluation(tmp_path)


def test_evaluation_refuses_changed_actual_config(tmp_path):
    evaluation_fixture(tmp_path)
    write(tmp_path, f"{transfer.CANDIDATE}/config.json", {"changed": True})
    with pytest.raises(ValueError, match="frozen evaluation manifest/training proof"):
        inspector.collect_evaluation(tmp_path)


@pytest.mark.parametrize("accepted", [False, True])
def test_completed_evaluation_allows_results_without_cases_or_final_data(tmp_path, accepted):
    result = evaluation_fixture(tmp_path, accepted)
    assert result["complete"] is True
    assert set(result["files"]) == inspector.evaluation_files(result["verdict"])
    assert len(result["files"]) == 20
    assert not any("/final/" in path or path.endswith("paired-cases.json") for path in result["files"])


@pytest.mark.parametrize("status", ["running", "failed", "validating_training"])
def test_incomplete_evaluation_returns_status_only(tmp_path, status):
    name = f"{inspector.EVALUATION}-development-supervisor.json"
    write(tmp_path, name, {"status": status})
    result = inspector.collect_evaluation(tmp_path)
    assert result["complete"] is False and result["files"] == {}


@pytest.mark.parametrize("relative", [
    "record-order-evaluation-v1-development-exit.json",
    "record-order-evaluation-v1/development/paired-rows.jsonl",
    "record-order-evaluation-src-v1/deployment-manifest.json",
])
def test_evaluation_refuses_hash_or_receipt_mutation(tmp_path, relative):
    evaluation_fixture(tmp_path)
    write(tmp_path, relative, {"mutated": True})
    with pytest.raises(ValueError):
        inspector.collect_evaluation(tmp_path)


def test_evaluation_refuses_truncated_selector(tmp_path):
    evaluation_fixture(tmp_path)
    relative = f"{inspector.EVALUATION}/development/selection-step-00064.jsonl"
    (tmp_path / relative).write_text("{}\n" * 511)
    with pytest.raises(ValueError, match="selection results are incomplete"):
        inspector.collect_evaluation(tmp_path)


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


@pytest.mark.parametrize("extra", ["../escape.json", "record-order-v1/train/checkpoints/step-00000.pt",
                                    "record-order-v1/prepare/schedule.json",
                                    "record-order-v1/prepare/record-order-augmentations.json",
                                    "record-order-v1/prepare/neighbor-negatives.json",
                                    "record-order-evaluation-v1/final/rows.jsonl"])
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


@pytest.mark.parametrize("kind", ["training", "development"])
def test_rendered_remote_program_runs_locally_without_ssh_or_private_files(tmp_path, monkeypatch, kind):
    if kind == "training":
        training_fixture(tmp_path)
    else:
        evaluation_fixture(tmp_path)
    monkeypatch.setattr(transfer, "REMOTE_ROOT", str(tmp_path))
    script = transfer.remote_script() if kind == "training" else inspector.evaluation_remote_script()
    call = subprocess.run([sys.executable, "-"], input=script, text=True, capture_output=True,
                          timeout=20, check=True)
    result = json.loads(call.stdout)
    assert result["complete"] is True and result["kind"] == kind


def test_training_main_does_not_install_while_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "HERE", tmp_path)
    monkeypatch.setattr(transfer, "run_remote", lambda script: {"complete": False, "files": {}})
    assert transfer.main() == 2
    assert not (tmp_path / "remote-evidence").exists()


def test_inspector_writes_only_snapshot_while_incomplete(tmp_path, monkeypatch):
    result = inspector.collect_evaluation(tmp_path / "remote")
    monkeypatch.setattr(inspector, "HERE", tmp_path / "local")
    monkeypatch.setattr(transfer, "run_remote", lambda script: result)
    inspector.main()
    files = [path for path in (tmp_path / "local").rglob("*") if path.is_file()]
    assert len(files) == 1 and files[0].parent.name == "snapshots"
