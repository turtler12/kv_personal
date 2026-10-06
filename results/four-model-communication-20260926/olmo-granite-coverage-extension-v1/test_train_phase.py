from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

import train_phase as subject


ROOT = Path(__file__).parent


def source_row(case_id: str, split: str) -> dict[str, object]:
    return {
        "case_id": case_id,
        "study_split": split,
        "provenance": "coverage_extension_new_source_capture",
        "file": {"path": f"/captures/{case_id}.pt", "bytes": 7, "sha256": "a" * 64},
    }


def operative_fixture() -> tuple[dict[str, Any], dict[str, Any], list[str], list[str]]:
    train_ids = [f"train-{index:04d}" for index in range(2048)]
    dev_ids = [f"dev-{index:02d}" for index in range(64)]
    full = {
        "records": [source_row(case_id, "training") for case_id in train_ids]
        + [source_row(case_id, "candidate_validation") for case_id in dev_ids]
    }
    source_binding = {"path": "/source.json", "bytes": 1, "sha256": "b" * 64}
    operative = {
        "schema": "olmo-granite-coverage-extension-training-source-manifest/v1",
        "source_manifest": dict(source_binding),
        "records": list(full["records"][:2048]),
        "case_ids": train_ids,
        "cases": 2048,
        "dev_case_ids_excluded": dev_ids,
        "dev_paths_excluded": [f"/captures/{case_id}.pt" for case_id in dev_ids],
        "source_only": True,
        **subject.FLAGS,
    }
    return operative, full, train_ids, dev_ids


def test_schedule_and_frozen_data_are_exactly_one_new_train_epoch() -> None:
    data = json.loads((ROOT / "data-v1" / "cases-v1.json").read_text())
    rows = subject.schedule(data["training_order"])
    assert len(rows) == 2048
    assert rows[0]["step"] == 1 and rows[-1]["step"] == 2048
    assert {row["case_id"] for row in rows}.isdisjoint(
        {row["id"] for row in data["validation_cases"]}
    )
    changed = list(data["training_order"])
    changed[-1] = dict(changed[0])
    with pytest.raises(subject.TrainingPhaseError, match="unique"):
        subject.schedule(changed)


def test_operative_manifest_is_exact_train_order_and_rejects_dev_paths() -> None:
    operative, full, train_ids, dev_ids = operative_fixture()
    rows = subject.validate_training_source_manifest(
        operative, full, operative["source_manifest"], train_ids, dev_ids
    )
    assert [row["case_id"] for row in rows] == train_ids
    changed = json.loads(json.dumps(operative))
    changed["records"][-1] = full["records"][-1]
    with pytest.raises(subject.TrainingPhaseError, match="operative TRAIN"):
        subject.validate_training_source_manifest(
            changed, full, operative["source_manifest"], train_ids, dev_ids
        )
    changed = json.loads(json.dumps(operative))
    changed["dev_paths_excluded"] = changed["dev_paths_excluded"][:-1]
    with pytest.raises(subject.TrainingPhaseError, match="operative TRAIN"):
        subject.validate_training_source_manifest(
            changed, full, operative["source_manifest"], train_ids, dev_ids
        )


def test_load_source_rejects_dev_before_tensor_read_and_uses_stat_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    capture = tmp_path / "source.pt"
    capture.write_bytes(b"tensor")
    loaded: list[Path] = []
    source = type("Tensor", (), {
        "ndim": 3, "shape": (32, 2, 8192), "dtype": "torch.float32",
        "requires_grad": False,
    })()
    payload = {
        "schema": "olmo-granite-coverage-extension-source-capture/v1",
        "case_id": "case", "article_sha256": "b" * 64,
        "source_geometry": {"tokens": 2}, "prefix_ids": [1, 2], "source": source,
    }
    torch = type("Torch", (), {
        "load": staticmethod(lambda path, **_kwargs: loaded.append(path) or payload),
        "isfinite": staticmethod(lambda _: type("Finite", (), {"all": lambda self: True})()),
    })()
    record = {
        "case_id": "case", "study_split": "training",
        "provenance": "coverage_extension_new_source_capture",
        "source_model_identity": subject.SOURCE_IDENTITY,
        "article_sha256": "b" * 64, "source_geometry": {"tokens": 2},
        "prefix_ids_sha256": subject.canonical([1, 2]),
        "shape": [32, 2, 8192], "dtype": "torch.float32",
        "stat_identity": {
            "path": str(capture), "bytes": capture.stat().st_size,
            "device": capture.stat().st_dev, "inode": capture.stat().st_ino,
            "mtime_ns": capture.stat().st_mtime_ns,
        },
        "file": {"path": str(capture), "bytes": capture.stat().st_size, "sha256": "a" * 64},
    }
    monkeypatch.setattr(subject, "sha256", lambda _: (_ for _ in ()).throw(AssertionError("rehash")))
    assert subject.load_source(record, torch) is payload
    assert loaded == [capture]
    changed = dict(record, study_split="candidate_validation")
    with pytest.raises(subject.TrainingPhaseError, match="TRAIN captures"):
        subject.load_source(changed, torch)
    assert loaded == [capture]


def test_save_endpoint_records_reset_optimizer_and_cumulative_lineage(tmp_path: Path) -> None:
    class Tensor:
        def detach(self) -> Tensor: return self
        def cpu(self) -> Tensor: return self
        def numel(self) -> int: return 2
        def element_size(self) -> int: return 4

    adapter = type("Adapter", (), {"state_dict": lambda self: {"weight": Tensor()}})()
    torch = type("Torch", (), {
        "save": staticmethod(lambda _payload, stream: stream.write(b"checkpoint")),
    })()
    roster = type("Roster", (), {
        "parameter_manifest": staticmethod(lambda *_args: {"manifest_sha256": "c" * 64}),
    })()
    metadata = subject.save_endpoint(
        adapter, tmp_path,
        {"tensor_budget": {"endpoint_bytes_maximum": 1 << 30, "disk_reserve_bytes": 0}},
        roster, torch,
    )
    assert metadata["label"] == "endpoint-04096"
    assert metadata["step"] == 4096
    assert metadata["prior_updates"] == metadata["added_updates"] == 2048
    assert metadata["cumulative_updates"] == 4096
    assert metadata["fresh_optimizer"] is True
    assert metadata["optimizer_state_resumed"] is False


def test_starting_checkpoint_stat_check_does_not_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "endpoint-02048.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(subject, "sha256", lambda _: (_ for _ in ()).throw(AssertionError("rehash")))
    assert subject.stat_check({
        "path": str(checkpoint), "bytes": checkpoint.stat().st_size,
        "sha256": "4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d",
    }) == checkpoint


def test_accepted_endpoint_stat_identity_rejects_same_size_replacement(tmp_path: Path) -> None:
    closure = json.loads((
        ROOT.parent / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1"
        / "evaluation-physical-closure-v1.json"
    ).read_text())
    checkpoint = {
        "path": "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "training-admission-retry-v1/attempt-v1/run-v1/training/adapter-endpoint-02048.pt",
        "bytes": 785536249,
        "sha256": "4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d",
    }
    accepted = subject.accepted_checkpoint_stat(closure, checkpoint)
    assert accepted == {
        "path": checkpoint["path"], "bytes": 785536249, "device": 64769,
        "inode": 168510348, "mtime_ns": 1790997538065716312,
    }
    fake = tmp_path / "endpoint.pt"
    fake.write_bytes(b"x" * 8)
    try:
        observed = subject.stat_identity(fake)
        assert subject.verify_stat_identity(fake, observed) == observed
        replaced = dict(observed, inode=observed["inode"] + 1)
        with pytest.raises(subject.TrainingPhaseError, match="physical identity"):
            subject.verify_stat_identity(fake, replaced)
        replaced = dict(observed, mtime_ns=observed["mtime_ns"] + 1)
        with pytest.raises(subject.TrainingPhaseError, match="physical identity"):
            subject.verify_stat_identity(fake, replaced)
    finally:
        fake.unlink()


def test_endpoint_change_proof_requires_structure_and_changed_content() -> None:
    start = {"manifest_sha256": "a" * 64, "tensor_count": 1, "tensors": [{
        "name": "weight", "shape": [2], "dtype": "torch.float32", "count": 2,
        "native_sha256": "b" * 64,
    }]}
    end = json.loads(json.dumps(start))
    with pytest.raises(subject.TrainingPhaseError, match="did not change"):
        subject.endpoint_change_proof(start, end)
    end["manifest_sha256"] = "c" * 64
    end["tensors"][0]["native_sha256"] = "d" * 64
    proof = subject.endpoint_change_proof(start, end)
    assert proof["starting_manifest_sha256"] == "a" * 64
    assert proof["changed_tensors"] == 1


def test_update_rows_bind_phase_and_cumulative_steps() -> None:
    first = subject.training_update_row(
        {"step": 1, "epoch": 1, "case_id": "case-a"}, {"mapped_kl": 2.0}
    )
    last = subject.training_update_row(
        {"step": 2048, "epoch": 1, "case_id": "case-z"}, {"mapped_kl": 1.0}
    )
    assert (first["phase_update"], first["prior_updates"], first["cumulative_update"]) == (1, 2048, 2049)
    assert (last["phase_update"], last["prior_updates"], last["cumulative_update"]) == (2048, 2048, 4096)
    with pytest.raises(subject.TrainingPhaseError, match="outside"):
        subject.training_update_row({"step": 2049}, {})


def test_contract_is_coverage_specific_and_plan_is_frozen() -> None:
    assert subject.CONFIG_SCHEMA == "olmo-granite-coverage-extension-training-config/v1"
    assert subject.RESULT_SCHEMA == "olmo-granite-coverage-extension-training-result/v1"
    assert subject.sha256(ROOT / "PLAN.md") == "a13af3172333e1a469842fc01dcb515f12bb01c21a9e26586fd9f67ee8a8ccbf"
    assert subject.INNER_TIMEOUT < subject.TIMEOUT
    assert all(value is False for value in subject.FLAGS.values())


def test_helper_bootstrap_uses_dependency_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in subject.HELPER_IMPORT_ORDER:
        source = "VALUE = 1\n"
        if name == "transfer_runtime":
            source = "import mesh_architectures\nVALUE = mesh_architectures.VALUE\n"
        (tmp_path / f"{name}.py").write_text(source)
    config = {"helpers": {name: subject.binding(tmp_path / f"{name}.py") for name in subject.HELPER_IMPORT_ORDER}}
    for name in subject.HELPER_IMPORT_ORDER:
        monkeypatch.delitem(__import__("sys").modules, name, raising=False)
    modules = subject.load_helpers(config)
    assert list(modules) == list(subject.HELPER_IMPORT_ORDER)
    assert modules["transfer_runtime"].mesh_architectures is modules["mesh_architectures"]


@pytest.mark.parametrize("signal_name", ["SIGALRM", "SIGTERM"])
def test_signal_handlers_raise_through_cleanup(signal_name: str) -> None:
    script = (
        "import os,signal,train_phase as s\n"
        "p=s.install_signal_handlers()\n"
        "try:\n"
        f" os.kill(os.getpid(), signal.{signal_name})\n"
        "except s.TrainingPhaseError as e:\n print(str(e))\n"
        "finally:\n s.restore_signal_handlers(p)\n"
    )
    completed = subprocess.run(
        [__import__("sys").executable, "-c", script], cwd=ROOT,
        check=True, capture_output=True, text=True,
    )
    assert "received signal" in completed.stdout
