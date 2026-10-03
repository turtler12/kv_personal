from __future__ import annotations

import json
import subprocess
from pathlib import Path
import pytest

import train_phase as subject


def test_schedule_is_exact_one_epoch_and_rejects_duplicates() -> None:
    order = [{"case_id": f"case-{index}"} for index in range(2048)]
    rows = subject.schedule(order)
    assert rows[0] == {"step": 1, "epoch": 1, "case_id": "case-0"}
    assert rows[-1] == {"step": 2048, "epoch": 1, "case_id": "case-2047"}
    order[-1] = {"case_id": "case-0"}
    with pytest.raises(subject.TrainingPhaseError, match="unique"):
        subject.schedule(order)


def test_load_source_uses_stat_identity_without_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    capture = tmp_path / "source.pt"
    capture.write_bytes(b"tensor")
    source = type("Tensor", (), {
        "ndim": 3, "shape": (32, 2, 8192), "dtype": "torch.float32",
        "requires_grad": False,
    })()
    expected = {
        "schema": "olmo-granite-route-source-capture/v1",
        "case_id": "case", "article_sha256": "b" * 64,
        "source_geometry": {"tokens": 2}, "prefix_ids": [1, 2], "source": source,
    }
    torch = type("Torch", (), {
        "load": staticmethod(lambda *_a, **_k: expected),
        "isfinite": staticmethod(lambda _: type("Finite", (), {"all": lambda self: True})()),
    })()
    monkeypatch.setattr(subject, "sha256", lambda _: (_ for _ in ()).throw(AssertionError("rehash")))
    observed = subject.load_source({
        "case_id": "case",
        "provenance": "new_source_capture",
        "source_model_identity": subject.SOURCE_IDENTITY,
        "article_sha256": "b" * 64,
        "source_geometry": {"tokens": 2},
        "prefix_ids_sha256": subject.canonical([1, 2]),
        "shape": [32, 2, 8192],
        "dtype": "torch.float32",
        "stat_identity": {
            "path": str(capture), "bytes": capture.stat().st_size,
            "device": capture.stat().st_dev, "inode": capture.stat().st_ino,
            "mtime_ns": capture.stat().st_mtime_ns,
        },
        "file": {
            "path": str(capture), "bytes": capture.stat().st_size, "sha256": "a" * 64,
        },
    }, torch)
    assert observed is expected


def test_launcher_boundary_creates_exact_new_run_directory(tmp_path: Path) -> None:
    run = tmp_path / "run-v1"
    subject.prepare_output(run)
    assert run.is_dir() and not any(run.iterdir())
    with pytest.raises(FileExistsError):
        subject.prepare_output(run)


def test_initialized_checkpoint_stat_check_does_not_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "initialized.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        subject,
        "sha256",
        lambda _: (_ for _ in ()).throw(AssertionError("checkpoint rehashed")),
    )
    assert subject.stat_check({
        "path": str(checkpoint), "bytes": checkpoint.stat().st_size, "sha256": "a" * 64,
    }) == checkpoint


def test_optimizer_proof_requires_every_parameter_state() -> None:
    class Tensor:
        shape = (2,)
        def __init__(self, value: float = 1.0) -> None:
            self.value = value
        def item(self) -> float:
            return self.value

    parameter = Tensor()
    adapter = type("Adapter", (), {
        "parameters": lambda self: iter([parameter]),
        "named_parameters": lambda self: iter([("weight", parameter)]),
    })()
    torch = type("Torch", (), {"isfinite": staticmethod(lambda _: type("Finite", (), {"all": lambda self: True})())})()
    optimizer = type("Optimizer", (), {"state": {}})()
    with pytest.raises(subject.TrainingPhaseError, match="every parameter"):
        subject.optimizer_state_proof(optimizer, adapter, torch, 1)
    optimizer = type("Optimizer", (), {"state": {
        parameter: {"step": Tensor(1), "exp_avg": Tensor(), "exp_avg_sq": Tensor()}
    }})()
    with pytest.raises(subject.TrainingPhaseError, match="state step"):
        subject.optimizer_state_proof(optimizer, adapter, torch, 2048)


def test_endpoint_change_proof_requires_same_structure_and_changed_tensor() -> None:
    start = {
        "manifest_sha256": "a" * 64,
        "tensor_count": 1,
        "tensors": [{
            "name": "weight", "shape": [2], "dtype": "torch.float32", "count": 2,
            "native_sha256": "b" * 64,
        }],
    }
    end = json.loads(json.dumps(start))
    with pytest.raises(subject.TrainingPhaseError, match="did not change"):
        subject.endpoint_change_proof(start, end)
    end["manifest_sha256"] = "c" * 64
    end["tensors"][0]["native_sha256"] = "d" * 64
    proof = subject.endpoint_change_proof(start, end)
    assert proof["changed_tensors"] == 1
    end["tensors"][0]["shape"] = [3]
    with pytest.raises(subject.TrainingPhaseError, match="structure"):
        subject.endpoint_change_proof(start, end)


def test_actual_accepted_initializer_lineage_and_hostile_mutations() -> None:
    route = Path(__file__).parent
    fit = route.parent / "olmo-granite-adapter-fit-v1" / "retrieved-v4" / "run-v1"
    data = json.loads((route / "data-v1" / "cases-v1.json").read_text())
    result = json.loads((fit / "result.json").read_text())
    report_path = fit / "initialization" / "report.json"
    proof_path = fit / "initialization" / "seeded-control-proof.json"
    report = json.loads(report_path.read_text())
    proof = json.loads(proof_path.read_text())
    config = {
        "initialization_report": subject.binding(report_path),
        "seeded_control_proof": subject.binding(proof_path),
    }
    result["initialization"] = config["initialization_report"]
    subject.validate_initialization_lineage(
        data, result, report, proof, report["adapter_manifest"], config
    )
    changed_report = dict(report)
    changed_report["mapping"] = list(report["mapping"])
    changed_report["mapping"][0] = 1
    with pytest.raises(subject.TrainingPhaseError, match="initializer report"):
        subject.validate_initialization_lineage(
            data, result, changed_report, proof, report["adapter_manifest"], config
        )
    changed_proof = dict(proof)
    changed_proof["storage_aliased"] = True
    with pytest.raises(subject.TrainingPhaseError, match="control proof"):
        subject.validate_initialization_lineage(
            data, result, report, changed_proof, report["adapter_manifest"], config
        )


def test_result_contract_has_no_evaluation_or_quality_claim() -> None:
    assert subject.RESULT_SCHEMA == "olmo-granite-route-training-result/v1"
    assert subject.UPDATES == 2048
    assert subject.INNER_TIMEOUT < subject.TIMEOUT
    assert all(value is False for value in subject.FLAGS.values())


def test_helper_bootstrap_uses_canonical_dependency_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in subject.HELPER_IMPORT_ORDER:
        source = "VALUE = 1\n"
        if name == "transfer_runtime":
            source = "import mesh_architectures\nVALUE = mesh_architectures.VALUE\n"
        (tmp_path / f"{name}.py").write_text(source)
    config = {
        "helpers": {
            name: subject.binding(tmp_path / f"{name}.py")
            for name in subject.HELPER_IMPORT_ORDER
        }
    }
    for name in subject.HELPER_IMPORT_ORDER:
        monkeypatch.delitem(__import__("sys").modules, name, raising=False)
    modules = subject.load_helpers(config)
    assert list(modules) == list(subject.HELPER_IMPORT_ORDER)
    assert modules["transfer_runtime"].mesh_architectures is modules["mesh_architectures"]


def test_validate_only_keeps_cuda_uninitialized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({}))
    monkeypatch.setattr(subject, "validate_config", lambda *_: {})
    monkeypatch.setattr(
        subject,
        "load_helpers",
        lambda _: {name: object() for name in subject.HELPER_IMPORT_ORDER},
    )
    config = {"helpers": {name: {} for name in subject.HELPERS}}
    monkeypatch.setattr(json, "loads", lambda _text: config)
    fake_torch = type("Torch", (), {"cuda": type("Cuda", (), {"is_initialized": staticmethod(lambda: False)})()})()
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    receipt = subject.validate_only(config_path, "a" * 64)
    assert receipt["cuda_initialized"] is False
    assert receipt["imported_helpers"] == sorted(subject.HELPERS)


@pytest.mark.parametrize("signal_name", ["SIGALRM", "SIGTERM"])
def test_signal_handlers_raise_through_python_cleanup(signal_name: str) -> None:
    script = (
        "import os,signal,train_phase as s\n"
        "p=s.install_signal_handlers()\n"
        "try:\n"
        f" os.kill(os.getpid(), signal.{signal_name})\n"
        "except s.TrainingPhaseError as e:\n"
        " print(str(e))\n"
        "finally:\n"
        " s.restore_signal_handlers(p)\n"
    )
    completed = subprocess.run(
        [__import__("sys").executable, "-c", script],
        cwd=Path(__file__).parent,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "received signal" in completed.stdout
