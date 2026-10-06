from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
import pytest

import training_phase as subject


def _binding(path: Path) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": subject.sha256(path),
    }


def test_predecessor_contract_allows_only_declared_objective_study_seams() -> None:
    predecessor_path = (
        Path(__file__).resolve().parents[2]
        / "olmo-granite-selected-layer-comparison-v1"
        / "training-resource-contract-v1/protocol-h100-v1.json"
    )
    predecessor = json.loads(predecessor_path.read_text())
    config = copy.deepcopy(predecessor)
    config["predecessor_config"] = _binding(predecessor_path)
    config["schema"] = subject.CONFIG_SCHEMA
    config["helpers"]["objective_switch"] = _binding(
        Path(__file__).with_name("objective_switch.py")
    )
    config["fresh_dev_acceptance"] = {"path": "/new-acceptance.json"}
    config["fresh_dev_cases"] = {"path": "/new-cases.json"}
    config["prospective_inputs"] = {"path": "/new-inputs.json"}
    config["plan"] = {"path": "/new-plan.md"}
    config["plan_approval"] = {"path": "/new-plan-review.json"}
    config["code"] = {"driver": {}, "launcher": {}}
    config["output_root"] = "/new/output"
    config["timeout_seconds"] = 5400
    config["inner_timeout_seconds"] = 5280
    config["training"]["objective"] = "kl_cache"
    subject.validate_predecessor_contract(config)

    config["cuda"] = {**config["cuda"], "minimum_free_bytes": 1}
    with pytest.raises(subject.TrainingPhaseError, match="undeclared predecessor"):
        subject.validate_predecessor_contract(config)


def test_schedule_is_exact_one_epoch_and_rejects_duplicates() -> None:
    order = [{"case_id": f"case-{index}"} for index in range(2048)]
    rows = subject.schedule(order)
    assert rows[0] == {"step": 1, "epoch": 1, "case_id": "case-0"}
    assert rows[-1] == {"step": 2048, "epoch": 1, "case_id": "case-2047"}
    order[-1] = {"case_id": "case-0"}
    with pytest.raises(subject.TrainingPhaseError, match="unique"):
        subject.schedule(order)


def test_fixed_schedule_rejects_coherently_reordered_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = subject.schedule(
        [{"case_id": f"case-{index}"} for index in range(subject.UPDATES)]
    )
    digest = subject.canonical(rows)
    monkeypatch.setattr(subject, "SCHEDULE_SHA256", digest)
    source_manifest = {"path": "/source.json", "bytes": 1, "sha256": "a" * 64}
    initialized = {"path": "/initialized.pt", "bytes": 2, "sha256": "b" * 64}
    optimizer = {
        "name": "AdamW",
        "lr": 1e-5,
        "eps": 1e-6,
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "foreach": False,
        "clip_norm": 1.0,
        "fresh_state": True,
    }
    prospective = {
        "schema": "olmo-granite-cache-supervision-prospective-inputs/v1",
        "accepted_evidence_bindings": {
            "accepted_training_source_manifest": source_manifest,
        },
        "fixed_training": {
            "schedule_sha256": digest,
            "initialized_checkpoint": initialized,
            "updates": 2048,
            "cases": 2048,
            "epochs": 1,
            "seed": subject.SEED,
            "scored_tokens": 64,
            "mapping": "primary_monotone",
            "optimizer": optimizer,
        },
    }
    config = {"initialized_checkpoint": initialized}
    subject.validate_fixed_schedule(rows, prospective, source_manifest, config)
    reordered = list(rows)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    prospective["fixed_training"]["schedule_sha256"] = subject.canonical(reordered)
    with pytest.raises(subject.TrainingPhaseError, match="schedule changed"):
        subject.validate_fixed_schedule(reordered, prospective, source_manifest, config)


def test_load_source_uses_stat_identity_without_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    capture = tmp_path / "source.pt"
    capture.write_bytes(b"tensor")
    source = type(
        "Tensor",
        (),
        {
            "ndim": 3,
            "shape": (32, 2, 8192),
            "dtype": "torch.float32",
            "requires_grad": False,
        },
    )()
    expected = {
        "schema": "olmo-granite-route-source-capture/v1",
        "case_id": "case",
        "article_sha256": "b" * 64,
        "source_geometry": {"tokens": 2},
        "prefix_ids": [1, 2],
        "source": source,
    }
    torch = type(
        "Torch",
        (),
        {
            "load": staticmethod(lambda *_a, **_k: expected),
            "isfinite": staticmethod(
                lambda _: type("Finite", (), {"all": lambda self: True})()
            ),
        },
    )()
    monkeypatch.setattr(
        subject, "sha256", lambda _: (_ for _ in ()).throw(AssertionError("rehash"))
    )
    observed = subject.load_source(
        {
            "case_id": "case",
            "provenance": "new_source_capture",
            "source_model_identity": subject.SOURCE_IDENTITY,
            "article_sha256": "b" * 64,
            "source_geometry": {"tokens": 2},
            "prefix_ids_sha256": subject.canonical([1, 2]),
            "shape": [32, 2, 8192],
            "dtype": "torch.float32",
            "stat_identity": {
                "path": str(capture),
                "bytes": capture.stat().st_size,
                "device": capture.stat().st_dev,
                "inode": capture.stat().st_ino,
                "mtime_ns": capture.stat().st_mtime_ns,
            },
            "file": {
                "path": str(capture),
                "bytes": capture.stat().st_size,
                "sha256": "a" * 64,
            },
        },
        torch,
    )
    assert observed is expected


def test_launcher_boundary_creates_exact_new_run_directory(tmp_path: Path) -> None:
    run = tmp_path / "run-v1"
    subject.prepare_output(run)
    assert run.is_dir() and not any(run.iterdir())
    with pytest.raises(FileExistsError):
        subject.prepare_output(run)


def test_validate_only_stats_training_sources_without_loading_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"not-read")
    identity = subject.stat_identity(source)
    config_path = tmp_path / "protocol.json"
    config_path.write_text("{}\n")
    claimed = subject.sha256(config_path)
    monkeypatch.setattr(
        subject,
        "validate_config",
        lambda *_args: {
            "operative_source_records": [
                {"file": {"path": str(source)}, "stat_identity": identity}
            ]
        },
    )
    monkeypatch.setattr(subject, "load_helpers", lambda _config: {"helper": object()})
    observed = subject.validate_only(config_path, claimed)
    assert observed["source_files_statted"] == 1
    assert observed["tensor_values_loaded"] == 0
    assert observed["dev_source_tensors_loaded"] == 0
    assert observed["cuda_initialized"] is False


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
    assert (
        subject.stat_check(
            {
                "path": str(checkpoint),
                "bytes": checkpoint.stat().st_size,
                "sha256": "a" * 64,
            }
        )
        == checkpoint
    )


def test_input_inventory_never_hashes_historical_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata_names = (
        "data",
        "data_readiness",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "initialization_acceptance",
        "initialization_result",
        "initialization_physical_closure",
        "initialized_checkpoint_metadata",
        "initialized_adapter_manifest",
        "seeded_control_metadata",
        "seeded_control_proof",
        "fresh_dev_acceptance",
        "fresh_dev_cases",
        "prospective_inputs",
        "manifest",
        "plan",
        "plan_approval",
        "predecessor_config",
    )
    config = {
        "helpers": {"helper": {"path": "/helper.py"}},
        "code": {"driver": {"path": "/driver.py"}},
        **{name: {"path": f"/{name}.json"} for name in metadata_names},
        "initialized_checkpoint": {"path": "/initialized.pt"},
        "seeded_control_checkpoint": {"path": "/control.pt"},
    }
    checked: list[str] = []
    statted: list[str] = []
    monkeypatch.setattr(subject, "check", lambda row: checked.append(row["path"]))
    monkeypatch.setattr(subject, "stat_check", lambda row: statted.append(row["path"]))
    subject.validate_file_inventory(config)
    assert not any(path.endswith(".pt") for path in checked)
    assert statted == ["/initialized.pt", "/control.pt"]


def test_optimizer_proof_requires_every_parameter_state() -> None:
    class Tensor:
        shape = (2,)

        def __init__(self, value: float = 1.0) -> None:
            self.value = value

        def item(self) -> float:
            return self.value

    parameter = Tensor()
    adapter = type(
        "Adapter",
        (),
        {
            "parameters": lambda self: iter([parameter]),
            "named_parameters": lambda self: iter([("weight", parameter)]),
        },
    )()
    torch = type(
        "Torch",
        (),
        {
            "isfinite": staticmethod(
                lambda _: type("Finite", (), {"all": lambda self: True})()
            )
        },
    )()
    optimizer = type("Optimizer", (), {"state": {}})()
    with pytest.raises(subject.TrainingPhaseError, match="every parameter"):
        subject.optimizer_state_proof(optimizer, adapter, torch, 1)
    optimizer = type(
        "Optimizer",
        (),
        {
            "state": {
                parameter: {
                    "step": Tensor(1),
                    "exp_avg": Tensor(),
                    "exp_avg_sq": Tensor(),
                }
            }
        },
    )()
    with pytest.raises(subject.TrainingPhaseError, match="state step"):
        subject.optimizer_state_proof(optimizer, adapter, torch, 2048)


def test_endpoint_change_proof_requires_same_structure_and_changed_tensor() -> None:
    start = {
        "manifest_sha256": "a" * 64,
        "tensor_count": 1,
        "tensors": [
            {
                "name": "weight",
                "shape": [2],
                "dtype": "torch.float32",
                "count": 2,
                "native_sha256": "b" * 64,
            }
        ],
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
    mapping = [min(index, 31) for index in range(40)]
    case_ids = [f"case-{index}" for index in range(16)]
    manifest = {"manifest_sha256": "a" * 64}
    proof_binding = {"path": "/proof.json", "bytes": 1, "sha256": "b" * 64}
    report = {
        "schema": "olmo-granite-selected-layer-initialization-report/v1",
        "case_ids": case_ids,
        "case_ids_sha256": subject.canonical(case_ids),
        "declarations": [{"case_id": case_id} for case_id in case_ids],
        "mapping": mapping,
        "mapping_sha256": subject.canonical(mapping),
        "ridge": 0.01,
        "maximum_tokens": 16384,
        "reports": [{"layer": layer} for layer in range(40)],
        "layers": 40,
        "adapter_manifest": manifest,
        "seeded_control_proof": proof_binding,
        **subject.FLAGS,
    }
    proof = {
        "schema": "olmo-granite-selected-layer-seeded-control-proof/v1",
        "dimensions": subject.DIMENSIONS,
        "mapping": "primary_monotone",
        "mapping_sha256": subject.canonical(mapping),
        "seed": subject.SEED,
        "pre_initialization_state_equal": True,
        "storage_aliased": False,
        "original_normalization_preserved": True,
        "state_rows": 14,
        **subject.FLAGS,
    }
    config = {
        "primary_mapping": mapping,
        "seeded_control_proof": proof_binding,
    }
    result = {}
    subject.validate_initialization_lineage(result, report, proof, manifest, config)
    changed_report = dict(report)
    changed_report["mapping"] = list(report["mapping"])
    changed_report["mapping"][0] = 1
    with pytest.raises(subject.TrainingPhaseError, match="initializer report"):
        subject.validate_initialization_lineage(
            result, changed_report, proof, manifest, config
        )
    changed_proof = dict(proof)
    changed_proof["storage_aliased"] = True
    with pytest.raises(subject.TrainingPhaseError, match="control proof"):
        subject.validate_initialization_lineage(
            result, report, changed_proof, manifest, config
        )


def test_result_contract_has_no_evaluation_or_quality_claim() -> None:
    assert subject.RESULT_SCHEMA == "olmo-granite-cache-supervision-training-result/v1"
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
    assert (
        modules["transfer_runtime"].mesh_architectures is modules["mesh_architectures"]
    )


def test_validate_only_keeps_cuda_uninitialized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({}))
    monkeypatch.setattr(
        subject, "validate_config", lambda *_: {"operative_source_records": []}
    )
    monkeypatch.setattr(
        subject,
        "load_helpers",
        lambda _: {name: object() for name in subject.HELPER_IMPORT_ORDER},
    )
    config = {"helpers": {name: {} for name in subject.HELPERS}}
    monkeypatch.setattr(json, "loads", lambda _text: config)
    fake_torch = type(
        "Torch",
        (),
        {"cuda": type("Cuda", (), {"is_initialized": staticmethod(lambda: False)})()},
    )()
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    receipt = subject.validate_only(config_path, "a" * 64)
    assert receipt["cuda_initialized"] is False
    assert receipt["imported_helpers"] == sorted(subject.HELPERS)


@pytest.mark.parametrize("signal_name", ["SIGALRM", "SIGTERM"])
def test_signal_handlers_raise_through_python_cleanup(signal_name: str) -> None:
    script = (
        "import os,signal,training_phase as s\n"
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


def test_runtime_timeouts_match_actual_prospective_contract() -> None:
    prospective = json.loads((Path(__file__).resolve().parent.parent / "prospective-inputs-v1.json").read_text())
    config = {"timeout_seconds": subject.TIMEOUT, "inner_timeout_seconds": subject.INNER_TIMEOUT}
    subject.validate_prospective_timeouts(config, prospective)
    with pytest.raises(subject.TrainingPhaseError, match="timeout bounds"):
        subject.validate_prospective_timeouts({**config, "timeout_seconds": 5399}, prospective)
    with pytest.raises(subject.TrainingPhaseError, match="timeout bounds"):
        subject.validate_prospective_timeouts({**config, "inner_timeout_seconds": 5279}, prospective)
