from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import training_phase as subject


ROOT = Path(__file__).parent


def source_row(case_id: str, split: str) -> dict[str, object]:
    return {
        "case_id": case_id,
        "study_split": split,
        "provenance": "coverage_960_new_source_capture",
        "file": {"path": f"/captures/{case_id}.pt", "bytes": 7, "sha256": "a" * 64},
    }


def operative_fixture() -> tuple[dict[str, Any], dict[str, Any], list[str], list[str]]:
    train_ids = [f"train-{index:04d}" for index in range(960)]
    dev_ids = [f"dev-{index:02d}" for index in range(64)]
    full = {
        "records": [source_row(case_id, "training") for case_id in train_ids]
        + [source_row(case_id, "candidate_validation") for case_id in dev_ids]
    }
    source_binding = {"path": "/source.json", "bytes": 1, "sha256": "b" * 64}
    operative = {
        "schema": "qwen-granite-coverage-960-training-source-manifest/v1",
        "source_manifest": dict(source_binding),
        "records": list(full["records"][:960]),
        "case_ids": train_ids,
        "cases": 960,
        "dev_case_ids_excluded": dev_ids,
        "dev_paths_excluded": [f"/captures/{case_id}.pt" for case_id in dev_ids],
        "source_only": True,
        **subject.FLAGS,
    }
    return operative, full, train_ids, dev_ids


def test_schedule_and_frozen_data_are_exactly_one_new_train_epoch() -> None:
    data = json.loads((ROOT.parent.parent / "qwen-granite-coverage-960-v1/data-v1/cases-v1.json").read_text())
    rows = subject.schedule(data["training_order"])
    assert len(rows) == 960
    assert rows[0]["step"] == 1 and rows[-1]["step"] == 960
    assert {row["case_id"] for row in rows}.isdisjoint(
        {row["id"] for row in data["validation_cases"]}
    )
    changed = list(data["training_order"])
    changed[-1] = dict(changed[0])
    with pytest.raises(subject.TrainingPhaseError, match="unique"):
        subject.schedule(changed)
    changed = list(reversed(data["training_order"]))
    with pytest.raises(subject.TrainingPhaseError, match="accepted 960-case"):
        subject.schedule(changed)


def test_fresh_dev_gate_is_metadata_only_balanced_and_fail_closed() -> None:
    rows = []
    for bucket in ("approximately-256", "approximately-512"):
        for quartile in ("q1", "q2", "q3", "q4"):
            for index in range(8):
                case_id = f"{bucket}-{quartile}-{index}"
                rows.append({
                    "id": case_id,
                    "article_sha256": subject.canonical([case_id, "article"]),
                    "study_split": "candidate_validation",
                    "prefix_bucket": bucket,
                    "granite_prefix_quantile_stratum": quartile,
                })
    ids = [row["id"] for row in rows]
    candidate = {
        "schema": "qwen-granite-repeat-pass-fresh-dev-preparation/v1",
        "cases": rows,
        "case_ids": ids,
        "case_ids_sha256": subject.canonical(ids),
    }
    candidate_binding = {"path": "/candidate.json", "bytes": 7, "sha256": "a" * 64}
    acceptance = {
        "schema": "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT",
        "approved": True,
        "candidate": dict(candidate_binding),
        "cases": 64,
        "ordered_case_ids_sha256": subject.canonical(ids),
        "final_dev_frozen": True,
        **subject.FLAGS,
    }
    assert subject.validate_fresh_dev(candidate, acceptance, candidate_binding) == ids
    changed = json.loads(json.dumps(candidate))
    changed["cases"][-1]["article_sha256"] = changed["cases"][0]["article_sha256"]
    with pytest.raises(subject.TrainingPhaseError, match="cohort structure"):
        subject.validate_fresh_dev(changed, acceptance, candidate_binding)
    changed_acceptance = dict(acceptance, final_dev_frozen=False)
    with pytest.raises(subject.TrainingPhaseError, match="prerequisite"):
        subject.validate_fresh_dev(candidate, changed_acceptance, candidate_binding)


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
        "ndim": 3, "shape": (36, 2, 2048), "dtype": "torch.float32",
        "requires_grad": False,
    })()
    payload = {
        "schema": "qwen-granite-coverage-960-source-capture/v1",
        "case_id": "case", "article_sha256": "b" * 64,
        "source_geometry": {"tokens": 2}, "prefix_ids": [1, 2], "source": source,
    }
    torch = type("Torch", (), {
        "load": staticmethod(lambda path, **_kwargs: loaded.append(path) or payload),
        "isfinite": staticmethod(lambda _: type("Finite", (), {"all": lambda self: True})()),
    })()
    record = {
        "case_id": "case", "study_split": "training",
        "provenance": "coverage_960_new_source_capture",
        "source_model_identity": subject.SOURCE_IDENTITY,
        "article_sha256": "b" * 64, "source_geometry": {"tokens": 2},
        "prefix_ids_sha256": subject.canonical([1, 2]),
        "shape": [36, 2, 2048], "dtype": "torch.float32",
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

    def replace_during_load(path: Path, **_kwargs: object) -> dict[str, object]:
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(b"tensor")
        replacement.replace(path)
        return payload

    replacing_torch = type("ReplacingTorch", (), {
        "load": staticmethod(replace_during_load),
        "isfinite": staticmethod(
            lambda _: type("Finite", (), {"all": lambda self: True})()
        ),
    })()
    with pytest.raises(subject.TrainingPhaseError, match="changed during load"):
        subject.load_source(record, replacing_torch)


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
    assert metadata["label"] == "endpoint-02496"
    assert metadata["step"] == 2496
    assert metadata["prior_updates"] == 1536 and metadata["added_updates"] == 960
    assert metadata["cumulative_updates"] == 2496
    assert metadata["fresh_optimizer"] is True
    assert metadata["optimizer_state_resumed"] is False


def test_starting_checkpoint_stat_check_does_not_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "prior-endpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(subject, "sha256", lambda _: (_ for _ in ()).throw(AssertionError("rehash")))
    assert subject.stat_check({
        "path": str(checkpoint), "bytes": checkpoint.stat().st_size,
        "sha256": "0a4ef148ca330a493d107d6e36d914a1f813b934e0a4fa459190b20ff3e3e620",
    }) == checkpoint


def test_output_path_is_exact_isolated_run_root(tmp_path: Path) -> None:
    config = {"output_root": str(tmp_path / "attempt-v1")}
    subject.validate_output_path(config, tmp_path / "attempt-v1" / "run-v1")
    with pytest.raises(subject.TrainingPhaseError, match="output path"):
        subject.validate_output_path(config, tmp_path / "run-v1")


def test_accepted_endpoint_stat_identity_rejects_same_size_replacement(tmp_path: Path) -> None:
    closure = json.loads((ROOT.parent.parent / "qwen-granite-coverage-extension-v1"
        / "training-v1/training-physical-closure-v1.json").read_text())
    accepted = closure["endpoint_stat"]
    assert accepted["path"].endswith("adapter-endpoint-00576.pt")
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


def test_optimizer_proof_requires_fresh_adamw_contract_and_final_step() -> None:
    class Value:
        def __init__(self, shape: tuple[int, ...], scalar: float = 0.0) -> None:
            self.shape = shape
            self.scalar = scalar

        def item(self) -> float:
            return self.scalar

    parameter = Value((2,))
    adapter = type("Adapter", (), {
        "parameters": lambda self: iter([parameter]),
        "named_parameters": lambda self: iter([("weight", parameter)]),
    })()
    class Optimizer:
        def __init__(self) -> None:
            self.state = {parameter: {
                "step": Value((), 960.0), "exp_avg": Value((2,)),
                "exp_avg_sq": Value((2,)),
            }}
            self.param_groups = [{
                "params": [parameter], "lr": 1e-5, "eps": 1e-6,
                "weight_decay": 0.01, "foreach": False,
                "betas": (0.9, 0.999),
            }]

    optimizer = Optimizer()
    torch = type("Torch", (), {
        "isfinite": staticmethod(lambda _: type("Finite", (), {"all": lambda self: True})()),
    })()
    proof = subject.optimizer_state_proof(optimizer, adapter, torch, 960)
    assert proof["expected_step"] == 960
    optimizer.param_groups[0]["lr"] = 2e-5
    with pytest.raises(subject.TrainingPhaseError, match="AdamW group"):
        subject.optimizer_state_proof(optimizer, adapter, torch, 960)


def test_update_rows_bind_phase_and_cumulative_steps() -> None:
    first = subject.training_update_row(
        {"step": 1, "epoch": 1, "case_id": "case-a"}, {"mapped_kl": 2.0}
    )
    last = subject.training_update_row(
        {"step": 960, "epoch": 1, "case_id": "case-z"}, {"mapped_kl": 1.0}
    )
    assert (first["phase_update"], first["prior_updates"], first["cumulative_update"]) == (1, 1536, 1537)
    assert (last["phase_update"], last["prior_updates"], last["cumulative_update"]) == (960, 1536, 2496)
    with pytest.raises(subject.TrainingPhaseError, match="outside"):
        subject.training_update_row({"step": 961}, {})


def test_contract_is_repeat_pass_specific_and_plan_is_frozen() -> None:
    assert subject.CONFIG_SCHEMA == "qwen-granite-repeat-pass-training-config/v1"
    assert subject.RESULT_SCHEMA == "qwen-granite-repeat-pass-training-result/v1"
    assert subject.sha256(ROOT.parent / "PLAN.md") == "701cb2d744bfe91d447b77858596edc03e960ff06e920971b0eed9698871a1f0"
    assert subject.INNER_TIMEOUT < subject.TIMEOUT
    assert "quartile_clarification" in subject.TOP_KEYS
    assert "checkpoint_stat_anchors" not in subject.TOP_KEYS
    assert all(value is False for value in subject.FLAGS.values())


def test_actual_quartile_clarification_is_bound_to_training_order() -> None:
    data = json.loads((ROOT.parent.parent / "qwen-granite-coverage-960-v1/data-v1/cases-v1.json").read_text())
    clarification = json.loads((ROOT.parent.parent / "qwen-granite-coverage-960-v1/quartile-clarification-v1.json").read_text())
    subject.validate_quartile_clarification(clarification, data)
    changed = json.loads(json.dumps(clarification))
    changed["selected_counts"]["training"]["approximately-256"]["q1"] = 121
    with pytest.raises(subject.TrainingPhaseError, match="quartile clarification"):
        subject.validate_quartile_clarification(changed, data)


def test_actual_accepted_prior_training_endpoint_matches_frozen_prerequisite() -> None:
    prior = ROOT.parent.parent / "qwen-granite-coverage-960-v1/training-v1"
    closure = json.loads((prior / "training-physical-closure-v1.json").read_text())
    acceptance = json.loads((prior / "training-independent-acceptance-v1.json").read_text())
    result = json.loads((prior / "retrieved-training-v1/run-v1/result.json").read_text())
    assert closure["new_endpoint_files_rehashed"] == 1
    assert closure["result"]["sha256"] == acceptance["result"]["sha256"]
    assert closure["endpoint_stat"]["path"] == closure["endpoint"]["path"]
    assert result["cumulative_updates"] == 1536
    assert result["config_sha256"] == acceptance["config_sha256"]
    source = (ROOT / "training_phase.py").read_text()
    assert "qwen-granite-coverage-960-training-checkpoint/v1" in source
    assert 'checkpoint.get("label") != "endpoint-01536"' in source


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


def test_validate_only_stats_exact_train_sources_without_loading_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    records = []
    for index in range(subject.UPDATES):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(b"capture")
        records.append({
            "file": {"path": str(path), "bytes": path.stat().st_size, "sha256": "a" * 64},
            "stat_identity": subject.stat_identity(path),
        })
    monkeypatch.setattr(
        subject, "validate_config",
        lambda *_args: {"source_manifest": {"records": records}, "fresh_dev_ids": [f"fresh-{i}" for i in range(64)]},
    )
    monkeypatch.setattr(subject, "load_helpers", lambda _config: {name: object() for name in subject.HELPERS})
    fake_torch = type("Torch", (), {
        "cuda": type("Cuda", (), {"is_initialized": staticmethod(lambda: False)})(),
    })()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    config = tmp_path / "config.json"
    config.write_text("{}")
    receipt = subject.validate_only(config, "b" * 64)
    assert receipt["training_cases_verified"] == 960
    assert receipt["dev_source_tensors_loaded"] == 0
    records[-1]["stat_identity"] = dict(records[-1]["stat_identity"], inode=-1)
    with pytest.raises(subject.TrainingPhaseError, match="stat identity"):
        subject.validate_only(config, "b" * 64)


def test_resource_contract_requires_empty_admission_and_only_own_active_pid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = {
        "cuda": {
            "gpu_uuid": "GPU-test", "external_owner_baseline": [],
            "minimum_free_bytes": 1, "minimum_host_available_bytes": 1,
            "process_rss_ceiling_bytes": 1 << 60, "process_ceiling_bytes": 1 << 60,
            "allocator_limit_bytes": 1 << 60, "disk_reserve_bytes": 0,
        },
        "tensor_budget": {"minimum_free_bytes": 0},
        "output_root": str(tmp_path / "attempt-v1"),
    }
    monkeypatch.setattr(subject.Path, "read_text", lambda self: (
        "MemAvailable: 1000000 kB\n" if str(self) == "/proc/meminfo"
        else "VmRSS: 1 kB\n"
    ))
    monkeypatch.setattr(subject.shutil, "disk_usage", lambda _path: type("Disk", (), {"free": 1 << 60})())
    replies = iter(["", "GPU-test, 60000, 80000"])
    monkeypatch.setattr(subject.subprocess, "check_output", lambda *_args, **_kwargs: next(replies))
    assert subject.resources(config, admission=True)["processes"] == []
    replies = iter([f"GPU-test, {subject.os.getpid()}, 10", "GPU-test, 50000, 80000"])
    monkeypatch.setattr(subject.subprocess, "check_output", lambda *_args, **_kwargs: next(replies))
    assert subject.resources(config, admission=False)["own_bytes"] == 10 << 20
    replies = iter(["GPU-test, 999999, 10", "GPU-test, 50000, 80000"])
    monkeypatch.setattr(subject.subprocess, "check_output", lambda *_args, **_kwargs: next(replies))
    with pytest.raises(subject.TrainingPhaseError, match="external GH200 owner"):
        subject.resources(config, admission=False)


@pytest.mark.parametrize("signal_name", ["SIGALRM", "SIGTERM"])
def test_signal_handlers_raise_through_cleanup(signal_name: str) -> None:
    script = (
        "import os,signal,training_phase as s\n"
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
