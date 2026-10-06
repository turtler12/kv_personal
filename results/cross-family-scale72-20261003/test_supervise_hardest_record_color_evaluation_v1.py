from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("supervise_hardest_record_color_evaluation_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("length_eval_supervisor_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def gates(accepted: bool = True) -> dict[str, bool]:
    return {**{f"gate_{index:02d}": True for index in range(78)}, "quality_8k": accepted}


def configure_paths(value: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, suffix in (
        ("ROOT", ""), ("OUTPUT", "hardest-record-color-evaluation-v1"),
        ("SOURCE", "hardest-record-color-evaluation-src-v1"),
        ("TRAIN_SOURCE", "hardest-record-color-src-v1"),
        ("TRAIN_OUTPUT", "hardest-record-color-v1"),
    ):
        monkeypatch.setattr(value, name, root / suffix)


def test_rejects_numerical_environment_override(monkeypatch):
    value = module()
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    with pytest.raises(RuntimeError, match="numerical environment"):
        value.require_unset_numerical_overrides()


def test_require_fresh_attempt_rejects_any_prior_artifact(tmp_path, monkeypatch):
    value = module()
    monkeypatch.setattr(value, "ROOT", tmp_path)
    monkeypatch.setattr(value, "OUTPUT", tmp_path / "hardest-record-color-evaluation-v1")
    (tmp_path / "hardest-record-color-evaluation-v1-development.log").write_text("failed\n")
    with pytest.raises(FileExistsError, match="already has artifacts"):
        value.require_fresh_phase("development")


def test_manifest_rejects_extra_file(tmp_path):
    value = module()
    write(tmp_path / "deployment-manifest.json", {
        "version": "source-v1", "files": {"a.py": "0" * 64, "extra": "0" * 64},
    })
    (tmp_path / "a.py").write_text("a")
    (tmp_path / "extra").write_text("extra")
    with pytest.raises(RuntimeError, match="unexpected immutable file set"):
        value._verify_manifest(tmp_path, "source-v1", {"a.py"})


def development_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, accepted: bool = False
):
    value = module()
    output = tmp_path / "hardest-record-color-evaluation-v1"
    train = tmp_path / "hardest-record-color-v1"
    monkeypatch.setattr(value, "ROOT", tmp_path)
    monkeypatch.setattr(value, "OUTPUT", output)
    monkeypatch.setattr(value, "TRAIN_OUTPUT", train)
    stage = output / "development"
    rows = [{"id": index} for index in range(3840)]
    rows_path = stage / "paired-rows.jsonl"
    rows_path.parent.mkdir(parents=True)
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(stage / "paired-cases.json", [{"id": "case"}])
    write(stage / "paired-summary.json", {"gates": {"runtime": True}})
    candidates = []
    for step in (0, 32, 64, 96, 128):
        checkpoint_path = train / f"train/checkpoints/step-{step:05d}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(f"checkpoint-{step}".encode())
        selection_rows = stage / f"selection-step-{step:05d}.jsonl"
        selection_rows.write_text("{}\n" * 512)
        write(stage / f"selection-step-{step:05d}.summary.json", {
            "accuracy": 0.9, "mean_gold_first_token_nll": 0.2,
            "validation_errors": [],
        })
        candidates.append({
            "step": step, "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": value.sha(checkpoint_path), "accuracy": 0.9,
            "mean_gold_first_token_nll": 0.2, "validation_errors": [],
        })
    checkpoint = train / "train/checkpoints/step-00064.pt"
    selection = {
        "step": 64, "checkpoint": str(checkpoint),
        "checkpoint_sha256": value.sha(checkpoint), "candidates": candidates,
    }
    write(stage / "selection.json", selection)
    acceptance_gates = gates(accepted)
    verdict = {
        "accepted": accepted, "final_has_not_run": True, "acceptance_gates": acceptance_gates,
        "failed_gates": [] if accepted else ["quality_8k"],
    }
    verdict_name = "ACCEPTED.json" if accepted else "REJECTED.json"
    write(stage / verdict_name, verdict)
    write(stage / "DONE.json", {
        "exit_code": 0 if accepted else 2, "accepted": accepted, "raw_rows": 3840,
        "acceptance_gates_nonempty": True, "verdict": verdict_name,
        "verdict_sha256": value.sha(stage / verdict_name),
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(rows_path),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
    })
    if accepted:
        parent_cases = tmp_path / "campaign-v13/development/paired-cases.json"
        parent_cases.parent.mkdir(parents=True)
        parent_cases.write_bytes((stage / "paired-cases.json").read_bytes())
        write(output / "provenance.json", {
            "selected_checkpoint_sha256": selection["checkpoint_sha256"],
            "parent_paired_cases_sha256": value.sha(parent_cases),
            "development_or_final_data_used_for_training": False,
        })

    class Scale72:
        @staticmethod
        def _development_acceptance(summary, actual_rows):
            assert len(actual_rows) == 3840 and summary["gates"]["runtime"] is True
            return acceptance_gates

    class Evaluator:
        @staticmethod
        def production(root):
            assert root == tmp_path
            class Scale:
                @staticmethod
                def metric(summary, name):
                    return summary[name]
            return Scale72, Scale, object()

    return value, Evaluator, checkpoint


def test_strict_rejected_development_is_terminal(tmp_path, monkeypatch):
    value, evaluator, checkpoint = development_fixture(tmp_path, monkeypatch)
    result = value.verify_rejected_development(
        evaluator, {
            Path(item["checkpoint"]).name: item["checkpoint_sha256"]
            for item in value.read(value.OUTPUT / "development/selection.json")["candidates"]
        }
    )
    assert result["failed_gates"] == ["quality_8k"]
    assert result["paired_rows_sha256"] == value.sha(
        value.OUTPUT / "development/paired-rows.jsonl"
    )


def test_rejected_development_tamper_is_runtime_failure(tmp_path, monkeypatch):
    value, evaluator, checkpoint = development_fixture(tmp_path, monkeypatch)
    verdict_path = value.OUTPUT / "development/REJECTED.json"
    verdict = value.read(verdict_path)
    verdict["failed_gates"] = []
    write(verdict_path, verdict)
    done_path = value.OUTPUT / "development/DONE.json"
    done = value.read(done_path)
    done["verdict_sha256"] = value.sha(verdict_path)
    write(done_path, done)
    with pytest.raises(RuntimeError, match="rejection evidence"):
        value.verify_rejected_development(
            evaluator, {
                Path(item["checkpoint"]).name: item["checkpoint_sha256"]
                for item in value.read(value.OUTPUT / "development/selection.json")["candidates"]
            }
        )


def test_accepted_development_reaches_pending_without_independent_audit(tmp_path, monkeypatch):
    value, evaluator, _ = development_fixture(tmp_path, monkeypatch, accepted=True)
    stage = value.OUTPUT / "development"
    parent_cases = tmp_path / "campaign-v13/development/paired-cases.json"
    parent_cases.parent.mkdir(parents=True, exist_ok=True)
    parent_cases.write_bytes((stage / "paired-cases.json").read_bytes())
    selection = value.read(stage / "selection.json")
    write(value.OUTPUT / "provenance.json", {
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "parent_paired_cases_sha256": value.sha(parent_cases),
        "development_or_final_data_used_for_training": False,
    })
    checkpoints = {
        Path(item["checkpoint"]).name: item["checkpoint_sha256"]
        for item in selection["candidates"]
    }
    assert not (value.OUTPUT / "independent-development-validation.json").exists()
    result = value.verify_accepted_development(evaluator, checkpoints)
    assert result["acceptance_gates"] == gates()
    receipt = {"development_acceptance": result}
    receipt.update(status="development_complete_independent_audit_pending")
    assert receipt["status"] == "development_complete_independent_audit_pending"


@pytest.mark.parametrize("mutation", [None, "missing_gate", "integer_gate",
                                     "accepted_integer_only", "rejected_audit"])
def test_final_requires_exact_independent_accepted_audit(tmp_path, monkeypatch, mutation):
    value = module()
    output = tmp_path / "hardest-record-color-evaluation-v1"
    stage = output / "development"
    monkeypatch.setattr(value, "ROOT", tmp_path)
    monkeypatch.setattr(value, "OUTPUT", output)
    selection = {"checkpoint_sha256": "a" * 64}
    acceptance_gates: dict[str, Any] = gates()
    if mutation == "missing_gate":
        acceptance_gates.pop("gate_00")
    elif mutation in ("integer_gate", "accepted_integer_only"):
        acceptance_gates["gate_00"] = 1
    for name, artifact in (
        ("DONE.json", {"accepted": True}),
        ("ACCEPTED.json", {"accepted": True, "acceptance_gates": acceptance_gates}),
        ("selection.json", selection),
        ("paired-cases.json", [{"id": "case"}]),
        ("paired-summary.json", {"gates": acceptance_gates}),
        ("provenance.json", {"source": "frozen"}),
    ):
        path = output / name if name == "provenance.json" else stage / name
        write(path, artifact)
    (stage / "paired-rows.jsonl").write_text("{}\n" * 3840)
    training = {"config_sha256": "b" * 64, "train_done_sha256": "c" * 64}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": output.name, "protocol_valid": True,
        "scientific_acceptance_passed": True, "acceptance_gates": acceptance_gates,
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "provenance_sha256": value.sha(output / "provenance.json"),
        "candidate_train_done_sha256": training["train_done_sha256"],
    }
    if mutation == "rejected_audit":
        audit["scientific_acceptance_passed"] = False
    elif mutation == "accepted_integer_only":
        audit["acceptance_gates"] = gates()
    write(output / "independent-development-validation.json", audit)

    class Evaluator:
        called = False

        @classmethod
        def verify_final_admission(cls, root, actual_output):
            assert root == tmp_path and actual_output == output
            cls.called = True

    if mutation:
        with pytest.raises(RuntimeError, match="independent accepted-development"):
            value.verify_independent_development_audit(Evaluator, training)
        assert Evaluator.called is False
        return
    result = value.verify_independent_development_audit(Evaluator, training)
    assert Evaluator.called is True
    assert result["checkpoint_sha256"] == selection["checkpoint_sha256"]
    (stage / "paired-rows.jsonl").write_text("tampered\n")
    with pytest.raises(RuntimeError, match="independent accepted-development"):
        value.verify_independent_development_audit(Evaluator, training)


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("mutation", ["missing", "extra", "integer", "stored_integer_only"])
def test_development_requires_full_boolean_gate_product(
    tmp_path, monkeypatch, accepted, mutation
):
    value, evaluator, _ = development_fixture(tmp_path, monkeypatch, accepted=accepted)
    changed: dict[str, Any] = gates(accepted)
    if mutation == "missing":
        changed.pop("gate_00")
    elif mutation == "extra":
        changed["invented_gate"] = True
    else:
        changed["gate_00"] = 1
    if mutation != "stored_integer_only":
        monkeypatch.setattr(
            evaluator.production(tmp_path)[0], "_development_acceptance",
            staticmethod(lambda _summary, _rows: changed),
        )
    stage = value.OUTPUT / "development"
    verdict_path = stage / ("ACCEPTED.json" if accepted else "REJECTED.json")
    verdict = value.read(verdict_path)
    verdict["acceptance_gates"] = changed
    write(verdict_path, verdict)
    done = value.read(stage / "DONE.json")
    done["verdict_sha256"] = value.sha(verdict_path)
    write(stage / "DONE.json", done)
    selection = value.read(stage / "selection.json")
    checkpoints = {Path(item["checkpoint"]).name: item["checkpoint_sha256"]
                   for item in selection["candidates"]}
    verify = value.verify_accepted_development if accepted else value.verify_rejected_development
    with pytest.raises(RuntimeError, match="development .*evidence differs"):
        verify(evaluator, checkpoints)


def frozen_sources_fixture(value, tmp_path, monkeypatch):
    configure_paths(value, tmp_path, monkeypatch)
    for directory, files in ((value.SOURCE, value.SOURCE_FILES),
                             (value.TRAIN_SOURCE, value.TRAIN_SOURCE_FILES)):
        directory.mkdir()
        for name in files:
            (directory / name).write_text(f"# {name}\n")
        write(directory / "deployment-manifest.json", {
            "version": directory.name,
            "files": {name: value.sha(directory / name) for name in files},
        })
    production = tmp_path / "src-v10"
    production.mkdir()
    (production / "frozen.py").write_text("# production\n")
    write(production / "deployment-manifest.json", {
        "version": "src-v10", "files": {"frozen.py": value.sha(production / "frozen.py")},
    })
    monkeypatch.setattr(value, "TRAINING_SOURCE_SHA256",
                        value.sha(value.TRAIN_SOURCE / "deployment-manifest.json"))
    monkeypatch.setattr(value, "PRODUCTION_MANIFEST_SHA256",
                        value.sha(production / "deployment-manifest.json"))


def test_evaluation_manifest_is_prospectively_bound_but_training_is_pinned(tmp_path, monkeypatch):
    value = module()
    frozen_sources_fixture(value, tmp_path, monkeypatch)
    first = value.verify_sources()
    evaluator = value.SOURCE / "evaluate_hardest_record_color_v1.py"
    evaluator.write_text("# prospective frozen evaluator\n")
    manifest_path = value.SOURCE / "deployment-manifest.json"
    manifest = value.read(manifest_path)
    manifest["files"][evaluator.name] = value.sha(evaluator)
    write(manifest_path, manifest)
    second = value.verify_sources()
    assert first["evaluation_source_manifest_sha256"] != second["evaluation_source_manifest_sha256"]
    assert second["training_source_manifest_sha256"] == value.TRAINING_SOURCE_SHA256
    monkeypatch.setattr(value, "TRAINING_SOURCE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="training manifest differs"):
        value.verify_sources()


def test_production_manifest_pin_and_evaluator_content_are_checked(tmp_path, monkeypatch):
    value = module()
    frozen_sources_fixture(value, tmp_path, monkeypatch)
    monkeypatch.setattr(value, "PRODUCTION_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="frozen production manifest"):
        value.verify_sources()
    (value.SOURCE / "evaluate_hardest_record_color_v1.py").write_text("# changed\n")
    with pytest.raises(RuntimeError, match="immutable source differs"):
        value.verify_sources()


def completed_training_fixture(value, tmp_path, monkeypatch):
    configure_paths(value, tmp_path, monkeypatch)
    write(value.TRAIN_SOURCE / "deployment-manifest.json", {"version": value.TRAIN_SOURCE.name})
    write(value.TRAIN_SOURCE / "policy.json", {"candidate": value.TRAIN_OUTPUT.name})
    write(value.TRAIN_OUTPUT / "config.json", {"candidate": value.TRAIN_OUTPUT.name})
    write(value.TRAIN_OUTPUT / "prepare/independent-audit.json", {"validation_passed": True})
    source_sha = value.sha(value.TRAIN_SOURCE / "deployment-manifest.json")
    monkeypatch.setattr(value, "TRAINING_SOURCE_SHA256", source_sha)
    common = {
        "candidate": value.TRAIN_OUTPUT.name, "source_version": value.TRAIN_SOURCE.name,
        "source_manifest_sha256": source_sha, "production_source_version": "src-v10",
        "production_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "policy_sha256": value.sha(value.TRAIN_SOURCE / "policy.json"),
        "development_or_final_evaluated": False,
    }
    completions = {}
    for stage in ("prepare", "smoke", "train"):
        done = value.TRAIN_OUTPUT / stage / "DONE.json"
        write(done, {"stage": stage})
        completed = {"stage": stage, "exit_code": 0, "done_sha256": value.sha(done)}
        completions[stage] = completed
        write(tmp_path / f"hardest-record-color-v1-{stage}-exit.json", completed)
    write(tmp_path / "prepare-hardest-record-color-v1-supervisor.json", {
        **common, "phase": "prepare", "status": "complete", "completed": [completions["prepare"]],
    })
    write(tmp_path / "audit-hardest-record-color-v1-supervisor.json", {
        **common, "phase": "audit", "status": "complete", "completed": [{
            "stage": "independent_preparation", "exit_code": 0,
            "audit_sha256": value.sha(value.TRAIN_OUTPUT / "prepare/independent-audit.json"),
        }],
    })
    write(tmp_path / "hardest-record-color-v1-supervisor.json", {
        **common, "phase": "gpu", "status": "training_complete_evaluation_pending",
        "completed": [completions["smoke"], completions["train"]],
    })
    checkpoints = [value.TRAIN_OUTPUT / f"train/checkpoints/step-{step:05d}.pt"
                   for step in (0, 32, 64, 96, 128)]
    for checkpoint in checkpoints:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(checkpoint.name.encode())
    calls = []

    def preparation(source):
        assert source == source_sha
        calls.append("preparation")
        return {"cpu_only": True}

    def training(root):
        assert root == tmp_path and calls == ["preparation"]
        calls.append("training")
        return {"candidate": value.TRAIN_OUTPUT.name}, checkpoints, {"record_order": "verified"}

    monkeypatch.setattr(value, "verify_training_preparation", preparation)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: False),
    ))
    return SimpleNamespace(verify_training=training), checkpoints, calls


def test_full_training_cpu_guards_and_terminal_artifacts_are_bound(tmp_path, monkeypatch):
    value = module()
    evaluator, checkpoints, calls = completed_training_fixture(value, tmp_path, monkeypatch)
    result = value.verify_completed_training(evaluator)
    assert calls == ["preparation", "training"]
    assert result["candidate"] == "hardest-record-color-v1"
    assert result["checkpoint_sha256"] == {path.name: value.sha(path) for path in checkpoints}
    assert result["independent_preparation_supervisor_sha256"] == value.sha(
        tmp_path / "audit-hardest-record-color-v1-supervisor.json")
    assert result["train_exit_sha256"] == value.sha(tmp_path / "hardest-record-color-v1-train-exit.json")


@pytest.mark.parametrize("mutation", [None, "campaign", "manifest", "independent_audit"])
def test_preparation_guard_is_imported_from_exact_training_source(tmp_path, monkeypatch, mutation):
    value = module()
    configure_paths(value, tmp_path, monkeypatch)
    value.TRAIN_SOURCE.mkdir()
    source_hash = "a" * 64
    root = tmp_path / "wrong" if mutation == "campaign" else tmp_path
    actual_hash = "b" * 64 if mutation == "manifest" else source_hash
    audit_body = "raise RuntimeError('independent audit rejected')" if mutation == "independent_audit" else "return {'cpu_only': True}"
    (value.TRAIN_SOURCE / "supervise_hardest_record_color_v1.py").write_text(
        "from pathlib import Path\n"
        f"ROOT = Path({str(root)!r})\n"
        f"SOURCE = Path({str(value.TRAIN_SOURCE)!r})\n"
        f"OUTPUT = Path({str(value.TRAIN_OUTPUT)!r})\n"
        f"def verify_source(): return {actual_hash!r}, 'production', {{}}\n"
        "def verify_independent_preparation(source):\n"
        f"    assert source == {source_hash!r}\n"
        f"    {audit_body}\n"
    )
    if mutation:
        with pytest.raises(RuntimeError):
            value.verify_training_preparation(source_hash)
    else:
        assert value.verify_training_preparation(source_hash) == {"cpu_only": True}


@pytest.mark.parametrize("mutation", ["unfinished", "failed_smoke", "exit_mismatch",
                                     "audit_identity", "prepare_binding"])
def test_training_refuses_incomplete_or_changed_terminal_proofs(tmp_path, monkeypatch, mutation):
    value = module()
    evaluator, _, calls = completed_training_fixture(value, tmp_path, monkeypatch)
    target = tmp_path / "hardest-record-color-v1-supervisor.json"
    if mutation == "audit_identity":
        target = tmp_path / "audit-hardest-record-color-v1-supervisor.json"
    elif mutation == "exit_mismatch":
        target = tmp_path / "hardest-record-color-v1-train-exit.json"
    elif mutation == "prepare_binding":
        target = tmp_path / "prepare-hardest-record-color-v1-supervisor.json"
    changed = value.read(target)
    if mutation == "unfinished":
        changed["status"] = "running"
    elif mutation == "failed_smoke":
        changed["completed"][0]["exit_code"] = 1
    elif mutation == "exit_mismatch":
        changed["exit_code"] = 1
    elif mutation == "prepare_binding":
        changed["completed"][0]["done_sha256"] = "0" * 64
    else:
        changed["source_version"] = "neighbor-margin-src-v1"
    write(target, changed)
    with pytest.raises(RuntimeError, match="completed"):
        value.verify_completed_training(evaluator)
    assert calls == []


def test_cpu_preflight_refuses_cuda_initialization(tmp_path, monkeypatch):
    value = module()
    evaluator, _, _ = completed_training_fixture(value, tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True),
    ))
    with pytest.raises(RuntimeError, match="initialized CUDA"):
        value.verify_completed_training(evaluator)


@pytest.mark.parametrize("scenario", ["idle", "other_gpu", "busy", "capacity", "missing", "duplicate"])
def test_gpu_admission_is_read_only_and_exclusive_on_selected_devices(monkeypatch, scenario):
    value = module()
    devices = [f"{index}, GPU-{index}, 74000" for index in range(8)]
    processes = ""
    if scenario == "other_gpu":
        processes = "GPU-4, 99, existing-other-job\n"
    elif scenario == "busy":
        processes = "GPU-3, 99, existing-selected-job\n"
    elif scenario == "capacity":
        devices[0] = "0, GPU-0, 73999"
    elif scenario == "missing":
        devices.pop(3)
    elif scenario == "duplicate":
        devices[3] = "0, GPU-3, 74000"
    calls = []

    def run(command, **kwargs):
        assert command[0] == "nvidia-smi"
        assert kwargs == {"capture_output": True, "text": True, "check": True}
        calls.append(command)
        query = command[1]
        assert query in ("--query-gpu=index,uuid,memory.free",
                         "--query-compute-apps=gpu_uuid,pid,process_name")
        return SimpleNamespace(stdout="\n".join(devices) if "query-gpu=" in query else processes)

    monkeypatch.setattr(value.subprocess, "run", run)
    if scenario in ("idle", "other_gpu"):
        assert value.gpu_admission()["compute_processes"] == processes
        assert len(calls) == 2
    else:
        with pytest.raises(RuntimeError, match="selected"):
            value.gpu_admission()
    assert all("--query-" in call[1] for call in calls)


def test_worker_inherits_campaign_lock_and_frozen_environment(tmp_path, monkeypatch):
    value = module()
    configure_paths(value, tmp_path, monkeypatch)
    monkeypatch.setattr(value, "PYTHON", Path(sys.executable))
    value.SOURCE.mkdir()
    lock_path = tmp_path / "h100-campaign.lock"
    with lock_path.open("a+") as lock:
        value.fcntl.flock(lock.fileno(), value.fcntl.LOCK_EX | value.fcntl.LOCK_NB)
        worker = value.SOURCE / "evaluate_hardest_record_color_v1.py"
        worker.write_text(
            "import fcntl, json, os, pathlib, sys\n"
            "root = pathlib.Path(sys.argv[sys.argv.index('--root') + 1])\n"
            "output = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "stage = sys.argv[sys.argv.index('--stage') + 1]\n"
            f"inode = os.fstat({lock.fileno()}).st_ino\n"
            "blocked = False\n"
            "with (root / 'h100-campaign.lock').open('a+') as other:\n"
            "    try: fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "    except BlockingIOError: blocked = True\n"
            "dest = output / stage\n"
            "dest.mkdir(parents=True)\n"
            "(dest / 'DONE.json').write_text(json.dumps({\n"
            "    'lock_inode': inode, 'second_lock_blocked': blocked,\n"
            "    'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],\n"
            "    'pythonpath': os.environ['PYTHONPATH'], 'cwd': str(pathlib.Path.cwd())}))\n"
        )
        receipt = {"pid": os.getpid(), "completed": []}
        receipt_path = value.supervisor_path("development")
        write(receipt_path, receipt)
        assert value.run_stage("development", receipt, receipt_path, lock) == 0
        done = value.read(value.OUTPUT / "development/DONE.json")
        assert done == {
            "lock_inode": os.fstat(lock.fileno()).st_ino, "second_lock_blocked": True,
            "cuda_visible_devices": "0,1,2,3", "pythonpath": str(tmp_path / "src-v10/research"),
            "cwd": str(value.SOURCE),
        }
    completed = value.read(value.stage_paths("development")[1])
    assert completed["exit_code"] == 0
    assert completed["done_sha256"] == value.sha(value.OUTPUT / "development/DONE.json")
    assert value.read(receipt_path)["completed"] == [completed]
    with pytest.raises(FileExistsError, match="already started"):
        value.run_stage("development", receipt, receipt_path, None)


def main_fixture(value, tmp_path, monkeypatch):
    configure_paths(value, tmp_path, monkeypatch)
    bindings = {"evaluation_source_manifest_sha256": "a" * 64}
    training = {"train_done_sha256": "b" * 64, "checkpoint_sha256": {"step-00064.pt": "c" * 64}}
    monkeypatch.setattr(value, "verify_sources", lambda: bindings)
    monkeypatch.setattr(value, "evaluator_module", lambda: object())
    monkeypatch.setattr(value, "verify_completed_training", lambda _: training)
    monkeypatch.setattr(value, "gpu_admission", lambda: {"idle": True})
    return bindings, training


@pytest.mark.parametrize("code", [0, 2, 1, -9])
def test_main_preserves_scientific_exit_two_separately_from_runtime_failure(
    tmp_path, monkeypatch, code
):
    value = module()
    main_fixture(value, tmp_path, monkeypatch)
    verified = []

    def stage(phase, receipt, receipt_path, lock):
        assert phase == "development" and lock.fileno() >= 0
        write(value.OUTPUT / phase / "DONE.json", {"exit_code": code})
        completion = {"stage": phase, "exit_code": code,
                      "done_sha256": value.sha(value.OUTPUT / phase / "DONE.json")}
        value.write_new(value.stage_paths(phase)[1], completion)
        receipt["completed"].append(completion)
        value.update_receipt(receipt_path, receipt)
        return code

    def rejected(_evaluator, _checkpoints):
        verified.append("rejected")
        return {"failed_gates": ["quality_8k"]}

    def accepted(_evaluator, _checkpoints):
        verified.append("accepted")
        return {"acceptance_gates": gates()}

    monkeypatch.setattr(value, "run_stage", stage)
    monkeypatch.setattr(value, "verify_rejected_development", rejected)
    monkeypatch.setattr(value, "verify_accepted_development", accepted)
    if code in (0, 2):
        assert value.main(["--phase", "development"]) == 0
        assert verified == ["accepted" if code == 0 else "rejected"]
        expected = "development_complete_independent_audit_pending" if code == 0 else "development_rejected"
        assert not value.failure_path("development").exists()
    else:
        with pytest.raises(RuntimeError, match="runtime failed"):
            value.main(["--phase", "development"])
        assert verified == []
        expected = "failed"
        assert value.failure_path("development").is_file()
    assert value.read(value.supervisor_path("development"))["status"] == expected
    assert value.read(value.stage_paths("development")[1])["exit_code"] == code
    assert not (value.OUTPUT / "final").exists()
    with pytest.raises(FileExistsError, match="already has artifacts"):
        value.main(["--phase", "development"])


def test_busy_gpus_refuse_before_creating_attempt_receipt(tmp_path, monkeypatch):
    value = module()
    main_fixture(value, tmp_path, monkeypatch)

    def busy():
        raise RuntimeError("selected GPU busy")

    monkeypatch.setattr(value, "gpu_admission", busy)
    with pytest.raises(RuntimeError, match="busy"):
        value.main(["--phase", "development"])
    assert not value.supervisor_path("development").exists()
    assert not value.failure_path("development").exists()
    assert not value.OUTPUT.exists()


def test_campaign_lock_prevents_any_second_supervisor_admission(tmp_path, monkeypatch):
    value = module()
    configure_paths(value, tmp_path, monkeypatch)
    with (tmp_path / "h100-campaign.lock").open("a+") as first:
        value.fcntl.flock(first.fileno(), value.fcntl.LOCK_EX | value.fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            value.main(["--phase", "development"])
    assert not value.supervisor_path("development").exists()


def test_final_audit_is_required_before_gpu_admission_or_worker(tmp_path, monkeypatch):
    value = module()
    bindings, training = main_fixture(value, tmp_path, monkeypatch)
    done = value.OUTPUT / "development/DONE.json"
    write(done, {"exit_code": 0})
    completed = {"stage": "development", "exit_code": 0, "done_sha256": value.sha(done)}
    write(value.stage_paths("development")[1], completed)
    write(value.supervisor_path("development"), {
        "phase": "development", "status": "development_complete_independent_audit_pending",
        "completed": [completed], "verified_training": training, **bindings,
    })
    calls = []

    def independent(_evaluator, _training):
        calls.append("audit")
        raise RuntimeError("independent accepted-development audit absent")

    monkeypatch.setattr(value, "verify_independent_development_audit", independent)
    monkeypatch.setattr(value, "gpu_admission", lambda: calls.append("gpu"))
    monkeypatch.setattr(value, "run_stage", lambda *_args: calls.append("worker"))
    with pytest.raises(RuntimeError, match="audit absent"):
        value.main(["--phase", "final"])
    assert calls == ["audit"]
    assert not value.supervisor_path("final").exists()
    assert not (value.OUTPUT / "final").exists()


@pytest.mark.parametrize("artifact", ["failure", "receipt", "log", "exit", "output"])
@pytest.mark.parametrize("phase", ["development", "final"])
def test_no_existing_attempt_artifact_can_be_overwritten(tmp_path, monkeypatch, artifact, phase):
    value = module()
    configure_paths(value, tmp_path, monkeypatch)
    path = {
        "failure": value.failure_path(phase), "receipt": value.supervisor_path(phase),
        "log": value.stage_paths(phase)[0], "exit": value.stage_paths(phase)[1],
        "output": value.OUTPUT if phase == "development" else value.OUTPUT / "final",
    }[artifact]
    if artifact == "output":
        path.mkdir(parents=True)
    else:
        path.write_text("existing failed attempt\n")
    with pytest.raises(FileExistsError, match="already has artifacts"):
        value.require_fresh_phase(phase)
    if artifact != "output":
        assert path.read_text() == "existing failed attempt\n"


def test_supervisor_changes_only_candidate_lineage_and_runtime_identity():
    import ast
    prior = SCRIPT.with_name("supervise_record_order_evaluation_v2.py").read_text()
    replacements = {
        "record-order-evaluation-src-v2": "hardest-record-color-evaluation-src-v1",
        "record-order-evaluation-v2": "hardest-record-color-evaluation-v1",
        "record-order-src-v1": "hardest-record-color-src-v1",
        "record-order-v1": "hardest-record-color-v1",
        "evaluate_record_order_v2.py": "evaluate_hardest_record_color_v1.py",
        "supervise_record_order_evaluation_v2.py": "supervise_hardest_record_color_evaluation_v1.py",
        "train_record_order_v1.py": "train_hardest_record_color_v1.py",
        "record_order_objective_v1.py": "hardest_record_color_objective_v1.py",
        "supervise_record_order_v1.py": "supervise_hardest_record_color_v1.py",
        "audit_record_order_preparation_v1.py": "audit_hardest_record_color_preparation_v1.py",
        "record_order_training_supervisor_guard": "hardest_record_color_training_supervisor_guard",
        "dev-next-iteration-analysis-v12.md": "dev-next-iteration-analysis-v13.md",
    }
    for old, new in replacements.items():
        prior = prior.replace(old, new)
    old = {node.name: node for node in ast.parse(prior).body if isinstance(node, ast.FunctionDef)}
    new = {node.name: node for node in ast.parse(SCRIPT.read_text()).body if isinstance(node, ast.FunctionDef)}
    assert set(old) == set(new)
    for name in old:
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    value = module()
    assert value.TRAINING_SOURCE_SHA256 == value.sha(SCRIPT.with_name("deployment-manifest-hardest-record-color-v1.json"))
