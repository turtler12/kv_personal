from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("supervise_length_adaptation_evaluation_v2.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("length_eval_supervisor_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_rejects_numerical_environment_override(monkeypatch):
    value = module()
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    with pytest.raises(RuntimeError, match="numerical environment"):
        value.require_unset_numerical_overrides()


def test_require_fresh_attempt_rejects_any_prior_artifact(tmp_path, monkeypatch):
    value = module()
    monkeypatch.setattr(value, "ROOT", tmp_path)
    monkeypatch.setattr(value, "OUTPUT", tmp_path / "length-adaptation-evaluation-v2")
    (tmp_path / "length-adaptation-evaluation-v2-development.log").write_text("failed\n")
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
    output = tmp_path / "length-adaptation-evaluation-v2"
    train = tmp_path / "length-adaptation-v2"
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
    gates = {"quality_1k": True, "quality_8k": accepted}
    verdict = {
        "accepted": accepted, "final_has_not_run": True, "acceptance_gates": gates,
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

    class Scale72:
        @staticmethod
        def _development_acceptance(summary, actual_rows):
            assert len(actual_rows) == 3840 and summary["gates"]["runtime"] is True
            return gates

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
    parent_cases.parent.mkdir(parents=True)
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
    assert result["acceptance_gates"] == {"quality_1k": True, "quality_8k": True}
    receipt = {"development_acceptance": result}
    receipt.update(status="development_complete_independent_audit_pending")
    assert receipt["status"] == "development_complete_independent_audit_pending"


def test_final_requires_exact_independent_accepted_audit(tmp_path, monkeypatch):
    value = module()
    output = tmp_path / "length-adaptation-evaluation-v2"
    stage = output / "development"
    monkeypatch.setattr(value, "ROOT", tmp_path)
    monkeypatch.setattr(value, "OUTPUT", output)
    selection = {"checkpoint_sha256": "a" * 64}
    gates = {"quality": True, "speed": True}
    for name, artifact in (
        ("DONE.json", {"accepted": True}),
        ("ACCEPTED.json", {"accepted": True, "acceptance_gates": gates}),
        ("selection.json", selection),
        ("paired-cases.json", [{"id": "case"}]),
        ("paired-summary.json", {"gates": gates}),
        ("provenance.json", {"source": "frozen"}),
    ):
        path = output / name if name == "provenance.json" else stage / name
        write(path, artifact)
    (stage / "paired-rows.jsonl").write_text("{}\n" * 3840)
    training = {"config_sha256": "b" * 64, "train_done_sha256": "c" * 64}
    audit = {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": output.name, "protocol_valid": True,
        "scientific_acceptance_passed": True, "acceptance_gates": gates,
        "selection_sha256": value.sha(stage / "selection.json"),
        "paired_cases_sha256": value.sha(stage / "paired-cases.json"),
        "paired_rows_sha256": value.sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": value.sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "verdict_sha256": value.sha(stage / "ACCEPTED.json"),
        "provenance_sha256": value.sha(output / "provenance.json"),
        "candidate_train_done_sha256": training["train_done_sha256"],
    }
    write(output / "independent-development-validation.json", audit)

    class Evaluator:
        called = False

        @classmethod
        def verify_final_admission(cls, root, actual_output):
            assert root == tmp_path and actual_output == output
            cls.called = True

    result = value.verify_independent_development_audit(Evaluator, training)
    assert Evaluator.called is True
    assert result["checkpoint_sha256"] == selection["checkpoint_sha256"]
    (stage / "paired-rows.jsonl").write_text("tampered\n")
    with pytest.raises(RuntimeError, match="independent accepted-development"):
        value.verify_independent_development_audit(Evaluator, training)
