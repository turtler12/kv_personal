from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "build_training_bundle.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location("direct_map_bundle_test", SUBJECT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture_gate(subject: Any) -> dict[str, Any]:
    item = {"path": "/accepted/metadata.json", "bytes": 1, "sha256": "a" * 64}
    return {
        "schema": "qwen-granite-direct-map-quality-capture-gate/v1",
        "verdict": "ACCEPT_ACTUAL_CAPTURE_FOR_TRAINING_PREREQUISITE",
        "approved": True,
        "actual_capture": True,
        "acceptance": dict(item),
        "result": dict(item),
        "physical_closure": dict(item),
        **subject.FLAGS,
    }


def reviewed_code(
    subject: Any,
) -> tuple[dict[str, bytes], dict[str, str], dict[str, Any]]:
    code = {
        "training_phase.py": b"# reviewed driver\n",
        "bounded_launcher.py": b"# reviewed launcher\n",
    }
    roles = {
        "driver": "training_phase.py",
        "launcher": "bounded_launcher.py",
    }
    review = {
        "schema": "qwen-granite-direct-map-quality-training-code-review/v1",
        "verdict": "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE",
        "approved": True,
        "files": {
            **{name: subject.binding(raw, Path(name)) for name, raw in code.items()},
            **{
                name: subject.binding((HERE / name).read_bytes(), Path(name))
                for name in subject.REQUIRED_LOCAL_CODE
            },
        },
        **subject.FLAGS,
    }
    return code, roles, review


def test_file_sources_are_metadata_or_code_and_pin_accepted_lineage() -> None:
    subject = load()
    sources = subject.file_sources()
    assert sources
    assert all(
        path.suffix in {".json", ".jsonl", ".md", ".py"} for path in sources.values()
    )
    assert not any(path.suffix == ".pt" for path in sources.values())
    files = subject.fixed_files(sources)
    prospective = json.loads(files["prospective-inputs-v1.json"])
    historical = json.loads(files["accepted_config.json"])
    assert prospective["common_start"]["sha256"].startswith("b682a83e")
    assert prospective["historical_control"]["sha256"].startswith("a7b37d36")
    assert historical["training_source_manifest"]["sha256"].startswith("08da5e54")
    assert historical["data"]["sha256"].startswith("9860b607")


def test_build_config_is_one_fixed_arm_and_historical_control_is_input_only() -> None:
    subject = load()
    files = subject.fixed_files()
    code, roles, review = reviewed_code(subject)
    config = subject.build_config(
        files,
        capture_gate=capture_gate(subject),
        code_files=code,
        code_roles=roles,
        code_review=review,
    )
    assert config["schema"] == "qwen-granite-direct-map-quality-training-config/v1"
    assert config["timeout_seconds"] == 1200
    assert config["inner_timeout_seconds"] == 1080
    assert config["training"] == {
        "arm": "direct_primary_monotone",
        "objective": "pure_kl",
        "mapping": subject.DIRECT_MAP,
        "mapping_sha256": subject.DIRECT_MAP_SHA256,
        "cases": 960,
        "epochs": 1,
        "updates": 960,
        "prior_updates": 2496,
        "added_updates": 960,
        "cumulative_updates": 3456,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "save_only_final_endpoint": True,
        "endpoint_label": "direct_map_endpoint_03456",
        "scored_tokens": 64,
        "schedule_sha256": subject.SCHEDULE_SHA256,
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "betas": [0.9, 0.999],
            "eps": 1e-6,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "foreach": False,
        },
    }
    assert config["historical_control"]["use"] == "future_evaluation_comparator_only"
    assert config["historical_control"]["retraining_allowed"] is False
    prospective = json.loads(files["prospective-inputs-v1.json"])
    for key in (
        "accepted_config",
        "accepted_result",
        "accepted_closure",
        "accepted_training",
    ):
        staged = config["historical_control"][key]
        assert Path(staged["path"]).parent == subject.REMOTE_CODE
        assert Path(staged["path"]).name == key + ".json"
        assert staged["bytes"] == prospective["artifacts"][key]["bytes"]
        assert staged["sha256"] == prospective["artifacts"][key]["sha256"]
    assert config["starting_checkpoint"] == prospective["common_start"]
    assert (
        config["historical_control"]["checkpoint"] == prospective["historical_control"]
    )
    assert "control" not in config["training"]
    assert config["historical_source_policy"] == {
        "same_file_descriptor_stat_only": True,
        "tensor_hashes": 0,
        "copies": 0,
        "transported_tensors": 0,
    }
    assert config["runtime_controls"]["cublas_workspace_config"] == ":4096:8"
    assert config["cuda"]["minimum_free_bytes"] == 50 << 30
    assert config["cuda"]["process_ceiling_bytes"] == 43 << 30
    assert config["tensor_budget"]["disk_reserve_bytes"] == 30 << 30
    assert all(value is False for value in config["flags"].values())
    assert "capture" not in config and "cohort" not in config


def test_build_payload_is_in_memory_flat_and_tensor_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = load()
    files = subject.fixed_files()
    monkeypatch.setattr(subject, "fixed_files", lambda: dict(files))
    code, roles, review = reviewed_code(subject)
    payload = subject.build_payload(
        capture_gate=capture_gate(subject),
        code_files=code,
        code_roles=roles,
        code_review=review,
    )
    assert payload["manifest"]["contains_tensors"] is False
    assert payload["manifest"]["historical_tensor_files_hashed"] == 0
    assert all(Path(name).name == name for name in payload["files"])
    assert not any(name.endswith(".pt") for name in payload["files"])
    assert (
        json.loads(payload["files"]["protocol-gh200-v1.json"])["training"]["updates"]
        == 960
    )


def test_builder_fails_closed_without_actual_capture_or_exact_review() -> None:
    subject = load()
    files = subject.fixed_files()
    code, roles, review = reviewed_code(subject)
    bad_gate = capture_gate(subject)
    bad_gate["actual_capture"] = False
    with pytest.raises(subject.TrainingBundleError, match="actual accepted P capture"):
        subject.build_config(
            files,
            capture_gate=bad_gate,
            code_files=code,
            code_roles=roles,
            code_review=review,
        )
    bad_review = dict(review)
    bad_review["approved"] = False
    with pytest.raises(subject.TrainingBundleError, match="reviewed training code"):
        subject.build_config(
            files,
            capture_gate=capture_gate(subject),
            code_files=code,
            code_roles=roles,
            code_review=bad_review,
        )


def test_read_refuses_tensor_and_symlink(tmp_path: Path) -> None:
    subject = load()
    with pytest.raises(subject.TrainingBundleError, match="metadata/code"):
        subject.read_metadata_or_code(tmp_path / "historical.pt")
    source = tmp_path / "source.json"
    source.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(source)
    with pytest.raises(OSError):
        subject.read_metadata_or_code(link)
