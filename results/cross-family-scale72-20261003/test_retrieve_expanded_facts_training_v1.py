"""Focused privacy and terminal-binding tests for expanded-facts retrieval."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import retrieve_expanded_facts_training_v1 as value


def write(root: Path, relative: str, payload: Any) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")


def sha(root: Path, relative: str) -> str:
    return hashlib.sha256((root / relative).read_bytes()).hexdigest()


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    hashes = {f"step-{step:05d}.pt": hashlib.sha256(str(step).encode()).hexdigest()
              for step in (0, 128, 256, 384, 512)}
    monkeypatch.setattr(value, "CHECKPOINT_SHA256", hashes)
    events = root / value.TRAIN_ARTIFACTS["events_sha256"]
    events.parent.mkdir(parents=True)
    events.write_text("".join(json.dumps({"step": step, "base_id_sha256": hashlib.sha256(
        f"base-{step}".encode()).hexdigest(),
        "context_id_sha256": [hashlib.sha256(f"context-{step}-{index}".encode()).hexdigest()
                              for index in range(4)],
        "assigned_length": (1024, 2048, 4096, 8192)[(step - 1) % 4],
        "metrics": {"loss": 1 / step}}) + "\n"
                              for step in range(1, 513)))
    coverage = [{"step": step, "base_id_sha256": hashlib.sha256(f"base-{step}".encode()).hexdigest(),
                 "assigned_length": (1024, 2048, 4096, 8192)[(step - 1) % 4],
                 "contexts": 4, "questions": 32, "supervised_tokens": 64}
                for step in range(1, 513)]
    write(root, value.TRAIN_ARTIFACTS["coverage_sha256"], coverage)
    write(root, value.TRAIN_ARTIFACTS["models_sha256"], {
        "source": {"model_type": "llama", "prefix": None,
                   "eos_token_id": [128001, 128008, 128009]},
        "target": {"model_type": "qwen2", "prefix": None, "eos_token_id": [151643, 151645]},
        "source_frozen": True, "target_frozen": True,
        "placement": {"participating_cuda_devices": ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]},
        "numerical_policy": {"seed": 202610041},
    })
    write(root, value.STATE_PROOF, {"schema_version": "scale72-expanded-facts/v1",
                                    "checkpoint_steps": [0, 128, 256, 384, 512],
                                    "all_floating_state_finite": True,
                                    "frozen_state_bit_identical_all_checkpoints": True})
    config_name = f"{value.CANDIDATE}/config.json"
    write(root, config_name, {"schema_version": "scale72-expanded-facts/v1",
                              "candidate": value.CANDIDATE, "updates": 512,
                              "checkpoint_steps": [0, 128, 256, 384, 512]})
    monkeypatch.setattr(value, "TRAIN_CONFIG_SHA256", sha(root, config_name))
    write(root, value.TRAIN_ARTIFACTS["training_policy_sha256"], {
        "stage": "train", "rank": 64, "config_sha256": value.TRAIN_CONFIG_SHA256})
    done = {
        "schema_version": "scale72-expanded-facts/v1", "updates": 512,
        "checkpoint_sha256": hashes, "contexts_per_update": 4, "questions_per_update": 32,
        "supervised_tokens_per_update": 64, "unique_training_bases": 512,
        "total_contexts": 2048, "total_questions": 16384, "total_supervised_tokens": 32768,
        "captures_persisted": False, "development_or_final_evaluated": False,
        "adaptive_candidate": True, "causal_diversity_claim": False,
        "state_proof_sha256": sha(root, value.STATE_PROOF),
        **{field: sha(root, relative) for field, relative in value.TRAIN_ARTIFACTS.items()},
    }
    done_name = f"{value.CANDIDATE}/train/DONE.json"
    write(root, done_name, done)
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", sha(root, done_name))
    monkeypatch.setattr(value.admission, "SOURCE_MANIFEST_SHA256", value.SOURCE_MANIFEST_SHA256)
    monkeypatch.setattr(value.admission, "collect", lambda candidate_root: {
        "complete": True, "time": 1.0, "supervisor": {"status": "training_complete_evaluation_pending"}
    })
    return value.collect_training(root)


def test_unresolved_terminal_pins_fail_before_remote_admission(tmp_path, monkeypatch):
    monkeypatch.setattr(value, "TRAIN_CONFIG_SHA256", None)
    called = False

    def collect(root):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(value.admission, "collect", collect)
    with pytest.raises(RuntimeError, match="unresolved"):
        value.collect_training(tmp_path)
    assert called is False


def test_checkpoint_pin_inventory_is_exact(monkeypatch):
    monkeypatch.setattr(value, "TRAIN_CONFIG_SHA256", "a" * 64)
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", "b" * 64)
    pins = {f"step-{step:05d}.pt": hashlib.sha256(str(step).encode()).hexdigest()
            for step in (0, 128, 256, 384, 512)}
    pins["step-00640.pt"] = "c" * 64
    monkeypatch.setattr(value, "CHECKPOINT_SHA256", pins)
    with pytest.raises(RuntimeError, match="inventory"):
        value.require_pins()


def test_main_checks_pins_before_remote_execution(monkeypatch):
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", None)
    called = False

    def run_remote(script):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(value.transfer, "run_remote", run_remote)
    with pytest.raises(RuntimeError, match="unresolved"):
        value.main([])
    assert called is False


def test_completed_transfer_contains_only_four_aggregate_files(tmp_path, monkeypatch):
    result = fixture(tmp_path, monkeypatch)
    assert result["complete"] is True and set(result["files"]) == value.TRAIN_FILES
    assert len(result["files"]) == 4
    assert not any("checkpoint" in name or name.endswith(("DONE.json", "config.json"))
                   for name in result["files"])
    for item in result["files"].values():
        raw = base64.b64decode(item["base64"], validate=True)
        assert len(raw) == item["bytes"] and value.digest(raw) == item["sha256"]


def test_incomplete_or_conflicting_inspector_admission_transfers_nothing(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(value.admission, "collect", lambda root: {
        "complete": False, "time": 1.0, "supervisor": {"status": "failed", "has_error": True}
    })
    result = value.collect_training(tmp_path)
    assert result["complete"] is False and result["files"] == {}


@pytest.mark.parametrize("field,replacement", [
    ("updates", 511), ("checkpoint_sha256", {"step-00000.pt": "0" * 64}),
    ("total_questions", 16383), ("captures_persisted", True),
    ("development_or_final_evaluated", True), ("causal_diversity_claim", True),
])
def test_completion_contract_mutations_are_refused(tmp_path, monkeypatch, field, replacement):
    fixture(tmp_path, monkeypatch)
    done_name = f"{value.CANDIDATE}/train/DONE.json"
    done = value.transfer.read_json(tmp_path, done_name)
    done[field] = replacement
    write(tmp_path, done_name, done)
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", sha(tmp_path, done_name))
    with pytest.raises(ValueError, match="completion identity"):
        value.collect_training(tmp_path)


@pytest.mark.parametrize("relative", list(value.TRAIN_ARTIFACTS.values()))
def test_aggregate_mutation_is_bound_by_train_done(tmp_path, monkeypatch, relative):
    fixture(tmp_path, monkeypatch)
    path = tmp_path / relative
    path.write_bytes(path.read_bytes() + b" \n")
    with pytest.raises(ValueError, match="aggregate hash"):
        value.collect_training(tmp_path)


def test_events_and_coverage_require_exact_512_steps_and_one_way_ids(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    events = tmp_path / value.TRAIN_ARTIFACTS["events_sha256"]
    events.write_text(json.dumps({"step": 1, "base_id": "PRIVATE"}) + "\n")
    done_name = f"{value.CANDIDATE}/train/DONE.json"
    done = value.transfer.read_json(tmp_path, done_name)
    done["events_sha256"] = sha(tmp_path, value.TRAIN_ARTIFACTS["events_sha256"])
    write(tmp_path, done_name, done)
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", sha(tmp_path, done_name))
    with pytest.raises(ValueError, match="raw identities"):
        value.collect_training(tmp_path)


@pytest.mark.parametrize("mutation", [
    "event_bool_step", "coverage_float_step", "duplicate_event_base", "duplicate_coverage_base",
    "paired_base_mismatch", "assigned_length_mismatch", "three_context_hashes",
    "duplicate_context_hash", "invalid_context_hash",
])
def test_strict_paired_row_metadata_is_required(tmp_path, monkeypatch, mutation):
    fixture(tmp_path, monkeypatch)
    events_name = value.TRAIN_ARTIFACTS["events_sha256"]
    coverage_name = value.TRAIN_ARTIFACTS["coverage_sha256"]
    events = [json.loads(line) for line in (tmp_path / events_name).read_text().splitlines()]
    coverage = value.transfer.read_json(tmp_path, coverage_name)
    if mutation == "event_bool_step":
        events[0]["step"] = True
    elif mutation == "coverage_float_step":
        coverage[0]["step"] = 1.0
    elif mutation == "duplicate_event_base":
        events[1]["base_id_sha256"] = events[0]["base_id_sha256"]
    elif mutation == "duplicate_coverage_base":
        coverage[1]["base_id_sha256"] = coverage[0]["base_id_sha256"]
    elif mutation == "paired_base_mismatch":
        coverage[0]["base_id_sha256"] = "f" * 64
    elif mutation == "assigned_length_mismatch":
        events[0]["assigned_length"] = 8192
    elif mutation == "three_context_hashes":
        events[0]["context_id_sha256"] = events[0]["context_id_sha256"][:3]
    elif mutation == "duplicate_context_hash":
        events[0]["context_id_sha256"][1] = events[0]["context_id_sha256"][0]
    else:
        events[0]["context_id_sha256"][0] = "invalid"
    (tmp_path / events_name).write_text("".join(json.dumps(row) + "\n" for row in events))
    write(tmp_path, coverage_name, coverage)
    done_name = f"{value.CANDIDATE}/train/DONE.json"
    done = value.transfer.read_json(tmp_path, done_name)
    done["events_sha256"] = sha(tmp_path, events_name)
    done["coverage_sha256"] = sha(tmp_path, coverage_name)
    write(tmp_path, done_name, done)
    monkeypatch.setattr(value, "TRAIN_DONE_SHA256", sha(tmp_path, done_name))
    with pytest.raises(ValueError, match="incomplete or expose"):
        value.collect_training(tmp_path)


def test_model_exception_is_scoped_to_exact_public_prefix_and_eos():
    valid = {"source": {"prefix": None, "eos_token_id": [128001, 128008, 128009]},
             "target": {"prefix": None, "eos_token_id": [151643, 151645]},
             "source_frozen": True, "target_frozen": True, "placement": {}, "numerical_policy": {}}
    value.validate_models(valid)
    for mutation in (
        {**valid, "source": {"prefix": "PRIVATE", "eos_token_id": [128001, 128008, 128009]}},
        {**valid, "target": {"prefix": None, "eos_token_id": [1, 2]}},
    ):
        with pytest.raises(ValueError):
            value.validate_models(mutation)
    with pytest.raises(ValueError, match="private"):
        value.training_payload_private_free(value.TRAIN_ARTIFACTS["events_sha256"],
                                            b'{"step":1,"source":{"eos_token_id":[128001,128008,128009]}}\n')


@pytest.mark.parametrize("relative", [
    f"{value.CANDIDATE}/train/checkpoints/step-00512.pt",
    f"{value.CANDIDATE}/prepare/schedule.json",
    f"{value.CANDIDATE}/prepare/additions.json",
    f"{value.CANDIDATE}/train/DONE.json",
    f"{value.CANDIDATE}/final/rows.jsonl",
])
def test_install_refuses_every_non_allowlisted_payload(tmp_path, monkeypatch, relative):
    result = fixture(tmp_path / "remote", monkeypatch)
    result["files"][relative] = next(iter(result["files"].values()))
    monkeypatch.setattr(value.transfer, "REMOTE_ROOT", result["remote_root"])
    with pytest.raises(ValueError, match="non-allowlisted"):
        value.transfer.install_bundle(result, tmp_path / "local", value.TRAIN_FILES,
                                      "transfer.json", Path(value.__file__))
    assert not (tmp_path / "local").exists()


def test_remote_script_compiles_with_unresolved_pins():
    compile(value.remote_script(), "expanded-training-retrieval", "exec")
