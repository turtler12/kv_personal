from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CAMPAIGN = Path(__file__).parent
CONTROL_PATH = CAMPAIGN / "postselection_prospective_control.py"
SPEC = importlib.util.spec_from_file_location(
    "postselection_prospective_control", CONTROL_PATH
)
assert SPEC and SPEC.loader
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)
REPO = CAMPAIGN.parents[1]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")


def candidate_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    root = tmp_path / "development"
    large_mapper = root / "selected-nf4-mapper.safetensors"
    small_mapper = root / "normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
    large_mapper.parent.mkdir(parents=True)
    large_mapper.write_bytes(b"large mapper")
    small_mapper.write_bytes(b"small mapper")
    monkeypatch.setattr(control, "SMALL_MAPPER_SHA256", control.sha256(small_mapper))
    teacher = root / "teacher" / "manifest.json"
    write_json(teacher, {"indices": [0, 383]})

    large_candidates = []
    for ordinal, (name, correct, residual_kl) in enumerate(
        (("large-winner", 57, 0.8), ("large-loser", 55, 0.9))
    ):
        directory = root / name
        directory.mkdir()
        validation = directory / "validation.json"
        write_json(
            validation,
            {
                "count": 64,
                "residual_correct": correct,
                "mean_residual_source_teacher_kl": residual_kl,
                "mean_ridge_source_teacher_kl": 1.0,
                "rows": [
                    {
                        "row": index,
                        "residual_predicted": "A",
                        "residual_output": "A",
                    }
                    for index in range(64)
                ],
            },
        )
        write_json(
            directory / "sample_manifest.json",
            {
                "mapper_sha256": control.sha256(large_mapper),
                "teacher_manifest_sha256": control.sha256(teacher),
                "objective": "teacher_kl",
                "train": list(range(320)),
                "validation": list(range(320, 384)),
                "forbidden_final": [384, 454],
            },
        )
        (directory / "checkpoint.pt").write_bytes(f"large residual {ordinal}".encode())
        large_candidates.append(
            {
                "name": name,
                "path": str(validation),
                "sha256": control.sha256(validation),
                "correct": correct,
                "accuracy": correct / 64,
                "stable": True,
                "mean_residual_source_teacher_kl": residual_kl,
                "mean_ridge_source_teacher_kl": 1.0,
                "promotable": correct > 56,
            }
        )

    small_candidates = []
    for ordinal, (name, correct, ce) in enumerate(
        (("small-winner", 24, 0.7), ("small-loser", 22, 0.8))
    ):
        directory = root / name
        directory.mkdir()
        checkpoint = directory / "best.pt"
        checkpoint.write_bytes(f"small residual {ordinal}".encode())
        summary = directory / "summary.json"
        write_json(
            summary,
            {
                "best_validation_actual_greedy_accuracy": correct / 64,
                "best_validation_choice_cross_entropy": ce,
                "best_epoch": 1,
                "best_checkpoint": str(checkpoint),
                "mapper_sha256": control.sha256(small_mapper),
                "train_indices": [0, 319],
                "validation_indices": [320, 383],
            },
        )
        write_json(
            directory / "validation-epoch-001.json",
            {
                "count": 64,
                "results": [
                    {"row": index, "predicted": "A", "output": "A"}
                    for index in range(64)
                ],
            },
        )
        small_candidates.append(
            {
                "name": name,
                "path": str(summary),
                "sha256": control.sha256(summary),
                "best_epoch": 1,
                "correct": correct,
                "accuracy": correct / 64,
                "choice_cross_entropy": ce,
                "stable": True,
                "promotable": correct > 22,
            }
        )

    summary = {
        "schema_version": control.BASELINE_SCHEMA,
        "selection_only": True,
        "prospective_final_opened": False,
        "run_root": str(root),
        "waves_complete": True,
        "70b_to_8b": {
            "baseline_correct": 56,
            "expected_candidates": 2,
            "complete_candidates": 2,
            "candidates": large_candidates,
            "winner": large_candidates[0],
        },
        "8b_to_1b": {
            "baseline_correct": 22,
            "expected_candidates": 2,
            "complete_candidates": 2,
            "candidates": small_candidates,
            "winner": small_candidates[0],
        },
    }
    summary_path = root / "selection-summary.json"
    write_json(summary_path, summary)
    return {
        "root": root,
        "summary": summary,
        "summary_path": summary_path,
        "large_mapper": large_mapper,
        "small_mapper": small_mapper,
        "teacher": teacher,
    }


def freeze_args(paths: dict[str, Any], lock_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        repo=REPO,
        selection_summary=paths["summary_path"],
        mapper_70b_to_8b=paths["large_mapper"],
        mapper_8b_to_1b=paths["small_mapper"],
        lock_dir=lock_dir,
    )


def freeze_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path, str]:
    paths = candidate_fixture(tmp_path, monkeypatch)
    lock_dir = tmp_path / "lock"
    result = control.freeze(freeze_args(paths, lock_dir))
    return paths, Path(result["lock"]), result["sha256"]


def test_freeze_creates_exact_hash_bound_records_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    assert control.sha256(lock_path) == lock_sha
    lock = json.loads(lock_path.read_text())
    assert set(lock["profiles"]) == {"70b-to-8b", "8b-to-1b"}
    assert {"control", "shell", "lease_helper"} <= set(lock["source_files"])
    assert lock["prospective"] == {
        "materialized": False,
        "content_opened": False,
        "dataset": {"id": control.DATASET_ID, "revision": control.DATASET_REVISION},
        "subsets": ["mmsu", "bbh", "ifeval"],
        "rows_per_subset": 64,
        "row_count": 192,
        "selection_prefix": control.SELECTION_PREFIX,
    }
    assert not list((tmp_path / "lock").glob("*manifest*"))
    for profile, candidate in lock["profiles"].items():
        promotion_path = Path(candidate["promotion_record"]["path"])
        assert control.sha256(promotion_path) == candidate["promotion_record"]["sha256"]
        promotion = json.loads(promotion_path.read_text())
        assert promotion["profile"] == profile
        assert promotion["arms"] == control.PROFILE_SPECS[profile]["arms"]
        assert promotion["mapper_sha256"] == candidate["mapper"]["sha256"]
        assert promotion["residual_sha256"] == candidate["residual"]["sha256"]
        assert promotion["prospective_content_opened"] is False
    assert paths["summary_path"].is_file()


def test_freeze_rejects_ambiguous_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    section = paths["summary"]["70b_to_8b"]
    tied = dict(section["candidates"][0])
    tied["name"] = "large-tied"
    tied_dir = paths["root"] / tied["name"]
    tied_dir.mkdir()
    source = Path(section["candidates"][0]["path"])
    tied_path = tied_dir / "validation.json"
    tied_path.write_bytes(source.read_bytes())
    (tied_dir / "sample_manifest.json").write_bytes(
        (source.parent / "sample_manifest.json").read_bytes()
    )
    (tied_dir / "checkpoint.pt").write_bytes(
        (source.parent / "checkpoint.pt").read_bytes()
    )
    tied["path"] = str(tied_path)
    tied["sha256"] = control.sha256(tied_path)
    section["candidates"][1] = tied
    section["winner"] = section["candidates"][0]
    write_json(paths["summary_path"], paths["summary"])
    with pytest.raises(control.FailClosed, match="ambiguous 70b-to-8b winners"):
        control.freeze(freeze_args(paths, tmp_path / "lock"))
    assert not (tmp_path / "lock").exists()


def test_freeze_rejects_missing_hash_and_incomplete_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    paths["summary"]["70b_to_8b"]["candidates"][1].pop("sha256")
    write_json(paths["summary_path"], paths["summary"])
    with pytest.raises(control.FailClosed, match="hash must be"):
        control.freeze(freeze_args(paths, tmp_path / "lock-a"))

    paths = candidate_fixture(tmp_path / "second", monkeypatch)
    paths["summary"]["waves_complete"] = False
    write_json(paths["summary_path"], paths["summary"])
    with pytest.raises(control.FailClosed, match="waves are incomplete"):
        control.freeze(freeze_args(paths, tmp_path / "lock-b"))


def test_freeze_reconciles_nonwinner_artifacts_before_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    loser = paths["summary"]["70b_to_8b"]["candidates"][1]
    payload = json.loads(Path(loser["path"]).read_text())
    payload["residual_correct"] = 60
    write_json(Path(loser["path"]), payload)
    loser["sha256"] = control.sha256(Path(loser["path"]))
    write_json(paths["summary_path"], paths["summary"])
    with pytest.raises(control.FailClosed, match="complete matching 64-row gate"):
        control.freeze(freeze_args(paths, tmp_path / "lock"))


def test_lock_detects_changed_candidate_after_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    Path(lock["profiles"]["70b-to-8b"]["residual"]["path"]).write_bytes(b"changed")
    with pytest.raises(control.FailClosed, match="residual hash mismatch"):
        control.verify_lock(lock_path, lock_sha)


def test_same_baseline_cannot_mint_a_second_promotion_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, _lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    with pytest.raises(control.FailClosed, match="already minted"):
        control.freeze(freeze_args(paths, tmp_path / "second-lock"))
    assert not (tmp_path / "second-lock").exists()


def test_freeze_accepts_hash_sealed_completed_fallback_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    large_first = paths["summary"]["70b_to_8b"]["candidates"][0]
    large_first.update({"correct": 55, "accuracy": 55 / 64, "promotable": False})
    large_payload = json.loads(Path(large_first["path"]).read_text())
    large_payload["residual_correct"] = 55
    write_json(Path(large_first["path"]), large_payload)
    large_first["sha256"] = control.sha256(Path(large_first["path"]))
    paths["summary"]["70b_to_8b"]["winner"] = None
    small_first = paths["summary"]["8b_to_1b"]["candidates"][0]
    small_first.update({"correct": 22, "accuracy": 22 / 64, "promotable": False})
    small_payload = json.loads(Path(small_first["path"]).read_text())
    small_payload["best_validation_actual_greedy_accuracy"] = 22 / 64
    write_json(Path(small_first["path"]), small_payload)
    small_first["sha256"] = control.sha256(Path(small_first["path"]))
    paths["summary"]["8b_to_1b"]["winner"] = None
    write_json(paths["summary_path"], paths["summary"])

    fallback_root = paths["root"] / "fallback"
    fallback_dir = fallback_root / control.FALLBACK_OUTPUT_NAMES["70b-to-8b"]
    fallback_dir.mkdir(parents=True)
    fallback_validation = fallback_dir / "validation.json"
    write_json(
        fallback_validation,
        {
            "count": 64,
            "residual_correct": 57,
            "mean_residual_source_teacher_kl": 0.6,
            "mean_ridge_source_teacher_kl": 1.0,
            "rows": [
                {"residual_predicted": "A", "residual_output": "A"}
                for _index in range(64)
            ],
        },
    )
    write_json(
        fallback_dir / "sample_manifest.json",
        {
            "mapper_sha256": control.sha256(paths["large_mapper"]),
            "mapper_digest": "synthetic-large-mapper-digest",
            "teacher_manifest_sha256": control.sha256(paths["teacher"]),
            "objective": "task_aligned",
            "train": list(range(320)),
            "validation": list(range(320, 384)),
            "forbidden_final": [384, 454],
        },
    )
    (fallback_dir / "checkpoint.pt").write_bytes(b"fallback residual")
    fallback_candidate = {
        "name": control.FALLBACK_OUTPUT_NAMES["70b-to-8b"],
        "path": str(fallback_validation),
        "sha256": control.sha256(fallback_validation),
        "correct": 57,
        "accuracy": 57 / 64,
        "stable": True,
        "mean_residual_source_teacher_kl": 0.6,
        "mean_ridge_source_teacher_kl": 1.0,
        "promotable": True,
        "origin": "development_fallback",
    }
    small_fallback_dir = fallback_root / control.FALLBACK_OUTPUT_NAMES["8b-to-1b"]
    small_fallback_dir.mkdir()
    write_json(
        small_fallback_dir / "early-stop.json",
        {"status": "stopped", "stop_reason": "synthetic bounded stop"},
    )
    write_json(fallback_root / "run-config.json", control.FALLBACK_RUN_CONFIG)
    seal_path = fallback_root / "baseline-seal.json"
    teacher = paths["teacher"]
    data = paths["root"] / "openbookqa.parquet"
    data.write_bytes(b"development only")
    large_training = {
        "base_mode": "ridge",
        "feature_mode": "mapper_source_base",
        "residual_kind": "gated",
        "key_rank": 4,
        "value_rank": 64,
        "source_layers": 80,
        "target_layers": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "forbidden_final_indices": [384, 454],
        "steps": 320,
        "rollout_steps": 4,
        "lr": 0.0003,
        "min_lr": 0.00003,
        "warmup_steps": 8,
        "weight_decay": 0.01,
        "native_8b_anchor_weight": 0.05,
        "residual_scale": 0.3,
        "mapper_k": 2,
        "residual_input_dim": 384,
        "seed": 20260831,
        "objective": "task_aligned",
        "task_aligned_cycles": 1,
        "teacher_aux_weight": 0.1,
        "checkpoint_policy": (
            "every_80_steps: stop <=54/64, added invalid outputs, nonfinite, or "
            "<57/64 with <5% teacher-KL improvement"
        ),
    }
    persisted_validation = json.loads(fallback_validation.read_text())
    persisted_validation.update(
        {
            "schema_version": "ultravox-gated-residual-validation/v1",
            "status": "complete",
            "split": {
                "train": [0, 319],
                "validation": [320, 383],
                "final_384_454_opened": False,
            },
            "configuration": large_training,
            "source_pin": control.pinned_model("70b-to-8b", "source"),
            "target_pin": control.pinned_model("70b-to-8b", "target"),
            "mapper_path": str(paths["large_mapper"]),
            "mapper_digest": "synthetic-large-mapper-digest",
            "mapper_sha256": control.sha256(paths["large_mapper"]),
            "checkpoint_path": str(fallback_dir / "checkpoint.pt"),
            "checkpoint_sha256": control.sha256(fallback_dir / "checkpoint.pt"),
        }
    )
    write_json(fallback_validation, persisted_validation)
    fallback_candidate["sha256"] = control.sha256(fallback_validation)
    write_json(
        fallback_dir / "config.json",
        {
            "campaign_root": str(paths["root"]),
            "output_dir": str(fallback_dir),
            "mapper_path": str(paths["large_mapper"]),
            "teacher_dir": str(teacher.parent),
            "source_cache_dir": str(paths["root"] / "source-70b-nf4-openbookqa-dev"),
            "data_path": str(data),
            "steps": 80,
            "rollout_steps": 4,
            "lr": 0.0003,
            "min_lr": 0.00003,
            "warmup_steps": 8,
            "weight_decay": 0.01,
            "native_anchor_weight": 0.05,
            "residual_scale": 0.3,
            "seed": 20260831,
            "device": "cuda:0",
            "task_aligned_cycles": 1,
            "teacher_aux_weight": 0.1,
            "base_mode": "ridge",
            "feature_mode": "mapper_source_base",
            "residual_kind": "gated",
            "key_rank": 4,
            "value_rank": 64,
            "source_layers": 80,
            "target_layers": 32,
            "kv_heads": 8,
            "head_dim": 128,
            "train_indices": [0, 319],
            "validation_indices": [320, 383],
            "forbidden_final_indices": [384, 454],
            "objective": "task_aligned",
            "mapper_k": 2,
            "residual_input_dim": 384,
        },
    )
    monkeypatch.setattr(
        control,
        "checkpoint_metadata",
        lambda _path, _label: {
            "format_version": "real-kv-residual-rollout-checkpoint-v5",
            "step": 320,
            "base_mode": "ridge",
            "feature_mode": "mapper_source_base",
            "mapper_path": str(paths["large_mapper"]),
            "mapper_digest": "synthetic-large-mapper-digest",
            "source_device": "frozen_teacher_artifacts",
            "target_device": "cuda:0",
            "objective": "task_aligned",
            "source_teacher_pin": control.pinned_model("70b-to-8b", "source"),
            "target_decoder_pin": control.pinned_model("70b-to-8b", "target"),
            "native_8b_anchor_weight": 0.05,
            "residual_scale": 0.3,
            "training_config": large_training,
            "architecture": {
                "kind": "gated",
                "layers": 32,
                "heads": 8,
                "head_dim": 128,
                "input_dim": 384,
                "rank": 64,
                "key_rank": 4,
                "value_rank": 64,
            },
        },
    )
    write_json(
        seal_path,
        {
            "schema_version": control.FALLBACK_SEAL_SCHEMA,
            "selection_only": True,
            "prospective_final_opened": False,
            "baseline_run_root": str(paths["root"]),
            "baseline_summary": {
                "path": str(paths["summary_path"]),
                "sha256": control.sha256(paths["summary_path"]),
            },
            "candidate_artifacts": {
                key: [
                    {
                        "name": candidate["name"],
                        "path": str(Path(candidate["path"]).resolve()),
                        "sha256": candidate["sha256"],
                    }
                    for candidate in paths["summary"][key]["candidates"]
                ]
                for key in ("70b_to_8b", "8b_to_1b")
            },
            "selected_nf4_mapper": {
                "path": str(paths["large_mapper"]),
                "sha256": control.sha256(paths["large_mapper"]),
            },
            "small_pair_mapper": {
                "path": str(paths["small_mapper"]),
                "sha256": control.sha256(paths["small_mapper"]),
            },
            "teacher_manifest": {
                "path": str(teacher),
                "sha256": control.sha256(teacher),
            },
            "development_data": {
                "path": str(data),
                "sha256": control.sha256(data),
            },
            "stalled_pairs": ["70b_to_8b", "8b_to_1b"],
            "decision": "run_parallel_fallback",
        },
    )
    fallback: dict[str, Any] = {
        "schema_version": control.FALLBACK_SCHEMA,
        "selection_only": True,
        "prospective_final_opened": False,
        "fallback_wave_complete": True,
        "baseline_seal": {"path": str(seal_path), "sha256": control.sha256(seal_path)},
    }
    for key, threshold in (("70b_to_8b", 56), ("8b_to_1b", 22)):
        candidates = [
            dict(item, origin="baseline")
            for item in paths["summary"][key]["candidates"]
        ]
        if key == "70b_to_8b":
            candidates.append(fallback_candidate)
        fallback[key] = {
            "baseline_correct": threshold,
            "minimum_baseline_candidates": 2,
            "registered_candidate_capacity": "unbounded",
            "complete_candidates": len(candidates),
            "candidates": candidates,
            "winner": fallback_candidate if key == "70b_to_8b" else None,
            "fallback_outcome": {
                "schema_version": control.FALLBACK_OUTCOME_SCHEMA,
                "lane": key,
                "state": "complete" if key == "70b_to_8b" else "bounded_early_stop",
                "bounded_outcome": True,
                "exit_code": 0 if key == "70b_to_8b" else 1,
                "reason": None if key == "70b_to_8b" else "synthetic bounded stop",
                "development_rows_only": True,
                "prospective_final_opened": False,
                "output_dir": str(
                    fallback_dir if key == "70b_to_8b" else small_fallback_dir
                ),
                "artifacts": control.directory_records(
                    fallback_dir if key == "70b_to_8b" else small_fallback_dir
                ),
            },
        }
    fallback_path = seal_path.parent / "selection-summary.json"
    write_json(fallback_path, fallback)
    paths["summary_path"] = fallback_path
    result = control.freeze(freeze_args(paths, tmp_path / "fallback-lock"))
    lock = json.loads(Path(result["lock"]).read_text())
    assert lock["selection_summary"]["kind"] == "fallback"
    assert lock["selection_summary"]["baseline_summary"]["sha256"] == control.sha256(
        paths["root"] / "selection-summary.json"
    )
    assert lock["selection_summary"]["fallback_run_config"]["sha256"] == control.sha256(
        fallback_root / "run-config.json"
    )

    changed_config = json.loads((fallback_root / "run-config.json").read_text())
    changed_config["parallel_lanes"]["gpu1_8b_to_1b"]["rank"] = 16
    write_json(fallback_root / "run-config.json", changed_config)
    with pytest.raises(control.FailClosed, match="run configuration differs"):
        control.validate_selection_summary(fallback_path)

    write_json(fallback_root / "run-config.json", control.FALLBACK_RUN_CONFIG)
    large_config_path = fallback_dir / "config.json"
    changed_large_config = json.loads(large_config_path.read_text())
    changed_large_config["steps"] = 79
    write_json(large_config_path, changed_large_config)
    with pytest.raises(control.FailClosed, match="persisted configuration mismatch"):
        control.validate_selection_summary(fallback_path)

    changed_large_config["steps"] = 80
    write_json(large_config_path, changed_large_config)
    valid_checkpoint = control.checkpoint_metadata(
        fallback_dir / "checkpoint.pt", "synthetic"
    )
    valid_checkpoint["target_decoder_pin"] = "wrong@pin"
    monkeypatch.setattr(
        control, "checkpoint_metadata", lambda _path, _label: valid_checkpoint
    )
    with pytest.raises(control.FailClosed, match="checkpoint metadata mismatch"):
        control.validate_selection_summary(fallback_path)


def test_small_fallback_candidate_enforces_observed_zero_invalid_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    candidate = paths["summary"]["8b_to_1b"]["candidates"][0]
    candidate["origin"] = "development_fallback"
    candidate["stable"] = False
    candidate["invalid_output_rate"] = 1 / 64
    summary_path = Path(candidate["path"])
    summary = json.loads(summary_path.read_text())
    summary["objective"] = {"name": "full_vocab_ce"}
    summary["promotion_bounds"] = {
        "max_invalid_rate": 0.0,
        "min_accuracy_gain_from_ridge": 1 / 64,
    }
    write_json(summary_path, summary)
    candidate["sha256"] = control.sha256(summary_path)
    validation_path = summary_path.parent / "validation-epoch-001.json"
    validation = json.loads(validation_path.read_text())
    validation["invalid_output_rate"] = 1 / 64
    validation["results"][0]["invalid_output"] = True
    for row in validation["results"][1:]:
        row["invalid_output"] = False
    write_json(validation_path, validation)
    with pytest.raises(control.FailClosed, match="zero bound"):
        control.validate_candidate_artifact("8b-to-1b", candidate)


def test_small_fallback_reconciles_persisted_config_pins_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = tmp_path / "campaign"
    output = (
        campaign
        / "development-fallback-wave-20260831"
        / control.FALLBACK_OUTPUT_NAMES["8b-to-1b"]
    )
    output.mkdir(parents=True)
    mapper = (
        campaign
        / "8b-to-1b-ridge-arms"
        / "normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
    )
    mapper.parent.mkdir()
    mapper.write_bytes(b"small mapper")
    data = campaign / "data" / "openbookqa" / "test-00000-of-00001.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"development")
    residual = output / "best.pt"
    residual.write_bytes(b"synthetic checkpoint")
    config = {
        "model_path": str(campaign / "patched-1b"),
        "source_root": str(campaign / "target-8b-openbookqa-dev"),
        "data_path": str(data),
        "mapper_path": str(mapper),
        "output_dir": str(output),
        "device": "cuda:0",
        "epochs": 5,
        "rank": 8,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "gradient_accumulation": 8,
        "max_grad_norm": 1.0,
        "patience": 2,
        "max_new_tokens": 16,
        "seed": 20260831,
        "objective": "full_vocab_ce",
        "nonchoice_margin": 0.0,
        "stability_anchor_weight": 0.01,
        "max_invalid_rate": 0.0,
        "min_promotion_accuracy_gain": 1 / 64,
        "pair_key": "v05",
    }
    manifest = {
        "format_version": "ultravox-8b-to-1b-residual-run-v1",
        "created_at_utc": "synthetic",
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "final_test_access": "forbidden; no final-test CLI or code path exists",
        "mapper_path": str(mapper),
        "mapper_digest": "synthetic-small-mapper-digest",
        "mapper_sha256": control.sha256(mapper),
        "mapper_metadata": {},
        "pair": "v05",
        "source_pin": control.pinned_model("8b-to-1b", "source"),
        "target_pin": control.pinned_model("8b-to-1b", "target"),
        "objective": {
            "name": "full_vocab_ce",
            "nonchoice_margin": 0.0,
            "stability_anchor_weight": 0.01,
        },
        "selection_metric": "validation actual greedy OpenBookQA accuracy; CE tie-break",
        "promotion_bounds": {
            "max_invalid_rate": 0.0,
            "min_accuracy_gain_from_ridge": 1 / 64,
            "patience_epochs": 2,
        },
        "architecture": {
            "kind": "mlp",
            "layers": 16,
            "heads": 8,
            "head_dim": 64,
            "rank": 8,
            "initialization": "exact-zero output projections",
        },
        "config": config,
    }
    write_json(output / "run_manifest.json", manifest)
    validation = {
        "actual_greedy_accuracy": 24 / 64,
        "choice_cross_entropy": 0.7,
        "invalid_output_count": 0,
        "invalid_output_rate": 0.0,
        "count": 64,
        "indices": [320, 383],
        "results": [
            {"invalid_output": False, "predicted": "A", "output": "A"}
            for _index in range(64)
        ],
    }
    write_json(output / "validation-epoch-001.json", validation)
    summary = {
        **manifest,
        "completed_at_utc": "synthetic",
        "best_epoch": 1,
        "best_step": 40,
        "best_validation_actual_greedy_accuracy": 24 / 64,
        "best_validation_choice_cross_entropy": 0.7,
        "epochs_completed": 1,
        "optimizer_steps": 40,
        "best_checkpoint": str(residual),
        "last_checkpoint": str(output / "last.pt"),
    }
    summary_path = output / "summary.json"
    write_json(summary_path, summary)
    checkpoint_config = {
        **config,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "epoch": 1,
        "validation": {
            key: value for key, value in validation.items() if key != "results"
        },
    }
    checkpoint = {
        "format_version": "real-kv-residual-rollout-checkpoint-v5",
        "step": 40,
        "base_mode": "ridge",
        "feature_mode": "base",
        "mapper_path": str(mapper),
        "mapper_digest": "synthetic-small-mapper-digest",
        "target_device": "cuda:0",
        "objective": "full_vocab_ce",
        "source_teacher_pin": control.pinned_model("8b-to-1b", "source"),
        "target_decoder_pin": control.pinned_model("8b-to-1b", "target"),
        "native_8b_anchor_weight": 0.01,
        "residual_scale": 1.0,
        "training_config": checkpoint_config,
        "architecture": {
            "kind": "mlp",
            "layers": 16,
            "heads": 8,
            "head_dim": 64,
            "input_dim": 64,
            "rank": 8,
            "key_rank": 8,
            "value_rank": 8,
        },
    }
    monkeypatch.setattr(
        control, "checkpoint_metadata", lambda _path, _label: checkpoint
    )
    candidate = {
        "name": output.name,
        "path": str(summary_path),
        "sha256": control.sha256(summary_path),
        "best_epoch": 1,
        "correct": 24,
        "choice_cross_entropy": 0.7,
        "invalid_output_rate": 0.0,
        "stable": True,
        "promotable": True,
        "origin": "development_fallback",
    }
    reconciled = control.validate_candidate_artifact("8b-to-1b", candidate)
    assert reconciled["fallback_contract"]["development_data"][
        "sha256"
    ] == control.sha256(data)

    checkpoint["target_decoder_pin"] = "wrong@pin"
    with pytest.raises(control.FailClosed, match="checkpoint metadata mismatch"):
        control.validate_candidate_artifact("8b-to-1b", candidate)
    checkpoint["target_decoder_pin"] = control.pinned_model("8b-to-1b", "target")

    manifest["config"]["rank"] = 16
    summary["config"]["rank"] = 16
    write_json(output / "run_manifest.json", manifest)
    write_json(summary_path, summary)
    candidate["sha256"] = control.sha256(summary_path)
    with pytest.raises(control.FailClosed, match="persisted configuration mismatch"):
        control.validate_candidate_artifact("8b-to-1b", candidate)


def manifest_payload() -> dict[str, Any]:
    subsets = {}
    for subset in control.SUBSETS:
        rows = []
        for index in range(64):
            identity = f"{subset}/test.parquet:{index}"
            rows.append(
                {
                    "identity": identity,
                    "selection_sha256": control.row_selection_sha(subset, identity),
                }
            )
        subsets[subset] = {"available_rows": 64, "selected_rows": rows, "files": []}
    return {
        "schema_version": control.MANIFEST_SCHEMA,
        "content_opened": False,
        "metadata_only": True,
        "dataset_id": control.DATASET_ID,
        "dataset_revision": control.DATASET_REVISION,
        "selection_prefix": control.SELECTION_PREFIX,
        "rows_per_subset": 64,
        "subsets": subsets,
    }


def test_manifest_validator_rejects_extra_or_changed_rows(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    payload = manifest_payload()
    write_json(path, payload)
    _manifest, digest = control.validate_manifest(path)
    assert digest == control.sha256(path)
    payload["subsets"]["mmsu"]["selected_rows"][0]["selection_sha256"] = "0" * 64
    write_json(path, payload)
    with pytest.raises(control.FailClosed, match="selection function"):
        control.validate_manifest(path)


def fake_execution_outputs(
    commands: list[list[str]], command: list[str], lock: dict[str, Any]
) -> None:
    commands.append(command)
    if "freeze_voicebench_sample.py" in command[1]:
        output = Path(command[command.index("--output") + 1])
        write_json(output, manifest_payload())
        return
    if "evaluate_prospective_voicebench.py" in command[1]:
        profile = command[command.index("--profile") + 1]
        output_dir = Path(command[command.index("--output-dir") + 1])
        output_dir.mkdir()
        rows = output_dir / "rows.jsonl"
        rows.write_text("{}\n" * 192)
        candidate = lock["profiles"][profile]
        promotion = None
        if profile == "8b-to-1b":
            promotion = {"sha256": candidate["promotion_record"]["sha256"]}
        write_json(
            output_dir / "RESULT.json",
            {
                "schema_version": control.RUN_SCHEMA,
                "status": "completed",
                "manifest": {"sha256": command[command.index("--manifest-sha256") + 1]},
                "contract": {
                    "profile": profile,
                    "arms": control.PROFILE_SPECS[profile]["arms"],
                },
                "candidate": {
                    "mapper_sha256": candidate["mapper"]["sha256"],
                    "residual_sha256": candidate["residual"]["sha256"],
                    "promotion": promotion,
                },
                "rows_jsonl_sha256": control.sha256(rows),
            },
        )
        return
    if "score_prospective_voicebench.py" in command[1]:
        profile = command[command.index("--profile") + 1]
        candidate = lock["profiles"][profile]
        write_json(
            Path(command[command.index("--output") + 1]),
            {
                "schema_version": control.SCORE_SCHEMA,
                "manifest_sha256": command[
                    command.index("--expected-manifest-sha256") + 1
                ],
                "contract": {"arms": control.PROFILE_SPECS[profile]["arms"]},
                "candidate": {
                    "mapper_sha256": candidate["mapper"]["sha256"],
                    "residual_sha256": candidate["residual"]["sha256"],
                },
                "rows": [{} for _ in range(192)],
            },
        )
        return
    assert command[1:3] == [
        "-m",
        "router.research.real_kv_transfer.ultravox_multi_length_latency",
    ]
    profile = command[command.index("--profile") + 1]
    candidate = lock["profiles"][profile]
    write_json(
        Path(command[command.index("--output") + 1]),
        {
            "schema_version": control.LATENCY_SCHEMA,
            "status": "complete",
            "contract": {
                "profile": profile,
                "arms": ["native_small", "transfer", "native_large"],
                "generated_token_lengths": [16, 64, 128, 256],
                "warmups_per_arm_and_length": 3,
                "repetitions_per_arm_and_length": 12,
                "transfer_residual_enabled": True,
                "residual_compute_included_in_transfer_timing": True,
            },
            "pins": {
                "mapper_file_sha256": candidate["mapper"]["sha256"],
                "residual_file_sha256": candidate["residual"]["sha256"],
                "residual_metadata": {
                    "format_version": "real-kv-residual-rollout-checkpoint-v5",
                    "base_mode": "ridge",
                    "mapper_digest": "d" * 64,
                    "source_teacher_pin": control.pinned_model(profile, "source"),
                    "target_decoder_pin": control.pinned_model(profile, "target"),
                    "architecture": {
                        "layers": 32 if profile == "70b-to-8b" else 16,
                        "heads": 8,
                        "head_dim": 128 if profile == "70b-to-8b" else 64,
                    },
                },
            },
            "integrity": {
                "actual_warmup_trial_count": 36,
                "actual_measured_trial_count": 144,
                "all_forced_token_counts_exact": True,
                "all_summary_cells_present": True,
            },
        },
    )


def test_execute_materializes_then_runs_each_profile_once_with_exact_cli_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    data_root = tmp_path / "prospective-data"
    checkout = tmp_path / "voicebench-checkout"
    data_root.mkdir()
    checkout.mkdir()
    audio = tmp_path / "development-latency.wav"
    audio.write_bytes(b"not prospective audio")
    commands: list[list[str]] = []
    monkeypatch.setattr(control, "validate_runtime_compatibility", lambda _lock: None)
    monkeypatch.setattr(
        control, "validate_official_checkout", lambda _lock, _checkout: None
    )
    monkeypatch.setattr(
        control,
        "validate_active_lease",
        lambda _lock, _ready, _guard: {"devices": [0, 1], "synthetic": True},
    )

    def fake_run(command, *, cwd, env, log_path):
        assert cwd == REPO
        assert str(REPO / "research") in env["PYTHONPATH"]
        log_path.touch(exist_ok=False)
        fake_execution_outputs(commands, list(command), lock)

    monkeypatch.setattr(control, "run_command", fake_run)
    run_root = tmp_path / "one-shot"
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=run_root,
        lease_ready=tmp_path / "synthetic-lease-ready.json",
        lease_guard_pid=12345,
        python=Path("/usr/bin/python3"),
        local_files_only=True,
    )
    result = control.execute(args)
    assert result["status"] == "completed"
    state = json.loads((run_root / "execution-state.json").read_text())
    assert [item["name"] for item in state["phases"]] == [
        "materialize-manifest",
        "evaluate-70b-to-8b",
        "score-70b-to-8b",
        "latency-70b-to-8b",
        "evaluate-8b-to-1b",
        "score-8b-to-1b",
        "latency-8b-to-1b",
    ]
    assert all(item["status"] == "completed" for item in state["phases"])
    assert len(commands) == len(state["phases"])
    eval_large = commands[1]
    eval_small = commands[4]
    assert "--promotion-record" not in eval_large
    assert eval_large[eval_large.index("--profile") + 1] == "70b-to-8b"
    assert eval_small[eval_small.index("--profile") + 1] == "8b-to-1b"
    assert (
        eval_small[eval_small.index("--promotion-record-sha256") + 1]
        == lock["profiles"]["8b-to-1b"]["promotion_record"]["sha256"]
    )
    for command in (commands[3], commands[6]):
        profile = command[command.index("--profile") + 1]
        candidate = lock["profiles"][profile]
        assert (
            command[command.index("--mapper-sha256") + 1]
            == candidate["mapper"]["sha256"]
        )
        assert command[command.index("--residual") + 1] == candidate["residual"]["path"]
        assert (
            command[command.index("--residual-sha256") + 1]
            == candidate["residual"]["sha256"]
        )
        assert command[command.index("--lengths") + 1 : command.index("--warmups")] == [
            "16",
            "64",
            "128",
            "256",
        ]
        assert command[command.index("--warmups") + 1] == "3"
        assert command[command.index("--repetitions") + 1] == "12"
    with pytest.raises(FileExistsError):
        control.execute(args)
    assert len(commands) == 7
    args.run_root = tmp_path / "different-run-root"
    with pytest.raises(control.FailClosed, match="already been consumed"):
        control.execute(args)
    assert not args.run_root.exists()
    assert len(commands) == 7


def test_execute_failure_is_persisted_and_never_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    data_root = tmp_path / "prospective-data"
    checkout = tmp_path / "voicebench-checkout"
    data_root.mkdir()
    checkout.mkdir()
    audio = tmp_path / "latency.wav"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(control, "validate_runtime_compatibility", lambda _lock: None)
    monkeypatch.setattr(
        control, "validate_official_checkout", lambda _lock, _checkout: None
    )
    monkeypatch.setattr(
        control,
        "validate_active_lease",
        lambda _lock, _ready, _guard: {"devices": [0, 1], "synthetic": True},
    )

    def fail_materializer(command, *, cwd, env, log_path):
        log_path.touch(exist_ok=False)
        raise control.FailClosed("synthetic materializer failure")

    monkeypatch.setattr(control, "run_command", fail_materializer)
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=tmp_path / "failed-run",
        lease_ready=tmp_path / "synthetic-lease-ready.json",
        lease_guard_pid=12345,
        python=Path("/usr/bin/python3"),
        local_files_only=False,
    )
    with pytest.raises(control.FailClosed, match="synthetic materializer failure"):
        control.execute(args)
    state = json.loads((args.run_root / "execution-state.json").read_text())
    assert state["status"] == "failed_closed_non_resumable"
    assert state["prospective_content_opened"] is False
    assert len(state["phases"]) == 1
    assert state["phases"][0]["status"] == "failed"
    with pytest.raises(FileExistsError):
        control.execute(args)


def test_execute_rejects_latency_audio_inside_prospective_root_before_creating_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    data_root = tmp_path / "prospective-data"
    checkout = tmp_path / "checkout"
    data_root.mkdir()
    checkout.mkdir()
    audio = data_root / "mmsu" / "row.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"prospective")
    monkeypatch.setattr(control, "validate_runtime_compatibility", lambda _lock: None)
    monkeypatch.setattr(
        control, "validate_official_checkout", lambda _lock, _checkout: None
    )
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=tmp_path / "must-not-exist",
        lease_ready=tmp_path / "unused-lease-ready.json",
        lease_guard_pid=12345,
        python=Path("/usr/bin/python3"),
        local_files_only=False,
    )
    with pytest.raises(control.FailClosed, match="outside the prospective"):
        control.execute(args)
    assert not args.run_root.exists()


def test_reviewed_evaluator_passes_profile_compatibility_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    files_before = {path for path in tmp_path.rglob("*") if path.is_file()}

    control.validate_runtime_compatibility(lock)

    assert {path for path in tmp_path.rglob("*") if path.is_file()} == files_before


@pytest.mark.parametrize(
    ("old", "new"),
    (
        (
            'LATENCY_RESIDUAL_PROFILE_SCHEMA = "ultravox-latency-residual-profiles/v1"',
            'LATENCY_RESIDUAL_PROFILE_SCHEMA = "unreviewed"',
        ),
        (
            '    parser.add_argument("--residual", type=Path)\n',
            "",
        ),
        (
            "            lambda: _apply_residual(context, mapped, transferred, positions),\n",
            "            lambda: mapped,\n",
        ),
    ),
)
def test_latency_profile_compatibility_gate_rejects_mutations(
    old: str, new: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    latency = Path(lock["source_files"]["latency"]["path"])
    source = latency.read_text()
    assert source.count(old) == 1
    mutated = tmp_path / "mutated_latency.py"
    mutated.write_text(source.replace(old, new))
    lock["source_files"]["latency"]["path"] = str(mutated)

    with pytest.raises(control.FailClosed, match="latency runner lacks reviewed"):
        control.validate_runtime_compatibility(lock)


@pytest.mark.parametrize(
    ("old", "new"),
    (
        (
            'PROSPECTIVE_RESIDUAL_PROFILE_SCHEMA = "ultravox-prospective-residual-profiles/v1"',
            'PROSPECTIVE_RESIDUAL_PROFILE_SCHEMA = "unreviewed"',
        ),
        ("    campaign: Mapping[str, Any],\n", ""),
        ("        campaign=campaign,\n", "        campaign=None,\n"),
    ),
)
def test_profile_compatibility_gate_rejects_capability_mutations(
    old: str,
    new: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _paths, lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    evaluator = Path(lock["source_files"]["evaluator"]["path"])
    source = evaluator.read_text()
    assert source.count(old) == 1
    mutated = tmp_path / "mutated_evaluator.py"
    mutated.write_text(source.replace(old, new))
    lock["source_files"]["evaluator"]["path"] = str(mutated)

    with pytest.raises(control.FailClosed, match="lacks the reviewed profile-aware"):
        control.validate_runtime_compatibility(lock)


def test_active_lease_and_shell_guard_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    ready = tmp_path / "lease-ready.json"
    write_json(
        ready,
        {
            "devices": [0, 1],
            "allocation_bytes_per_gpu": 1,
            "pid": 111,
            "owner_pgid": 222,
            "parent_pid": 222,
        },
    )
    monkeypatch.setattr(control.os, "getpgrp", lambda: 222)
    monkeypatch.setattr(control.os, "getppid", lambda: 222)
    monkeypatch.setattr(control.os, "kill", lambda _pid, _signal: None)
    monkeypatch.setattr(control.os, "getpgid", lambda _pid: 222)
    ps_queries: list[list[str]] = []

    def fake_ps(command, **_kwargs):
        ps_queries.append(command)
        return SimpleNamespace(stdout="222\n")

    monkeypatch.setattr(control.subprocess, "run", fake_ps)
    assert control.validate_active_lease(lock, ready, 333)["pid"] == 111
    assert [command[-1] for command in ps_queries] == ["111", "333"]
    shell = (CAMPAIGN / "run_postselection_prospective.sh").read_text()
    assert "validate_quiet_window" in shell
    assert "for check in 1 2 3 4" in shell
    assert "stop_group_on_contention" in shell
    assert "parked schedulers observed (non-owning)" in shell
    assert "foreign scheduler detected" not in shell
    assert "LEASE_RESERVATION_BYTES=$((16 * 1024 * 1024 * 1024))" in shell
    assert '--allocation-bytes "$LEASE_RESERVATION_BYTES"' in shell
    assert '--lease-guard-pid "$GUARD_PID"' in shell
    assert 'kill -TERM -- "-$OWNER_PGID"' in shell
    assert "abort_group" in shell
    assert "trap abort_group TERM INT HUP" in shell

    monkeypatch.setattr(control.os, "getpgid", lambda pid: 999 if pid == 111 else 222)
    with pytest.raises(control.FailClosed, match="lease process ancestry mismatch"):
        control.validate_active_lease(lock, ready, 333)


def test_active_lease_accepts_handoff_readiness_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, _lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    ready = tmp_path / "lease-ready.json"
    write_json(
        ready,
        {
            "devices": [0, 1],
            "allocation_initial_bytes_per_gpu": control.PROSPECTIVE_LEASE_RESERVATION_BYTES,
            "allocation_current_bytes_per_gpu": control.PROSPECTIVE_LEASE_RESERVATION_BYTES,
            "handoff_at_utc": None,
            "same_pgid_worker_pids": [],
            "pid": 111,
            "owner_pgid": 222,
            "parent_pid": 222,
        },
    )
    monkeypatch.setattr(control.os, "getpgrp", lambda: 222)
    monkeypatch.setattr(control.os, "getppid", lambda: 222)
    monkeypatch.setattr(control.os, "kill", lambda _pid, _signal: None)
    monkeypatch.setattr(control.os, "getpgid", lambda _pid: 222)
    monkeypatch.setattr(
        control.subprocess,
        "run",
        lambda _command, **_kwargs: SimpleNamespace(stdout="222\n"),
    )

    assert control.validate_active_lease(lock, ready, 333)["pid"] == 111

    payload = json.loads(ready.read_text())
    payload["allocation_current_bytes_per_gpu"] = 1
    write_json(ready, payload)
    with pytest.raises(control.FailClosed, match="ancestry or device contract"):
        control.validate_active_lease(lock, ready, 333)


def test_python_resolution_preserves_virtualenv_symlink(tmp_path: Path) -> None:
    real = tmp_path / "python-real"
    real.write_text("#!/bin/sh\n")
    link = tmp_path / "venv-python"
    link.symlink_to(real)

    resolved = control.resolve_python_executable(link)

    assert resolved == str(link.absolute())
    assert resolved != str(real.resolve())


def test_official_checkout_mismatch_blocks_before_manifest_or_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    data_root = tmp_path / "prospective-data"
    checkout = tmp_path / "checkout"
    data_root.mkdir()
    checkout.mkdir()
    audio = tmp_path / "latency.wav"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(control, "validate_runtime_compatibility", lambda _lock: None)
    monkeypatch.setattr(
        control.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="wrong-commit\n"),
    )
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=tmp_path / "blocked-bad-scorer",
        lease_ready=tmp_path / "unused-lease-ready.json",
        lease_guard_pid=12345,
        python=Path("/usr/bin/python3"),
        local_files_only=False,
    )
    with pytest.raises(control.FailClosed, match="checkout commit mismatch"):
        control.execute(args)
    assert not args.run_root.exists()
