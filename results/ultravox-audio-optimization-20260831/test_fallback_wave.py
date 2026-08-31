from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

CAMPAIGN = Path(__file__).parent
SCRIPT = CAMPAIGN / "run_development_fallback_wave.sh"
CONTROL = CAMPAIGN / "fallback_wave_control.py"
SPEC = importlib.util.spec_from_file_location("fallback_wave_control", CONTROL)
assert SPEC and SPEC.loader
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")


def baseline_fixture(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "campaign"
    run = root / "overnight-audio-20260831"
    run.mkdir(parents=True)
    selected_mapper = run / "selected-nf4-mapper.safetensors"
    selected_mapper.write_bytes(b"selected-nf4-mapper")
    small_mapper = (
        root
        / "8b-to-1b-ridge-arms"
        / "normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
    )
    small_mapper.parent.mkdir(parents=True)
    small_mapper.write_bytes(b"small-mapper")
    teacher_manifest = run / "teacher-trajectories-r4" / "manifest.json"
    write_json(teacher_manifest, {"indices": [0, 383], "seed": 20260831})
    data_path = root / "data" / "openbookqa" / "test-00000-of-00001.parquet"
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"synthetic bounded development parquet identity")

    candidates: dict[str, list[dict[str, Any]]] = {
        "70b_to_8b": [],
        "8b_to_1b": [],
    }
    for ordinal, name in enumerate(sorted(control.EXPECTED_BASELINE_NAMES["70b_to_8b"])):
        directory = run / name
        validation = directory / "validation.json"
        write_json(validation, {"candidate": name, "ordinal": ordinal})
        write_json(
            directory / "sample_manifest.json",
            {
                "mapper_sha256": control.sha256(selected_mapper),
                "teacher_manifest_sha256": control.sha256(teacher_manifest),
                "objective": "teacher_kl",
            },
        )
        candidates["70b_to_8b"].append(
            {
                "name": name,
                "path": str(validation),
                "sha256": control.sha256(validation),
                "correct": 55,
                "accuracy": 55 / 64,
                "stable": True,
                "mean_residual_source_teacher_kl": 0.9 + ordinal,
                "mean_ridge_source_teacher_kl": 1.0 + ordinal,
                "promotable": False,
            }
        )
    for ordinal, name in enumerate(sorted(control.EXPECTED_BASELINE_NAMES["8b_to_1b"])):
        directory = run / name
        summary_path = directory / "summary.json"
        write_json(
            summary_path,
            {
                "mapper_sha256": control.sha256(small_mapper),
                "train_indices": [0, 319],
                "validation_indices": [320, 383],
                "candidate": name,
            },
        )
        candidates["8b_to_1b"].append(
            {
                "name": name,
                "path": str(summary_path),
                "sha256": control.sha256(summary_path),
                "best_epoch": ordinal + 1,
                "correct": 21,
                "accuracy": 21 / 64,
                "choice_cross_entropy": 1.0 + ordinal,
                "stable": True,
                "promotable": False,
            }
        )

    baseline_summary = {
        "schema_version": control.BASELINE_SCHEMA,
        "selection_only": True,
        "prospective_final_opened": False,
        "run_root": str(run),
        "70b_to_8b": {
            "baseline_correct": 56,
            "expected_candidates": 2,
            "complete_candidates": 2,
            "candidates": candidates["70b_to_8b"],
            "winner": None,
        },
        "8b_to_1b": {
            "baseline_correct": 22,
            "expected_candidates": 2,
            "complete_candidates": 2,
            "candidates": candidates["8b_to_1b"],
            "winner": None,
        },
        "waves_complete": True,
    }
    summary_path = run / "selection-summary.json"
    write_json(summary_path, baseline_summary)
    return {
        "root": root,
        "run": run,
        "summary": summary_path,
        "selected_mapper": selected_mapper,
        "small_mapper": small_mapper,
        "teacher_dir": teacher_manifest.parent,
        "data": data_path,
    }


def validate(paths: dict[str, Path]):
    return control.validate_baseline(
        run_root=paths["run"],
        summary_path=paths["summary"],
        selected_mapper=paths["selected_mapper"],
        small_mapper=paths["small_mapper"],
        teacher_dir=paths["teacher_dir"],
        data_path=paths["data"],
    )


def test_baseline_validation_seals_exact_candidates_and_joint_stall(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    _summary, seal = validate(paths)
    assert seal["decision"] == "run_parallel_fallback"
    assert set(seal["stalled_pairs"]) == {"70b_to_8b", "8b_to_1b"}
    assert len(seal["candidate_artifacts"]["70b_to_8b"]) == 2
    assert len(seal["candidate_artifacts"]["8b_to_1b"]) == 2
    assert all(
        len(item["sha256"]) == 64
        for values in seal["candidate_artifacts"].values()
        for item in values
    )
    assert seal["prospective_final_opened"] is False
    assert seal["development_data"]["sha256"] == control.sha256(paths["data"])


def test_baseline_validation_waits_for_all_four_candidates(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    payload = json.loads(paths["summary"].read_text())
    payload["70b_to_8b"]["candidates"].pop()
    payload["70b_to_8b"]["complete_candidates"] = 1
    write_json(paths["summary"], payload)
    with pytest.raises(control.NotReadyError, match="every frozen candidate"):
        validate(paths)


def test_baseline_validation_rejects_candidate_hash_change(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    payload = json.loads(paths["summary"].read_text())
    Path(payload["8b_to_1b"]["candidates"][0]["path"]).write_text("tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate(paths)


def test_prelaunch_verification_rejects_development_data_change(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    _summary, seal = validate(paths)
    seal_path = tmp_path / "baseline-seal.json"
    write_json(seal_path, seal)
    paths["data"].write_bytes(b"changed after baseline seal")
    with pytest.raises(ValueError, match="no longer matches"):
        control.verify_baseline_seal(seal_path)


def test_any_baseline_winner_prevents_parallel_fallback(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    payload = json.loads(paths["summary"].read_text())
    payload["70b_to_8b"]["winner"] = payload["70b_to_8b"]["candidates"][0]
    write_json(paths["summary"], payload)
    _summary, seal = validate(paths)
    assert seal["decision"] == "baseline_gate_not_jointly_stalled"
    assert seal["stalled_pairs"] == ["8b_to_1b"]


def test_nonzero_with_early_stop_is_a_bounded_inspectable_outcome(tmp_path: Path) -> None:
    output = tmp_path / control.LANE_OUTPUT_NAMES["70b_to_8b"]
    write_json(
        output / "early-stop.json",
        {"status": "stopped", "stop_reason": "accuracy_at_or_below_54_of_64"},
    )
    (output / "checkpoint-0080.pt").write_bytes(b"checkpoint")
    outcome = control.classify_outcome(
        lane="70b_to_8b", output_dir=output, exit_code=1
    )
    assert outcome["state"] == "bounded_early_stop"
    assert outcome["bounded_outcome"] is True
    assert outcome["exit_code"] == 1
    assert {Path(item["path"]).name for item in outcome["artifacts"]} == {
        "early-stop.json",
        "checkpoint-0080.pt",
    }


def test_nonzero_without_marker_is_not_misreported_as_complete(tmp_path: Path) -> None:
    outcome = control.classify_outcome(
        lane="8b_to_1b", output_dir=tmp_path / "partial", exit_code=2
    )
    assert outcome["state"] == "failed"
    assert outcome["bounded_outcome"] is False


def complete_outcome(lane: str, output: Path) -> dict[str, Any]:
    return {
        "schema_version": control.OUTCOME_SCHEMA,
        "lane": lane,
        "state": "complete",
        "bounded_outcome": True,
        "exit_code": 0,
        "prospective_final_opened": False,
        "output_dir": str(output),
        "artifacts": [],
    }


def test_combined_summary_accepts_more_than_two_candidates(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    _baseline, seal = validate(paths)
    fallback = tmp_path / "fallback"
    seal_path = fallback / "baseline-seal.json"
    write_json(seal_path, seal)

    large = fallback / control.LANE_OUTPUT_NAMES["70b_to_8b"]
    rows = [
        {"residual_predicted": "A", "residual_output": "A"} for _ in range(64)
    ]
    write_json(
        large / "validation.json",
        {
            "count": 64,
            "residual_correct": 57,
            "mean_residual_source_teacher_kl": 0.8,
            "mean_ridge_source_teacher_kl": 1.0,
            "rows": rows,
        },
    )

    small = fallback / control.LANE_OUTPUT_NAMES["8b_to_1b"]
    write_json(
        small / "summary.json",
        {
            "best_epoch": 1,
            "best_validation_actual_greedy_accuracy": 23 / 64,
            "best_validation_choice_cross_entropy": 0.7,
            "objective": {"name": "full_vocab_ce"},
            "promotion_bounds": {
                "max_invalid_rate": 0.0,
                "min_accuracy_gain_from_ridge": 1 / 64,
            },
        },
    )
    write_json(
        small / "validation-epoch-001.json",
        {
            "count": 64,
            "invalid_output_rate": 0.0,
            "results": [{"invalid_output": False} for _ in range(64)],
        },
    )
    large_outcome = fallback / "large-outcome.json"
    small_outcome = fallback / "small-outcome.json"
    write_json(large_outcome, complete_outcome("70b_to_8b", large))
    write_json(small_outcome, complete_outcome("8b_to_1b", small))

    result = control.combined_summary(
        baseline_summary_path=paths["summary"],
        baseline_seal_path=seal_path,
        large_output=large,
        small_output=small,
        large_outcome_path=large_outcome,
        small_outcome_path=small_outcome,
    )
    assert result["fallback_wave_complete"] is True
    assert result["70b_to_8b"]["complete_candidates"] == 3
    assert result["8b_to_1b"]["complete_candidates"] == 3
    assert result["70b_to_8b"]["registered_candidate_capacity"] == "unbounded"
    assert result["8b_to_1b"]["registered_candidate_capacity"] == "unbounded"
    assert result["70b_to_8b"]["winner"]["origin"] == "development_fallback"
    assert result["8b_to_1b"]["winner"]["origin"] == "development_fallback"
    assert result["prospective_final_opened"] is False


def test_combined_summary_detects_baseline_mutation_after_seal(tmp_path: Path) -> None:
    paths = baseline_fixture(tmp_path)
    _baseline, seal = validate(paths)
    seal_path = tmp_path / "seal.json"
    write_json(seal_path, seal)
    paths["summary"].write_text(paths["summary"].read_text() + " ")
    with pytest.raises(ValueError, match="no longer matches"):
        control.combined_summary(
            baseline_summary_path=paths["summary"],
            baseline_seal_path=seal_path,
            large_output=tmp_path / "large",
            small_output=tmp_path / "small",
            large_outcome_path=tmp_path / "large-outcome.json",
            small_outcome_path=tmp_path / "small-outcome.json",
        )


def test_driver_is_opt_in_and_shell_syntax_is_valid() -> None:
    syntax = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    environment = os.environ.copy()
    environment.pop("ENABLE_ULTRAVOX_DEVELOPMENT_FALLBACK", None)
    refused = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, env=environment
    )
    assert refused.returncode == 64
    assert "ENABLE_ULTRAVOX_DEVELOPMENT_FALLBACK=1" in refused.stderr


def test_driver_preserves_exact_gpu_and_experiment_contract() -> None:
    source = SCRIPT.read_text()
    for required in (
        'required_quiet_checks=4',
        'sleep 30',
        'sleep 3',
        "pgrep -f '^bash -s$'",
        'gpu_dual_lease.py',
        'LEASE_HELPER="${ULTRAVOX_GPU_LEASE_HELPER:-$BASE_RUN/gpu_dual_lease.py}"',
        'CONTROL="$SCRIPT_DIR/fallback_wave_control.py"',
        'export PYTHONPATH="$REPO/research${PYTHONPATH:+:$PYTHONPATH}"',
        '--devices 0,1',
        '--poll-seconds 1',
        'kill -TERM -- "-$owner_pgid"',
        'CUDA_VISIBLE_DEVICES=0',
        'CUDA_VISIBLE_DEVICES=1',
        'train-task-aligned-eval',
        '--task-aligned-cycles 1',
        '--steps 80',
        '--objective full_vocab_ce',
        '--rank 8',
        '--stability-anchor-weight 0.01',
        '--max-invalid-rate 0.0',
        '--min-promotion-accuracy-gain 0.015625',
        'selection-summary.json',
        'verify-seal',
    ):
        assert required in source
    lease = source.index("\nstart_gpu_lease\n")
    guard = source.index("\nguard_exclusive_window &\n")
    quiet = source.index("\nvalidate_leased_quiet_window\n")
    large_launch = source.index("\nCUDA_VISIBLE_DEVICES=0")
    assert lease < guard < quiet < large_launch
    assert 'LEASE_HELPER="$REPO/' not in source
    assert 'source "$BASE_RUN/run_remote_campaign.sh"' not in source
    assert 'mv "$BASE_RUN' not in source
    assert 'rm -f "$BASE_RUN' not in source
    for forbidden_command in ("materialize", "run_voicebench", "score_voicebench"):
        assert forbidden_command not in source
