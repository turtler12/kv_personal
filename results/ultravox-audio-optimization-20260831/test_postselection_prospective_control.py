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


def test_lock_detects_changed_candidate_after_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    lock = json.loads(lock_path.read_text())
    Path(lock["profiles"]["70b-to-8b"]["residual"]["path"]).write_bytes(b"changed")
    with pytest.raises(control.FailClosed, match="residual hash mismatch"):
        control.verify_lock(lock_path, lock_sha)


def test_freeze_accepts_hash_sealed_completed_fallback_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = candidate_fixture(tmp_path, monkeypatch)
    seal_path = paths["root"] / "fallback" / "baseline-seal.json"
    write_json(
        seal_path,
        {
            "schema_version": control.FALLBACK_SEAL_SCHEMA,
            "prospective_final_opened": False,
            "baseline_summary": {
                "path": str(paths["summary_path"]),
                "sha256": control.sha256(paths["summary_path"]),
            },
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
        fallback[key] = {
            "baseline_correct": threshold,
            "minimum_baseline_candidates": 2,
            "registered_candidate_capacity": "unbounded",
            "complete_candidates": 2,
            "candidates": candidates,
            "winner": candidates[0],
            "fallback_outcome": {
                "bounded_outcome": True,
                "prospective_final_opened": False,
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
            },
            "pins": {"mapper_file_sha256": candidate["mapper"]["sha256"]},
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
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=tmp_path / "must-not-exist",
        python=Path("/usr/bin/python3"),
        local_files_only=False,
    )
    with pytest.raises(control.FailClosed, match="outside the prospective"):
        control.execute(args)
    assert not args.run_root.exists()


def test_current_evaluator_blocks_8b_residual_before_manifest_or_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paths, lock_path, lock_sha = freeze_fixture(tmp_path, monkeypatch)
    data_root = tmp_path / "prospective-data"
    checkout = tmp_path / "checkout"
    data_root.mkdir()
    checkout.mkdir()
    audio = tmp_path / "latency.wav"
    audio.write_bytes(b"audio")
    args = SimpleNamespace(
        lock=lock_path,
        lock_sha256=lock_sha,
        execute_final=control.EXECUTION_CONFIRMATION,
        data_root=data_root,
        latency_audio_file=audio,
        voicebench_checkout=checkout,
        run_root=tmp_path / "blocked-before-materialization",
        python=Path("/usr/bin/python3"),
        local_files_only=False,
    )
    with pytest.raises(control.FailClosed, match="cannot profile-validate"):
        control.execute(args)
    assert not args.run_root.exists()
