from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "run_ultravox_ridge_multiarm.py"
)
REFERENCE_SCRIPT = SCRIPT.with_name("fit_evaluate_ultravox_ridge.py")
spec = importlib.util.spec_from_file_location("run_ultravox_ridge_multiarm", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def observation(at: float = 1.0):
    return module.ProbeObservation(
        observed_at_utc="2026-08-31T08:00:00+00:00",
        monotonic_seconds=at,
        compute_pids=(123,),
        scheduler_pids=(),
        parent_guard_pid=100,
        owner_pgid=100,
    )


def receipt(start: float = 1.0):
    return {
        "window_id": "window-1",
        "poll_seconds": 1.0,
        "maximum_allowed_gap_seconds": 3.0,
        "observation_count": 2,
        "observations": [
            observation(start).to_dict(),
            observation(start + 1.0).to_dict(),
        ],
        "contention_marker": "/campaign/.contention-abort",
        "clean_at_seal": True,
    }


def stage_file(tmp_path: Path, name: str, value: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(value)
    return path


def write_cache(path: Path, *, index: int, role: str, sequence_length: int = 12) -> None:
    if role == "source":
        metadata = {
            "source_model": module.SOURCE_MODEL_ID,
            "source_revision": module.SOURCE_REVISION,
            "source_quantization": "nf4",
            "sample_index": str(index),
            "key_space": "content_pre_rope",
            "sequence_length": str(sequence_length),
        }
    else:
        metadata = {
            "target_model": module.TARGET_MODEL_ID,
            "target_revision": module.TARGET_REVISION,
            "sample_index": str(index),
            "key_space": "content_pre_rope",
            "sequence_length": str(sequence_length),
        }
    header = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header)


def write_baseline(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "wrapper_revision": module.TARGET_REVISION,
                "runtime_backbone_revision": module.TARGET_BACKBONE_REVISION,
                "results": [{"index": index} for index in range(384)],
            }
        )
    )


def test_protocol_is_fixed_to_development_rows_and_loads_evaluator_once() -> None:
    module.validate_frozen_protocol()
    assert module.TRAIN_INDICES == tuple(range(320))
    assert module.EVAL_INDICES == tuple(range(320, 384))
    assert len(module.ARMS) == 8
    assert (2, 10.0) not in module.ARMS

    tree = ast.parse(SCRIPT.read_text())
    model_loads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "AutoModel"
    ]
    assert len(model_loads) == 1
    assert "prospective_voicebench" not in SCRIPT.read_text().lower()
    top_level_imports = {
        alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert "torch" not in top_level_imports
    assert "transformers" not in top_level_imports


def test_fit_and_evaluation_semantics_match_reference_script() -> None:
    class Score:
        def __init__(self, *values):
            self.values = values

        def __eq__(self, other):
            return isinstance(other, Score) and self.values == other.values

    reference_tree = ast.parse(REFERENCE_SCRIPT.read_text())
    reference_scores = next(
        node
        for node in reference_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "normalized_scores"
    )
    namespace = {"LayerPairScore": Score}
    exec(compile(ast.Module(body=[reference_scores], type_ignores=[]), "<reference>", "exec"), namespace)
    assert module.normalized_scores(Score) == namespace["normalized_scores"]()

    runner_tree = ast.parse(SCRIPT.read_text())

    def fit_call(tree: ast.AST) -> ast.Call:
        return next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "fit_transfer_map"
        )

    runner_fit = fit_call(runner_tree)
    reference_fit = fit_call(reference_tree)
    runner_keywords = {item.arg: item.value for item in runner_fit.keywords}
    reference_keywords = {item.arg: item.value for item in reference_fit.keywords}
    for name in ("solve_dtype", "standardize"):
        assert ast.dump(runner_keywords[name]) == ast.dump(reference_keywords[name])
    def runner_value(name: str):
        value = runner_keywords[name]
        if isinstance(value, ast.Name):
            return getattr(module, value.id)
        return ast.literal_eval(value)

    assert runner_value("source_model_id") == ast.literal_eval(
        reference_keywords["source_model_id"]
    )
    assert runner_value("source_revision") == ast.literal_eval(
        reference_keywords["source_revision"]
    )
    assert runner_value("target_model_id") == ast.literal_eval(
        reference_keywords["target_model_id"]
    )
    assert runner_value("target_revision") == ast.literal_eval(
        reference_keywords["target_revision"]
    )

    def mapping_keywords(tree: ast.AST) -> set[str | None]:
        call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "map_source_cache_to_target_cache"
        )
        return {item.arg for item in call.keywords}

    assert mapping_keywords(runner_tree) == mapping_keywords(reference_tree) == {
        "positions",
        "target_rope",
    }


def test_guard_witness_requires_clean_observations_and_latches_marker(
    tmp_path: Path,
) -> None:
    times = iter((1.0, 1.2, 1.4))
    witness = module.GuardWitness(
        probe=lambda: observation(next(times)),
        contention_marker=tmp_path / "contention",
        poll_seconds=3.0,
        terminate_on_violation=False,
    )
    witness.start()
    start = witness.begin_stage()
    clean = witness.receipt(start)
    assert clean["clean_at_seal"] is True
    assert clean["observation_count"] == 2

    witness.contention_marker.write_text("foreign compute\n")
    with pytest.raises(module.SafetyViolation, match="contention marker"):
        witness.receipt(start)
    witness.stop()


def test_guard_witness_rejects_marker_created_during_probe(tmp_path: Path) -> None:
    marker = tmp_path / "contention"

    def probe():
        marker.write_text("foreign compute\n")
        return observation()

    witness = module.GuardWitness(
        probe=probe,
        contention_marker=marker,
        poll_seconds=1.0,
        terminate_on_violation=False,
    )
    with pytest.raises(module.SafetyViolation, match="appeared during ownership query"):
        witness.start()


def test_guard_receipt_rejects_scheduler_and_observation_gap() -> None:
    unsafe_scheduler = receipt()
    unsafe_scheduler["observations"][1]["scheduler_pids"] = [999]
    with pytest.raises(module.SafetyViolation, match="external scheduler"):
        module.validate_guard_receipt(unsafe_scheduler)

    unsafe_gap = receipt()
    unsafe_gap["observations"][1]["monotonic_seconds"] = 4.1
    with pytest.raises(
        module.SafetyViolation, match="unsafe ownership observation gap"
    ):
        module.validate_guard_receipt(unsafe_gap)

    out_of_order = receipt()
    out_of_order["observations"][1]["monotonic_seconds"] = 0.5
    with pytest.raises(module.SafetyViolation, match="out of order"):
        module.validate_guard_receipt(out_of_order)


def test_system_probe_rejects_foreign_compute_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module.os, "getpid", lambda: 50)

    def getpgid(pid: int) -> int:
        return 100 if pid == 10 else 999

    monkeypatch.setattr(module.os, "getpgid", getpgid)
    calls = iter(
        (
            subprocess.CompletedProcess([], 0, stdout="200\n", stderr=""),
            subprocess.CompletedProcess([], 1, stdout="", stderr=""),
        )
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: next(calls))
    with pytest.raises(module.SafetyViolation, match="foreign compute PID 200"):
        module.system_probe(parent_guard_pid=10, owner_pgid=100)


def test_system_probe_fails_closed_when_compute_pid_disappears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module.os, "getpid", lambda: 50)

    def getpgid(pid: int) -> int:
        if pid == 200:
            raise ProcessLookupError
        return 100

    monkeypatch.setattr(module.os, "getpgid", getpgid)
    calls = iter(
        (
            subprocess.CompletedProcess([], 0, stdout="200\n", stderr=""),
            subprocess.CompletedProcess([], 1, stdout="", stderr=""),
        )
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: next(calls))
    with pytest.raises(module.SafetyViolation, match="disappeared"):
        module.system_probe(parent_guard_pid=10, owner_pgid=100)


def test_stage_commit_is_atomic_checksummed_and_corruption_fails_closed(
    tmp_path: Path,
) -> None:
    source = stage_file(tmp_path, "artifact.bin", b"complete")
    stage_dir = module.commit_stage(
        stage_root=tmp_path / "fits",
        arm="arm-a",
        config_sha256="config",
        artifacts=(source,),
        guard_receipt=receipt(),
        metadata={"kind": "fit"},
    )
    seal = module.validate_stage(
        stage_dir, arm="arm-a", config_sha256="config", required=("artifact.bin",)
    )
    assert seal is not None
    assert not source.exists()

    (stage_dir / "artifact.bin").write_bytes(b"corrupt")
    with pytest.raises(module.SafetyViolation, match="failed verification"):
        module.validate_stage(
            stage_dir, arm="arm-a", config_sha256="config", required=("artifact.bin",)
        )


def test_unsealed_attempt_is_never_resumable(tmp_path: Path) -> None:
    stage_dir = tmp_path / "fits" / "arm-a"
    stage_dir.mkdir(parents=True)
    (stage_dir / "mapper.safetensors").write_bytes(b"partial")
    with pytest.raises(module.SafetyViolation, match="unsealed checkpoint"):
        module.validate_stage(
            stage_dir,
            arm="arm-a",
            config_sha256="config",
            required=("mapper.safetensors", "fit.json"),
        )


def test_evaluation_must_bind_fit_seal_before_atomic_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm = module.arm_name(1, 1.0)
    fit_staging = tmp_path / "fit-staging"
    fit_staging.mkdir()
    mapper = stage_file(fit_staging, "mapper.safetensors", b"mapper")
    fit_json = stage_file(fit_staging, "fit.json", b"{}\n")
    fit_dir = module.commit_stage(
        stage_root=tmp_path / "checkpoint" / "fits",
        arm=arm,
        config_sha256="config",
        artifacts=(mapper, fit_json),
        guard_receipt=receipt(),
        metadata={"kind": "fit"},
    )

    output_root = (tmp_path / "quarantined-output").resolve()
    output_mapper = output_root / f"{arm}.safetensors"
    payload = {
        "arm": arm,
        "train_indices": list(module.TRAIN_INDICES),
        "eval_indices": list(module.EVAL_INDICES),
        "mapper_path": str(output_mapper),
        "results": [{"index": index} for index in module.EVAL_INDICES],
    }
    eval_staging = tmp_path / "eval-staging"
    eval_staging.mkdir()
    result = eval_staging / "result.json"
    result.write_text(json.dumps(payload))
    evaluation_dir = module.commit_stage(
        stage_root=tmp_path / "checkpoint" / "evaluations",
        arm=arm,
        config_sha256="config",
        artifacts=(result,),
        guard_receipt=receipt(10.0),
        metadata={
            "kind": "evaluation",
            "fit_seal_sha256": module.sha256_file(fit_dir / "seal.json"),
        },
    )

    module.materialize_completed_arm(
        fit_dir=fit_dir,
        evaluation_dir=evaluation_dir,
        output_root=output_root,
        arm=arm,
        config_sha256="config",
        contention_marker=tmp_path / "contention",
    )
    assert output_mapper.read_bytes() == b"mapper"
    assert json.loads((output_root / f"{arm}.json").read_text())[
        "eval_indices"
    ] == list(range(320, 384))

    seal_path = evaluation_dir / "seal.json"
    seal = json.loads(seal_path.read_text())
    seal["metadata"]["fit_seal_sha256"] = "wrong"
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(module.SafetyViolation, match="does not bind"):
        module.materialize_completed_arm(
            fit_dir=fit_dir,
            evaluation_dir=evaluation_dir,
            output_root=output_root,
            arm=arm,
            config_sha256="config",
            contention_marker=tmp_path / "contention",
        )

    seal["metadata"]["fit_seal_sha256"] = module.sha256_file(fit_dir / "seal.json")
    seal_path.write_text(json.dumps(seal))
    marker = tmp_path / "contention"
    marker.write_text("foreign compute\n")
    output_mapper.unlink()
    (output_root / f"{arm}.json").unlink()
    with pytest.raises(module.SafetyViolation, match="after contention"):
        module.materialize_completed_arm(
            fit_dir=fit_dir,
            evaluation_dir=evaluation_dir,
            output_root=output_root,
            arm=arm,
            config_sha256="config",
            contention_marker=marker,
        )
    assert not output_mapper.exists()

    marker.unlink()
    real_atomic_copy = module.atomic_copy

    def copy_and_contend(source: Path, destination: Path) -> None:
        real_atomic_copy(source, destination)
        if destination.suffix == ".safetensors":
            marker.write_text("foreign compute during materialization\n")

    monkeypatch.setattr(module, "atomic_copy", copy_and_contend)
    with pytest.raises(module.SafetyViolation, match="during output materialization"):
        module.materialize_completed_arm(
            fit_dir=fit_dir,
            evaluation_dir=evaluation_dir,
            output_root=output_root,
            arm=arm,
            config_sha256="config",
            contention_marker=marker,
        )
    assert output_mapper.is_file()
    assert not (output_root / f"{arm}.json").exists()


def test_result_validator_rejects_any_nonselection_row(tmp_path: Path) -> None:
    arm = module.arm_name(1, 1.0)
    output_mapper = tmp_path / f"{arm}.safetensors"
    payload = {
        "arm": arm,
        "train_indices": list(module.TRAIN_INDICES),
        "eval_indices": [*module.EVAL_INDICES[:-1], 384],
        "mapper_path": str(output_mapper),
        "results": [{"index": index} for index in [*module.EVAL_INDICES[:-1], 384]],
    }
    result = tmp_path / "result.json"
    result.write_text(json.dumps(payload))
    with pytest.raises(
        module.SafetyViolation, match="outside the frozen development split"
    ):
        module.validate_result_payload(result, arm=arm, output_mapper=output_mapper)


def test_input_manifest_hashes_only_rows_zero_through_383_and_detects_drift(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    for index in range(384):
        write_cache(source / f"sample-{index:03d}.safetensors", index=index, role="source")
        write_cache(target / f"sample-{index:03d}.safetensors", index=index, role="target")
    # A sentinel outside the frozen split must not enter the manifest.
    (source / "sample-384.safetensors").write_bytes(b"forbidden")
    baseline = tmp_path / "baseline.json"
    write_baseline(baseline)
    manifest_path = tmp_path / "input-manifest.json"

    manifest = module.build_or_validate_input_manifest(
        manifest_path, source, target, baseline
    )
    assert len(manifest["cache_files"]) == 768
    assert all("sample-384" not in item["path"] for item in manifest["cache_files"])
    module.build_or_validate_input_manifest(manifest_path, source, target, baseline)

    changed = target / "sample-383.safetensors"
    changed.write_bytes(changed.read_bytes() + b"changed-size")
    with pytest.raises(module.SafetyViolation, match="frozen cache changed"):
        module.build_or_validate_input_manifest(manifest_path, source, target, baseline)


def test_input_manifest_rejects_wrong_cache_and_baseline_model_pins(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    for index in range(384):
        write_cache(source / f"sample-{index:03d}.safetensors", index=index, role="source")
        write_cache(target / f"sample-{index:03d}.safetensors", index=index, role="target")
    baseline = tmp_path / "baseline.json"
    write_baseline(baseline)

    wrong = source / "sample-007.safetensors"
    write_cache(wrong, index=8, role="source")
    with pytest.raises(module.SafetyViolation, match="source cache provenance"):
        module.build_or_validate_input_manifest(
            tmp_path / "manifest.json", source, target, baseline
        )

    write_cache(wrong, index=7, role="source")
    payload = json.loads(baseline.read_text())
    payload["wrapper_revision"] = "wrong"
    baseline.write_text(json.dumps(payload))
    with pytest.raises(module.SafetyViolation, match="baseline model pins"):
        module.build_or_validate_input_manifest(
            tmp_path / "manifest.json", source, target, baseline
        )


def test_loaded_mapper_must_preserve_fit_semantics_pins_and_digest() -> None:
    artifact = SimpleNamespace(
        source_model_id=module.SOURCE_MODEL_ID,
        source_revision=module.SOURCE_REVISION,
        target_model_id=module.TARGET_MODEL_ID,
        target_revision=module.TARGET_REVISION,
        metadata={
            "k": "2",
            "ridge_lambda": "100.0",
            "solve_dtype": "float32",
            "standardize": "true",
        },
        digest=lambda: "digest",
    )
    module.validate_loaded_mapper_artifact(
        artifact, k=2, ridge_lambda=100.0, expected_digest="digest"
    )
    artifact.target_revision = "wrong"
    with pytest.raises(module.SafetyViolation, match="model pins"):
        module.validate_loaded_mapper_artifact(
            artifact, k=2, ridge_lambda=100.0, expected_digest="digest"
        )


def test_cli_rejects_a_guard_poll_slower_than_existing_three_second_guard(
    tmp_path: Path,
) -> None:
    common = [
        "--output-root",
        str(tmp_path / "out"),
        "--checkpoint-root",
        str(tmp_path / "checkpoints"),
        "--contention-marker",
        str(tmp_path / "marker"),
        "--parent-guard-pid",
        "123",
    ]
    with pytest.raises(SystemExit):
        module.parse_args([*common, "--guard-poll-seconds", "3.01"])
    assert module.parse_args(common).guard_poll_seconds == 1.0


def test_preflight_returns_before_guard_check_or_gpu_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    model = tmp_path / "model"
    source.mkdir()
    target.mkdir()
    model.mkdir()
    for index in range(384):
        write_cache(source / f"sample-{index:03d}.safetensors", index=index, role="source")
        write_cache(target / f"sample-{index:03d}.safetensors", index=index, role="target")
    baseline = tmp_path / "baseline.json"
    write_baseline(baseline)
    (model / "config.json").write_text("{}\n")

    real_import = builtins.__import__

    def reject_gpu_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"torch", "transformers", "safetensors", "router"}:
            raise AssertionError(
                f"GPU runtime import attempted during preflight: {name}"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_gpu_import)
    args = module.parse_args(
        [
            "--source-root",
            str(source),
            "--target-root",
            str(target),
            "--baseline-path",
            str(baseline),
            "--model-path",
            str(model),
            "--output-root",
            str(tmp_path / "out"),
            "--checkpoint-root",
            str(tmp_path / "checkpoints"),
            "--contention-marker",
            str(tmp_path / "marker"),
            "--parent-guard-pid",
            "99999999",
            "--preflight-only",
        ]
    )
    module.run(args)
    assert (tmp_path / "checkpoints" / "input-manifest.json").is_file()
    config = json.loads(
        (tmp_path / "checkpoints" / "campaign-config.json").read_text()
    )
    assert config["contention_marker"] == str((tmp_path / "marker").resolve())
    assert config["output_root"] == str((tmp_path / "out").resolve())
    assert config["guard_poll_seconds"] == 1.0
