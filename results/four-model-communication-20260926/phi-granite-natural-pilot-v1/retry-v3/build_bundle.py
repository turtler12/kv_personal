"""Build the conditional retry bundle after the CUDA ridge repair is accepted."""

from __future__ import annotations

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import sys
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
RESULTS = STUDY.parent
REPAIR = STUDY / "repair-v3"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1")
REMOTE_CODE = REMOTE / "retry-v3/code-v1"

sys.path.insert(0, str(STUDY))
spec = importlib.util.spec_from_file_location(
    "retry_v2_driver", ROOT / "pilot_driver.py"
)
assert spec is not None and spec.loader is not None
pilot_driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot_driver)
fresh_adapter_init = __import__("fresh_adapter_init")
resource_guard = __import__("resource_guard")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def repair_prerequisites() -> dict[str, Path]:
    files = {
        "repair_validation": REPAIR / "retrieved-v1/run-v1/all-layer-validation.json",
        "repair_independent_acceptance": REPAIR
        / "repair-independent-acceptance-v1.json",
        "repair_design_review": REPAIR / "REPAIR-PROPOSAL.md",
        "failed_v1_protocol": STUDY / "protocol-h100-v1.json",
        "memory_lifetime_probe_acceptance": ROOT
        / "memory-lifetime-probe-outcome-acceptance-v1.json",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise ValueError(f"retry remains blocked on repair acceptance: {missing}")
    validation = _json(files["repair_validation"])
    acceptance = _json(files["repair_independent_acceptance"])
    memory_acceptance = _json(files["memory_lifetime_probe_acceptance"])
    if (
        validation.get("schema") != "phi-granite-cuda-fp64-ridge-validation/v1"
        or validation.get("layer_count") != 40
        or validation.get("all_backward_errors_at_most_1e-10") is not True
        or validation.get("all_regularized_training_objectives_no_worse_than_zero")
        is not True
        or validation.get("all_postcast_coefficients_and_reports_finite") is not True
        or acceptance.get("schema")
        != "phi-granite-cuda-ridge-independent-acceptance/v1"
        or acceptance.get("verdict") != "PASS_ALL_40_LAYER_NUMERICAL_VALIDATION"
        or acceptance.get("quality_certified") is not False
        or acceptance.get("promotion_allowed") is not False
        or digest(files["memory_lifetime_probe_acceptance"])
        != pilot_driver.MEMORY_PROBE_ACCEPTANCE_SHA256
        or memory_acceptance.get("schema")
        != "phi-granite-memory-lifetime-probe-independent-outcome/v1"
        or memory_acceptance.get("verdict")
        != "ACCEPT_LIFETIME_BARRIER_FOR_PRODUCTION_RETRY"
        or memory_acceptance.get("checks", {}).get("updates_completed") != 16
        or memory_acceptance.get("checks", {}).get(
            "first_15_all_five_field_max_absolute_delta"
        )
        != 0.0
        or memory_acceptance.get("checks", {}).get("strict_zero_cleanup") is not True
    ):
        raise ValueError("repair all-layer validation or independent acceptance failed")
    return files


def source_files() -> dict[str, Path]:
    values = {key: STUDY / name for key, name in pilot_driver.CODE_FILES.items()}
    values["driver"] = ROOT / "pilot_driver.py"
    values["training"] = ROOT / "train_core.py"
    values["cuda_ridge"] = REPAIR / "cuda_fp64_ridge.py"
    if any(not path.is_file() for path in values.values()):
        raise ValueError("retry source closure is incomplete")
    if digest(values["cuda_ridge"]) != pilot_driver.REPAIR_CODE_SHA256:
        raise ValueError("reviewed CUDA ridge implementation changed")
    return values


def make_protocol(stage: Path, prerequisites: dict[str, Path]) -> dict[str, Any]:
    prior = _json(RESULTS / "native-relative-transfer-v1/protocol-h100-v1.json")
    return {
        "schema": pilot_driver.SCHEMA,
        "worker_id": "h100",
        "source_alias": "phi3",
        "target_alias": "granite",
        "seed": 2026100103,
        "train_cases": 128,
        "validation_cases": 32,
        "case_count": 160,
        "updates": 128,
        "scored_tokens": 64,
        "timeout_seconds": 3600,
        "stage_timeout_seconds": {
            "source": 900,
            "initialization_scratch": 1200,
            "recipient": 1200,
        },
        "checkpoint_load_dtype": "float16",
        "source_execution_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "objective": {
            "ce": 1.0,
            "kl_native_to_mapped": 1.0,
            "normalized_prefix_cache_mse": 0.02,
        },
        "dimensions": dict(fresh_adapter_init.DIMENSIONS),
        "initialization": {
            "cases": 16,
            "seed": 2026100103,
            "ridge": 0.01,
            "maximum_tokens": 16384,
        },
        "memory_preflight": {
            "scratch_updates": 1,
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
            "rebuild_after": True,
        },
        "post_update_lifetime_barrier": {
            "sequence": pilot_driver.POST_UPDATE_LIFETIME_BARRIER,
            "every_updates": 1,
            "validated_updates": 16,
            "acceptance_sha256": pilot_driver.MEMORY_PROBE_ACCEPTANCE_SHA256,
        },
        "initializer_backend": pilot_driver.INITIALIZER_BACKEND,
        "repair_guards": {
            "layers": 40,
            "rows_per_layer": 7715,
            "maximum_backward_error": 1e-10,
            "regularized_objective_no_worse_than_zero": True,
            "postcast_finite": True,
        },
        "checkpoint_steps": [0, 128],
        "sole_evaluation_step": 128,
        "comparison_baselines": ["initializer"],
        "arms": prior["arms"],
        "parity": prior["parity"],
        "validation_gates_per_bucket": {
            "minimum_mean_nll_gap_improvement": 0.1,
            "minimum_mean_teacher_kl_improvement": 0.1,
            "minimum_joint_improved_cases": 10,
            "source_control_mean_nll_and_kl_strict_advantage": True,
            "minimum_cases_beating_all_controls": 10,
        },
        "absolute_diagnostic_gates_per_bucket": {
            "maximum_nll_gap": 0.02,
            "maximum_teacher_kl": 0.02,
        },
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            **resource_guard.LIMITS,
        },
        "lock": prior["lock"],
        "runtime_versions": dict(resource_guard.VERSIONS),
        "output_root": str(REMOTE / "attempt-v3/h100"),
        "code": {
            key: binding(stage / name, REMOTE_CODE / name)
            for key, name in pilot_driver.CODE_FILES.items()
        },
        "comparator": binding(
            stage / "compare_pilot.py", REMOTE_CODE / "compare_pilot.py"
        ),
        "manifest": binding(
            stage / "roster-manifest-v1.json", REMOTE_CODE / "roster-manifest-v1.json"
        ),
        "data": binding(stage / "cases-v1.json", REMOTE_CODE / "cases-v1.json"),
        "plan": binding(
            stage / "INDEPENDENT-PILOT-DESIGN.md",
            REMOTE_CODE / "INDEPENDENT-PILOT-DESIGN.md",
        ),
        **{
            key: binding(stage / path.name, REMOTE_CODE / path.name)
            for key, path in prerequisites.items()
        },
        "training_authorized": True,
        "quality_certified": False,
        "promotion_allowed": False,
    }


def main() -> None:
    prerequisites = repair_prerequisites()
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for key, source in source_files().items():
        shutil.copyfile(source, stage / pilot_driver.CODE_FILES[key])
    shutil.copyfile(ROOT / "compare_pilot.py", stage / "compare_pilot.py")
    for name in (
        "cases-v1.json",
        "roster-manifest-v1.json",
        "INDEPENDENT-PILOT-DESIGN.md",
        "DATA.md",
    ):
        shutil.copyfile(STUDY / name, stage / name)
    for path in prerequisites.values():
        shutil.copyfile(path, stage / path.name)
    protocol = make_protocol(stage, prerequisites)
    protocol_path = stage / "protocol-h100-v3.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    files = [binding(path, REMOTE_CODE / path.name) for path in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v3.json").write_text(
        json.dumps(
            {
                "scope": "conditional retry code/config/public text and accepted repair evidence",
                "no_model_or_cache_tensor_upload": True,
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    archive_path = ROOT / "code-config-data-v3.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(
        json.dumps(
            {
                "archive": binding(archive_path, REMOTE / archive_path.name),
                "files": len(files),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
