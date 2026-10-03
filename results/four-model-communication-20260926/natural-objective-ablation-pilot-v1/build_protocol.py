"""Build the local code/data bundle and prospective GH200 ablation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import pilot_driver


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
SCALE = RESULTS / "natural-scale-pilot-v1"
AUDIT = RESULTS / "natural-objective-gradient-audit-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1")
REUSED = {
    "transfer_launch.py": SCALE / "transfer_launch.py",
    "base_driver.py": SCALE / "base_driver.py",
    "transfer_runtime.py": SCALE / "transfer_runtime.py",
    "continuation_scoring.py": SCALE / "continuation_scoring.py",
    "transfer_controls.py": SCALE / "transfer_controls.py",
    "roster_runtime.py": SCALE / "roster_runtime.py",
    "resource_guard.py": SCALE / "resource_guard.py",
    "mesh_adapter.py": SCALE / "mesh_adapter.py",
    "mesh_architectures.py": SCALE / "mesh_architectures.py",
    "mesh_rendering.py": SCALE / "mesh_rendering.py",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    local_files = ["pilot_driver.py", "train_core.py", "objective_switch.py", "prepare_data.py",
                   "cases-v1.json", "provenance-v1.json", "PLAN.md"]
    for name in local_files:
        shutil.copyfile(ROOT / name, stage / name)
    for name, source in REUSED.items():
        shutil.copyfile(source, stage / name)
    shutil.copyfile(SCALE / "roster-manifest-v1.json", stage / "roster-manifest-v1.json")
    shutil.copyfile(AUDIT / "comparison-v2.json", stage / "gradient-audit-comparison-v2.json")
    shutil.copyfile(AUDIT / "completion-independent-acceptance-v1.json",
                    stage / "gradient-audit-independent-acceptance-v1.json")
    code = {key: binding(stage / name, REMOTE / "code-v1" / name)
            for key, name in pilot_driver.CODE_FILES.items()}
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    training = [case for case in payload["cases"] if case["study_split"] == "training"]
    validation = [case for case in payload["cases"] if case["study_split"] == "validation"]
    schedule = [{"step": index + 1, "block": index // 128 + 1, "case_id": case["id"]}
                for index, case in enumerate(training)]
    old = json.loads((SCALE / "protocol-gh200-v1.json").read_text())
    starting = json.loads((SCALE / "retrieved-v1/gh200/run-v1/recipient/training/step-02048.json").read_text())
    if (starting.get("sha256") != pilot_driver.START_SHA
            or starting.get("bytes") != pilot_driver.START_BYTES):
        raise ValueError("starting endpoint binding changed")
    protocol = {
        "schema": pilot_driver.SCHEMA, "worker_id": "gh200", "seed": 2026100105,
        "case_count": 576, "train_cases": 512, "dev_cases": 64, "scored_tokens": 64,
        "training_arms": list(pilot_driver.ARMS),
        "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["unchanged_objective", "starting_checkpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "qwen3", "target_alias": "phi3",
        "source_load_dtype": "float16", "target_load_dtype": "float16",
        "target_execution_dtype": "float32", "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS,
        "updates_per_arm": 512, "checkpoint_steps": [512],
        "endpoint_step": 512,
        "timeout_seconds": 3600,
        "stage_timeout_seconds": {"source": 600, "training": 1800, "evaluation": 1200},
        "optimizer": {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                      "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0},
        "objectives": {label: __import__("objective_switch").specification(label)
                       for label in pilot_driver.ARMS},
        "training_schedule_sha256": pilot_driver.canonical(schedule),
        "dev_case_ids_sha256": pilot_driver.canonical([case["id"] for case in validation]),
        "relative_gates_per_bucket": {
            "minimum_mean_nll_gap_improvement_over_unchanged": 0.1,
            "minimum_mean_teacher_kl_improvement_over_unchanged": 0.1,
            "minimum_joint_improved_cases_over_unchanged": 20,
            "source_control_mean_nll_and_kl_strict_advantage": True,
            "minimum_cases_beating_all_controls": 20,
            "no_worse_mean_nll_and_kl_than_starting_checkpoint": True,
        },
        "absolute_diagnostic_gates_per_bucket": {
            "maximum_nll_gap": 0.02, "maximum_teacher_kl": 0.02},
        "classification_pass": "KL_CACHE_OBJECTIVE_ABLATION_SUPPORTED",
        "classification_fail": "KL_CACHE_OBJECTIVE_ABLATION_NOT_SUPPORTED",
        "parity": old["parity"], "cuda": old["cuda"], "lock": old["lock"],
        "runtime_versions": old["runtime_versions"], "code": code,
        "output_root": str(REMOTE / "attempt-v1" / "gh200"),
        "manifest": binding(stage / "roster-manifest-v1.json",
                            REMOTE / "code-v1/roster-manifest-v1.json"),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "audit_comparison": binding(stage / "gradient-audit-comparison-v2.json",
                                    REMOTE / "code-v1/gradient-audit-comparison-v2.json"),
        "audit_independent_acceptance": binding(
            stage / "gradient-audit-independent-acceptance-v1.json",
            REMOTE / "code-v1/gradient-audit-independent-acceptance-v1.json"),
        "starting_checkpoint": starting,
        "training_authorized": True, "dev_before_endpoints_frozen": False,
        "quality_certified": False, "promotion_allowed": False,
    }
    (stage / "protocol-gh200-v1.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(stage / "protocol-gh200-v1.json", ROOT / "protocol-gh200-v1.json")
    inventory = [binding(path, REMOTE / "code-v1" / path.name)
                 for path in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(json.dumps({
        "scope": "code/config/public frozen TRAIN+DEV text and accepted audit comparison",
        "no_model_or_cache_tensor_upload": True, "files": inventory,
        "quality_certified": False, "promotion_allowed": False,
    }, indent=2, sort_keys=True) + "\n")
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)


if __name__ == "__main__":
    main()
