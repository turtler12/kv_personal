"""Build the immutable H100 pure-KL continuation bundle."""
from __future__ import annotations
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
import objective_switch
import pilot_driver

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
FIT = RESULTS / "phi-granite-training-fit-diagnostic-v1/retry-v2"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1")
REUSED = ("base_driver.py", "transfer_runtime.py", "continuation_scoring.py",
          "transfer_controls.py", "prepare_data.py", "roster_runtime.py",
          "resource_guard.py", "mesh_adapter.py", "mesh_architectures.py",
          "mesh_rendering.py")
LOCAL = ("pilot_driver.py", "train_core.py", "objective_switch.py",
         "compare_continuation.py", "cases-v1.json", "PLAN.md")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in LOCAL:
        shutil.copyfile(ROOT / name, stage / name)
    for name in REUSED:
        shutil.copyfile(ROOT / name, stage / name)
    extras = {
        "roster-manifest-v1.json": FIT / "upload-v1/roster-manifest-v1.json",
        "source-captures.json": ROOT / "source-captures.json",
        "source-fit-protocol-v1.json": FIT / "protocol-h100-v1.json",
        "source-completion-observations-v1.json": FIT / "completion-observations-v1.json",
        "source-independent-acceptance-v1.json": FIT / "completion-independent-acceptance-v1.json",
        "source-comparison-v1.json": FIT / "comparison-v1.json",
    }
    for name, source in extras.items():
        shutil.copyfile(source, stage / name)
    code = {key: binding(stage / name, REMOTE / "code-v1" / name)
            for key, name in pilot_driver.CODE_FILES.items()}
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    old = json.loads((FIT / "protocol-h100-v1.json").read_text())
    start = json.loads((FIT / "retrieved-v1/h100/run-v1/recipient/training/pure_kl/step-00512.json").read_text())
    if start != {"path": "/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-diagnostic-v1/attempt-v2/h100/run-v1/recipient/training/pure_kl/step-00512.pt",
                  "bytes": pilot_driver.START_BYTES, "sha256": pilot_driver.START_SHA}:
        raise ValueError("start binding changed")
    schedule = pilot_driver.training_schedule(payload)
    protocol = {
        "schema": pilot_driver.SCHEMA, "worker_id": "h100", "seed": 2026100108,
        "case_count": 16, "train_cases": 16, "dev_cases": 0, "scored_tokens": 64,
        "training_arms": ["pure_kl"], "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["starting_checkpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "phi3", "target_alias": "granite",
        "source_load_dtype": "float16", "target_load_dtype": "bfloat16",
        "target_execution_dtype": "float32", "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS, "updates_per_arm": 1536,
        "checkpoint_steps": [512, 2048], "endpoint_step": 2048,
        "timeout_seconds": 4200, "stage_timeout_seconds": {"training": 3000, "evaluation": 900},
        "operator_timeout_seconds": 4260,
        "optimizer": {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                      "weight_decay": .01, "foreach": False, "clip_norm": 1.0},
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "training_schedule_sha256": pilot_driver.canonical(schedule),
        "evaluation_case_ids_sha256": pilot_driver.canonical(payload["case_ids"]),
        "fit_criterion_per_bucket": {"maximum_mean_native_kl": .02},
        "interpretation": {"baseline_must_fail_same_bucket": True,
                           "controls_descriptive_only": True, "winner_selected": False},
        "parity": old["parity"], "cuda": old["cuda"], "lock": old["lock"],
        "runtime_versions": old["runtime_versions"], "code": code,
        "output_root": str(REMOTE / "attempt-v1/h100"),
        "manifest": binding(stage / "roster-manifest-v1.json", REMOTE / "code-v1/roster-manifest-v1.json"),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "source_fit_protocol": binding(stage / "source-fit-protocol-v1.json", REMOTE / "code-v1/source-fit-protocol-v1.json"),
        "source_capture_index": binding(stage / "source-captures.json", Path("/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-diagnostic-v1/attempt-v2/h100/run-v1/source/captures.json")),
        "source_completion_observations": binding(stage / "source-completion-observations-v1.json", REMOTE / "code-v1/source-completion-observations-v1.json"),
        "source_independent_acceptance": binding(stage / "source-independent-acceptance-v1.json", REMOTE / "code-v1/source-independent-acceptance-v1.json"),
        "source_comparison": binding(stage / "source-comparison-v1.json", REMOTE / "code-v1/source-comparison-v1.json"),
        "starting_checkpoint": start, "training_authorized": True,
        "evaluation_before_endpoints_frozen": False, "training_only": True,
        "fit_diagnostic_only": True, "qualification_allowed": False,
        "quality_certified": False, "route_qualified": False, "promotion_allowed": False,
    }
    protocol_path = stage / "protocol-h100-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    inventory = [binding(path, REMOTE / "code-v1" / path.name) for path in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(json.dumps({
        "schema": "phi-granite-training-fit-continuation-bundle/v1", "files": inventory,
        "source_captures_reused": 16, "no_model_or_cache_tensor_upload": True,
        "quality_certified": False, "promotion_allowed": False}, indent=2, sort_keys=True) + "\n")
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"protocol": binding(protocol_path, REMOTE / "code-v1/protocol-h100-v1.json"),
                      "archive": binding(ROOT / "code-config-data-v1.tar.gz", REMOTE / "code-config-data-v1.tar.gz"),
                      "files": len(inventory)}, indent=2))

if __name__ == "__main__":
    main()
