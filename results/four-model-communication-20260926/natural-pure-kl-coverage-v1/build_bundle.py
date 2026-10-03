"""Build the immutable GH200 pure-KL broad-coverage bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

import objective_switch
import pilot_driver


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
SCALE = RESULTS / "natural-scale-pilot-v1"
GENERALIZATION = RESULTS / "natural-pure-kl-generalization-v1"
DURATION = RESULTS / "natural-pure-kl-duration-v1"
RUNTIME = DURATION / "upload-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2")
REUSED = {
    name: RUNTIME / name
    for name in (
        "base_driver.py",
        "transfer_runtime.py",
        "continuation_scoring.py",
        "transfer_controls.py",
        "roster_runtime.py",
        "resource_guard.py",
        "mesh_adapter.py",
        "mesh_architectures.py",
        "mesh_rendering.py",
        "transfer_launch.py",
        "prepare_base.py",
    )
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    return {
        "path": str(remote),
        "bytes": local.stat().st_size,
        "sha256": digest(local),
    }


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    local = [
        "pilot_driver.py",
        "train_core.py",
        "objective_switch.py",
        "prepare_data.py",
        "compare_generalization.py",
        "cases-v1.json",
        "PLAN.md",
        "plan-data-readiness-v1.json",
        "reuse-inventory-v1.json",
        "duration-prefix-reference-v1.json",
    ]
    for name in local:
        shutil.copyfile(ROOT / name, stage / name)
    for name, source in REUSED.items():
        shutil.copyfile(source, stage / name)
    extras = {
        "roster-manifest-v1.json": RUNTIME / "roster-manifest-v1.json",
        "scale-independent-acceptance-v1.json": SCALE / "completion-independent-acceptance-v1.json",
        "prior-generalization-acceptance-v1.json": GENERALIZATION / "completion-independent-acceptance-v1.json",
        "prior-duration-acceptance-v1.json": DURATION / "completion-independent-acceptance-v1.json",
        "duration-adapter-manifest.json": DURATION / "retrieved-v1/gh200/run-v1/recipient/training/pure_kl/adapter-after.json",
    }
    for name, source in extras.items():
        shutil.copyfile(source, stage / name)
    code = {
        key: binding(stage / name, REMOTE / "code-v1" / name)
        for key, name in pilot_driver.CODE_FILES.items()
    }
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    full_capture_index = json.loads(
        (SCALE / "retrieved-v1/gh200/run-v1/source/captures.json").read_text()
    )
    reuse_ids = payload["capture_reuse_ids"]
    training_capture_index = {
        case_id: full_capture_index[case_id] for case_id in reuse_ids
    }
    if (
        len(training_capture_index) != 2048
        or set(training_capture_index) != set(reuse_ids)
    ):
        raise ValueError("reused TRAIN capture inventory changed")
    (stage / "training-captures.json").write_text(
        json.dumps(training_capture_index, indent=2, sort_keys=True) + "\n"
    )
    old = json.loads((DURATION / "protocol-gh200-v1.json").read_text())
    start = json.loads(
        (SCALE / "retrieved-v1/gh200/run-v1/recipient/training/step-02048.json").read_text()
    )
    duration = json.loads(
        (DURATION / "retrieved-v1/gh200/run-v1/recipient/training/pure_kl/endpoint-08192.json").read_text()
    )
    if start != {
        "path": start["path"], "bytes": pilot_driver.START_BYTES, "sha256": pilot_driver.START_SHA
    }:
        raise ValueError("starting scale endpoint changed")
    if duration != {
        "path": duration["path"], "bytes": pilot_driver.DURATION_BYTES, "sha256": pilot_driver.DURATION_SHA
    }:
        raise ValueError("duration endpoint changed")
    protocol = {
        "schema": pilot_driver.SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100112,
        "case_count": 8256,
        "train_cases": 8192,
        "dev_cases": 64,
        "scored_tokens": 64,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["starting_checkpoint", "duration_endpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "qwen3",
        "target_alias": "phi3",
        "source_load_dtype": "float16",
        "target_load_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS,
        "updates_per_arm": 8192,
        "checkpoint_steps": [2048, 8192],
        "endpoint_step": 8192,
        "timeout_seconds": 15600,
        "operator_timeout_seconds": 15660,
        "stage_timeout_seconds": {"source": 4500, "training": 7800, "evaluation": 1800},
        "source_capture_storage_budget": {
            "minimum_free_bytes": 1 << 40,
            "checkpoint_output_allowance_bytes": 4 << 30,
            "bytes_per_source_element": 4,
            "publication_overhead_per_capture_bytes": 2 << 20,
            "fixed_metadata_allowance_bytes": 64 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        "source_capture_timing_basis": {
            "observed_cases": 6208,
            "estimated_seconds": 1465.0,
            "source_stage_timeout_seconds": 4500,
            "descriptive_only": True,
        },
        "optimizer": {
            "name": "AdamW", "lr": 1e-5, "eps": 1e-6,
            "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0,
        },
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "training_schedule_sha256": pilot_driver.canonical(
            pilot_driver.training_schedule(payload)
        ),
        "evaluation_case_ids_sha256": pilot_driver.canonical(payload["validation_ids"]),
        "generalization_gates": old["generalization_gates"],
        "absolute_references": old["absolute_references"],
        "interpretation": old["interpretation"],
        "parity": old["parity"],
        "cuda": old["cuda"],
        "lock": old["lock"],
        "runtime_versions": old["runtime_versions"],
        "code": code,
        "output_root": str(REMOTE / "attempt-v1/gh200"),
        "manifest": binding(stage / "roster-manifest-v1.json", REMOTE / "code-v1/roster-manifest-v1.json"),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "plan_data_readiness": binding(stage / "plan-data-readiness-v1.json", REMOTE / "code-v1/plan-data-readiness-v1.json"),
        "training_capture_index": binding(stage / "training-captures.json", REMOTE / "code-v1/training-captures.json"),
        "scale_independent_acceptance": binding(stage / "scale-independent-acceptance-v1.json", REMOTE / "code-v1/scale-independent-acceptance-v1.json"),
        "prior_generalization_acceptance": binding(stage / "prior-generalization-acceptance-v1.json", REMOTE / "code-v1/prior-generalization-acceptance-v1.json"),
        "prior_duration_acceptance": binding(stage / "prior-duration-acceptance-v1.json", REMOTE / "code-v1/prior-duration-acceptance-v1.json"),
        "duration_checkpoint": duration,
        "duration_adapter_manifest": binding(stage / "duration-adapter-manifest.json", REMOTE / "code-v1/duration-adapter-manifest.json"),
        "duration_prefix_reference": binding(stage / "duration-prefix-reference-v1.json", REMOTE / "code-v1/duration-prefix-reference-v1.json"),
        "reuse_inventory": binding(stage / "reuse-inventory-v1.json", REMOTE / "code-v1/reuse-inventory-v1.json"),
        "starting_checkpoint": start,
        "training_authorized": True,
        "evaluation_before_endpoints_frozen": False,
        "training_only": False,
        "generalization_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    pp = stage / "protocol-gh200-v1.json"
    pp.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(pp, ROOT / pp.name)
    inventory = [
        binding(path, REMOTE / "code-v1" / path.name)
        for path in sorted(stage.iterdir())
    ]
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "natural-pure-kl-coverage-bundle/v1",
                "files": inventory,
                "training_captures_reused": 2048,
                "training_captures_new": 6144,
                "dev_captures_new": 64,
                "source_captures_new": 6208,
                "source_captures_total": 8256,
                "training_updates": 8192,
                "training_epochs": 1,
                "quality_certified": False,
                "promotion_allowed": False,
            },
            indent=2,
            sort_keys=True,
        ) + "\n"
    )
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({
        "protocol": binding(pp, REMOTE / "code-v1/protocol-gh200-v1.json"),
        "archive": binding(ROOT / "code-config-data-v1.tar.gz", REMOTE / "code-config-data-v1.tar.gz"),
        "files": len(inventory),
    }, indent=2))


if __name__ == "__main__":
    main()
