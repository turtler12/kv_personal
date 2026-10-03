"""Build the immutable H100 Phi-to-Granite pure-KL unique-coverage bundle."""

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
SOURCE = RESULTS / "phi-granite-natural-pilot-v1" / "retry-v3"
PRIOR = RESULTS / "phi-granite-pure-kl-generalization-v1"
FIT = RESULTS / "phi-granite-training-fit-continuation-v1"
RUNTIME = PRIOR / "upload-v1"
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-coverage-v1-preflight-retry-v2"
)
REUSED = {
    name: RUNTIME / name
    for name in (
        "base_driver.py", "transfer_runtime.py", "continuation_scoring.py",
        "transfer_controls.py", "roster_runtime.py", "resource_guard.py",
        "mesh_adapter.py", "mesh_architectures.py", "mesh_rendering.py",
    )
}


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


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
        "narrow-prefix-reference-v1.json",
    ]
    for name in local:
        shutil.copyfile(ROOT / name, stage / name)
    for name, source in REUSED.items():
        shutil.copyfile(source, stage / name)
    extras = {
        "roster-manifest-v1.json": RUNTIME / "roster-manifest-v1.json",
        "training-acceptance-v1.json": SOURCE / "training-completion-independent-acceptance-v1.json",
        "prior-generalization-acceptance-v1.json": PRIOR / "completion-independent-acceptance-v1.json",
        "fit-independent-acceptance-v1.json": FIT / "completion-independent-acceptance-v1.json",
        "narrow-adapter-manifest.json": PRIOR / "retrieved-v1/h100/run-v1/recipient/training/pure_kl/adapter-after.json",
    }
    for name, source in extras.items():
        shutil.copyfile(source, stage / name)
    code = {
        key: binding(stage / name, REMOTE / "code-v1" / name)
        for key, name in pilot_driver.CODE_FILES.items()
    }
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    full_capture_index = json.loads(
        (SOURCE / "retrieved-v1/h100/run-v1/source/captures.json").read_text()
    )
    first_ids = payload["capture_reuse_ids"]
    if payload["training_ids"][:128] != first_ids:
        raise ValueError("original TRAIN prefix changed")
    training_capture_index = {case_id: full_capture_index[case_id] for case_id in first_ids}
    if len(training_capture_index) != 128 or set(training_capture_index) != set(first_ids):
        raise ValueError("reused TRAIN capture inventory changed")
    (stage / "training-captures.json").write_text(
        json.dumps(training_capture_index, indent=2, sort_keys=True) + "\n"
    )
    old = json.loads((SOURCE / "protocol-h100-v3.json").read_text())
    start = json.loads(
        (
            SOURCE / "retrieved-v1/h100/run-v1/recipient/training/step-00128.json"
        ).read_text()
    )
    if (
        start.get("sha256") != pilot_driver.START_SHA
        or start.get("bytes") != pilot_driver.START_BYTES
    ):
        raise ValueError("starting scale endpoint changed")
    narrow = json.loads((PRIOR / "retrieved-v1/h100/run-v1/recipient/training/pure_kl/step-02048.json").read_text())
    if narrow.get("sha256") != pilot_driver.NARROW_SHA or narrow.get("bytes") != pilot_driver.NARROW_BYTES:
        raise ValueError("narrow endpoint changed")
    gates = {
        "minimum_mean_kl_gain": 0.10,
        "minimum_paired_kl_improvements": 20,
        "maximum_mean_nll_degradation": 0.05,
        "maximum_large_nll_degradations": 8,
        "large_nll_degradation_threshold": 0.10,
        "minimum_cases_beating_all_controls": 20,
        "required_native_parity_passes": 32,
    }
    protocol = {
        "schema": pilot_driver.SCHEMA,
        "worker_id": "h100",
        "seed": 2026100111,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "scored_tokens": 64,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["starting_checkpoint", "narrow_endpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "phi3",
        "target_alias": "granite",
        "source_load_dtype": "float16",
        "target_load_dtype": "bfloat16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS,
        "updates_per_arm": 2048,
        "checkpoint_steps": [128, 2048],
        "endpoint_step": 2048,
        "timeout_seconds": 12000,
        "stage_timeout_seconds": {"source": 4500, "training": 3900, "evaluation": 1800},
        "operator_timeout_seconds": 12060,
        "source_capture_storage_budget": {"minimum_free_bytes": 1 << 40, "checkpoint_output_allowance_bytes": 4 << 30, "bytes_per_source_element": 4, "publication_overhead_per_capture_bytes": 2 << 20, "fixed_metadata_allowance_bytes": 64 << 20, "disk_reserve_bytes": 30 << 30},
        "source_capture_timing_basis": {"observed_cases": 64, "observed_intercase_intervals": 63, "observed_elapsed_seconds": 45.8853, "new_cases": 1984, "linearly_scaled_seconds": 1445.022780952381, "source_stage_timeout_seconds": 4500, "descriptive_only": True},
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "training_schedule_sha256": pilot_driver.canonical(
            pilot_driver.training_schedule(payload)
        ),
        "evaluation_case_ids_sha256": pilot_driver.canonical(payload["validation_ids"]),
        "generalization_gates": gates,
        "absolute_references": {
            "maximum_mean_native_kl": 0.02,
            "maximum_mean_mapped_nll_delta": 0.02,
        },
        "interpretation": {
            "heldout_generalization": True,
            "controls_required": True,
            "winner_selected": False,
        },
        "parity": old["parity"],
        "cuda": old["cuda"],
        "lock": old["lock"],
        "runtime_versions": old["runtime_versions"],
        "code": code,
        "output_root": str(REMOTE / "attempt-v1/h100"),
        "manifest": binding(
            stage / "roster-manifest-v1.json",
            REMOTE / "code-v1/roster-manifest-v1.json",
        ),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "plan_data_readiness": binding(
            stage / "plan-data-readiness-v1.json",
            REMOTE / "code-v1/plan-data-readiness-v1.json",
        ),
        "training_capture_index": binding(
            stage / "training-captures.json",
            REMOTE / "code-v1/training-captures.json",
        ),
        "source_training_acceptance": binding(
            stage / "training-acceptance-v1.json",
            REMOTE / "code-v1/training-acceptance-v1.json",
        ),
        "prior_generalization_acceptance": binding(
            stage / "prior-generalization-acceptance-v1.json",
            REMOTE / "code-v1/prior-generalization-acceptance-v1.json",
        ),
        "fit_independent_acceptance": binding(stage / "fit-independent-acceptance-v1.json", REMOTE / "code-v1/fit-independent-acceptance-v1.json"),
        "narrow_adapter_manifest": binding(stage / "narrow-adapter-manifest.json", REMOTE / "code-v1/narrow-adapter-manifest.json"),
        "narrow_prefix_reference": binding(stage / "narrow-prefix-reference-v1.json", REMOTE / "code-v1/narrow-prefix-reference-v1.json"),
        "reuse_inventory": binding(
            stage / "reuse-inventory-v1.json",
            REMOTE / "code-v1/reuse-inventory-v1.json",
        ),
        "starting_checkpoint": start,
        "narrow_checkpoint": narrow,
        "training_authorized": True,
        "evaluation_before_endpoints_frozen": False,
        "training_only": False,
        "generalization_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    pp = stage / "protocol-h100-v1.json"
    pp.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(pp, ROOT / pp.name)
    inventory = [
        binding(path, REMOTE / "code-v1" / path.name)
        for path in sorted(stage.iterdir())
    ]
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "phi-granite-pure-kl-coverage-bundle/v1",
                "files": inventory,
                "training_captures_reused": 128,
                "training_captures_new": 1920,
                "dev_captures_new": 64,
                "source_captures_total": 2112,
                "quality_certified": False,
                "promotion_allowed": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(
        json.dumps(
            {
                "protocol": binding(pp, REMOTE / "code-v1/protocol-h100-v1.json"),
                "archive": binding(
                    ROOT / "code-config-data-v1.tar.gz",
                    REMOTE / "code-config-data-v1.tar.gz",
                ),
                "files": len(inventory),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
