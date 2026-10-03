"""Build the immutable GH200 pure-KL duration bundle."""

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
SCALE = RESULTS / "natural-scale-pilot-v1"
ABLATION = RESULTS / "natural-objective-ablation-pilot-v1"
AUDIT = RESULTS / "natural-objective-gradient-audit-v1"
GENERALIZATION = RESULTS / "natural-pure-kl-generalization-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1")
REUSED = {
    "transfer_launch.py": SCALE / "transfer_launch.py",
    "base_driver.py": ABLATION / "descriptive-evaluation-v1/descriptive_base.py",
    "transfer_runtime.py": SCALE / "transfer_runtime.py",
    "continuation_scoring.py": SCALE / "continuation_scoring.py",
    "transfer_controls.py": SCALE / "transfer_controls.py",
    "roster_runtime.py": SCALE / "roster_runtime.py",
    "resource_guard.py": SCALE / "resource_guard.py",
    "mesh_adapter.py": SCALE / "mesh_adapter.py",
    "mesh_architectures.py": SCALE / "mesh_architectures.py",
    "mesh_rendering.py": SCALE / "mesh_rendering.py",
    "prepare_base.py": GENERALIZATION / "prepare_base.py",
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
        "data-readiness-v1.json",
        "cases-v1.json",
        "PLAN.md",
    ]
    for name in local:
        shutil.copyfile(ROOT / name, stage / name)
    for name, source in REUSED.items():
        shutil.copyfile(source, stage / name)
    extras = {
        "roster-manifest-v1.json": SCALE / "roster-manifest-v1.json",
        "gradient-audit-comparison-v2.json": AUDIT / "comparison-v2.json",
        "gradient-audit-independent-acceptance-v1.json": AUDIT
        / "completion-independent-acceptance-v1.json",
        "scale-independent-acceptance-v1.json": SCALE
        / "completion-independent-acceptance-v1.json",
        "prior-generalization-acceptance-v1.json": GENERALIZATION
        / "completion-independent-acceptance-v1.json",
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
    training_capture_index = {
        case_id: full_capture_index[case_id] for case_id in payload["training_ids"]
    }
    if len(training_capture_index) != 2048:
        raise ValueError("reused TRAIN capture inventory changed")
    (stage / "training-captures.json").write_text(
        json.dumps(training_capture_index, indent=2, sort_keys=True) + "\n"
    )
    old = json.loads((SCALE / "protocol-gh200-v1.json").read_text())
    start = json.loads(
        (
            SCALE / "retrieved-v1/gh200/run-v1/recipient/training/step-02048.json"
        ).read_text()
    )
    if (
        start.get("sha256") != pilot_driver.START_SHA
        or start.get("bytes") != pilot_driver.START_BYTES
    ):
        raise ValueError("starting scale endpoint changed")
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
        "worker_id": "gh200",
        "seed": 2026100112,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "scored_tokens": 64,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["starting_checkpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "qwen3",
        "target_alias": "phi3",
        "source_load_dtype": "float16",
        "target_load_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS,
        "updates_per_arm": 8192,
        "checkpoint_steps": [0, 8192],
        "endpoint_step": 8192,
        "timeout_seconds": 10800,
        "stage_timeout_seconds": {"source": 900, "training": 7800, "evaluation": 1200},
        "operator_timeout_seconds": 10860,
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
        "output_root": str(REMOTE / "attempt-v1/gh200"),
        "manifest": binding(
            stage / "roster-manifest-v1.json",
            REMOTE / "code-v1/roster-manifest-v1.json",
        ),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "data_readiness": binding(
            stage / "data-readiness-v1.json",
            REMOTE / "code-v1/data-readiness-v1.json",
        ),
        "prior_generalization_acceptance": binding(
            stage / "prior-generalization-acceptance-v1.json",
            REMOTE / "code-v1/prior-generalization-acceptance-v1.json",
        ),
        "audit_comparison": binding(
            stage / "gradient-audit-comparison-v2.json",
            REMOTE / "code-v1/gradient-audit-comparison-v2.json",
        ),
        "audit_independent_acceptance": binding(
            stage / "gradient-audit-independent-acceptance-v1.json",
            REMOTE / "code-v1/gradient-audit-independent-acceptance-v1.json",
        ),
        "training_capture_index": binding(
            stage / "training-captures.json",
            REMOTE / "code-v1/training-captures.json",
        ),
        "scale_independent_acceptance": binding(
            stage / "scale-independent-acceptance-v1.json",
            REMOTE / "code-v1/scale-independent-acceptance-v1.json",
        ),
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
                "schema": "natural-pure-kl-duration-bundle/v1",
                "files": inventory,
                "training_captures_reused": 2048,
                "training_updates": 8192,
                "training_epochs": 4,
                "dev_captures_new": 64,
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
                "protocol": binding(pp, REMOTE / "code-v1/protocol-gh200-v1.json"),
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
