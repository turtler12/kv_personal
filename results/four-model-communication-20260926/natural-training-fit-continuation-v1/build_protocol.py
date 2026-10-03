"""Build the immutable GH200 pure-KL continuation bundle."""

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
PREV = RESULTS / "natural-training-fit-diagnostic-v1"
SCALE = RESULTS / "natural-scale-pilot-v1"
ABLATION = RESULTS / "natural-objective-ablation-pilot-v1"
AUDIT = RESULTS / "natural-objective-gradient-audit-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/natural-training-fit-continuation-v1")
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
        "prepare_base.py",
        "compare_continuation.py",
        "cases-v1.json",
        "PLAN.md",
        "original-comparator-failure-v1.json",
    ]
    for n in local:
        shutil.copyfile(ROOT / n, stage / n)
    for n, s in REUSED.items():
        shutil.copyfile(s, stage / n)
    extras = {
        "roster-manifest-v1.json": SCALE / "roster-manifest-v1.json",
        "gradient-audit-comparison-v2.json": AUDIT / "comparison-v2.json",
        "gradient-audit-independent-acceptance-v1.json": AUDIT
        / "completion-independent-acceptance-v1.json",
        "source-captures.json": PREV / "retrieved-v1/gh200/run-v1/source/captures.json",
        "source-completion-observations-v1.json": PREV
        / "completion-observations-v1.json",
        "source-independent-acceptance-v1.json": PREV
        / "completion-independent-acceptance-v1.json",
        "source-comparison-v1.json": PREV / "comparison-v1.json",
    }
    for n, s in extras.items():
        shutil.copyfile(s, stage / n)
    code = {
        k: binding(stage / n, REMOTE / "code-v1" / n)
        for k, n in pilot_driver.CODE_FILES.items()
    }
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    old = json.loads((PREV / "protocol-gh200-v1.json").read_text())
    start = json.loads(
        (
            PREV
            / "retrieved-v1/gh200/run-v1/recipient/training/pure_kl/step-00512.json"
        ).read_text()
    )
    if start != {
        "path": "/home/ubuntu/model-mesh-20260926/natural-training-fit-diagnostic-v1/attempt-v1/gh200/run-v1/recipient/training/pure_kl/step-00512.pt",
        "bytes": pilot_driver.START_BYTES,
        "sha256": pilot_driver.START_SHA,
    }:
        raise ValueError("start binding changed")
    schedule = pilot_driver.training_schedule(payload)
    protocol = {
        "schema": pilot_driver.SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100108,
        "case_count": 16,
        "train_cases": 16,
        "dev_cases": 0,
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
        "updates_per_arm": 1536,
        "checkpoint_steps": [512, 2048],
        "endpoint_step": 2048,
        "timeout_seconds": 2400,
        "stage_timeout_seconds": {"training": 1800, "evaluation": 600},
        "operator_timeout_seconds": 2460,
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "training_schedule_sha256": pilot_driver.canonical(schedule),
        "evaluation_case_ids_sha256": pilot_driver.canonical(payload["case_ids"]),
        "fit_criterion_per_bucket": {"maximum_mean_native_kl": 0.02},
        "interpretation": {
            "baseline_must_fail_same_bucket": True,
            "controls_descriptive_only": True,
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
        "audit_comparison": binding(
            stage / "gradient-audit-comparison-v2.json",
            REMOTE / "code-v1/gradient-audit-comparison-v2.json",
        ),
        "audit_independent_acceptance": binding(
            stage / "gradient-audit-independent-acceptance-v1.json",
            REMOTE / "code-v1/gradient-audit-independent-acceptance-v1.json",
        ),
        "source_capture_index": binding(
            stage / "source-captures.json",
            Path(
                "/home/ubuntu/model-mesh-20260926/natural-training-fit-diagnostic-v1/attempt-v1/gh200/run-v1/source/captures.json"
            ),
        ),
        "source_completion_observations": binding(
            stage / "source-completion-observations-v1.json",
            REMOTE / "code-v1/source-completion-observations-v1.json",
        ),
        "source_independent_acceptance": binding(
            stage / "source-independent-acceptance-v1.json",
            REMOTE / "code-v1/source-independent-acceptance-v1.json",
        ),
        "source_comparison": binding(
            stage / "source-comparison-v1.json",
            REMOTE / "code-v1/source-comparison-v1.json",
        ),
        "starting_checkpoint": start,
        "training_authorized": True,
        "evaluation_before_endpoints_frozen": False,
        "training_only": True,
        "fit_diagnostic_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    pp = stage / "protocol-gh200-v1.json"
    pp.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(pp, ROOT / pp.name)
    inv = [binding(p, REMOTE / "code-v1" / p.name) for p in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "natural-training-fit-continuation-bundle/v1",
                "files": inv,
                "source_captures_reused": 16,
                "no_model_or_cache_tensor_upload": True,
                "quality_certified": False,
                "promotion_allowed": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as a:
        for p in sorted(stage.iterdir()):
            a.add(p, arcname=p.name, recursive=False)
    print(
        json.dumps(
            {
                "protocol": binding(pp, REMOTE / "code-v1/protocol-gh200-v1.json"),
                "archive": binding(
                    ROOT / "code-config-data-v1.tar.gz",
                    REMOTE / "code-config-data-v1.tar.gz",
                ),
                "files": len(inv),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
