"""Build the closed H100 TRAIN-only objective-fit diagnostic bundle."""

from __future__ import annotations
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
import objective_switch
import pilot_driver

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
RESULTS = STUDY.parent
RETRY = RESULTS / "phi-granite-natural-pilot-v1/retry-v3"
RETRY_UPLOAD = RETRY / "upload-v1"
RETRY_RUN = RETRY / "retrieved-v1/h100/run-v1"
EVAL = RETRY / "evaluation-retry-v2"
REMOTE_STUDY = Path("/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-diagnostic-v1")
REMOTE = REMOTE_STUDY / "retry-v2"
REUSED = {
    "transfer_runtime.py": RETRY_UPLOAD / "transfer_runtime.py",
    "continuation_scoring.py": RETRY_UPLOAD / "continuation_scoring.py",
    "transfer_controls.py": RETRY_UPLOAD / "transfer_controls.py",
    "roster_runtime.py": RETRY_UPLOAD / "roster_runtime.py",
    "resource_guard.py": RETRY_UPLOAD / "resource_guard.py",
    "mesh_adapter.py": RETRY_UPLOAD / "mesh_adapter.py",
    "mesh_architectures.py": RETRY_UPLOAD / "mesh_architectures.py",
    "mesh_rendering.py": RETRY_UPLOAD / "mesh_rendering.py",
    "fresh_adapter_init.py": RETRY_UPLOAD / "fresh_adapter_init.py",
    "checkpoint_source_driver.py": RETRY_UPLOAD / "pilot_driver.py",
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def binding(local, remote):
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def cp(src, stage, name=None):
    t = stage / (name or src.name)
    shutil.copyfile(src, t)
    return t


def main():
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in (
        "pilot_driver.py",
        "base_driver.py",
        "train_core.py",
        "objective_switch.py",
        "prepare_data.py",
        "compare_fit.py",
        "cases-v1.json",
        "PLAN.md",
        "RETRY-AMENDMENT.md",
    ):
        cp(ROOT / name, stage)
    for name, src in REUSED.items():
        cp(src, stage, name)
    cp(RETRY_UPLOAD / "roster-manifest-v1.json", stage)
    sp = cp(RETRY / "protocol-h100-v3.json", stage, "source-protocol-h100-v3.json")
    ta = cp(
        RETRY / "training-completion-independent-acceptance-v1.json",
        stage,
        "source-training-acceptance.json",
    )
    ea = cp(
        EVAL / "completion-independent-acceptance-v1.json",
        stage,
        "source-evaluation-acceptance.json",
    )
    ec = cp(EVAL / "comparison-v1.json", stage, "source-evaluation-comparison.json")
    ir = cp(
        RETRY_RUN / "initialization_scratch/initialization-report.json",
        stage,
        "source-initialization-report.json",
    )
    sv = cp(
        RETRY_RUN / "initialization_scratch/cuda-ridge-validation.json",
        stage,
        "source-solver-validation.json",
    )
    attempt1_protocol = cp(STUDY / "protocol-h100-v1.json", stage,
                           "attempt1-protocol-h100-v1.json")
    attempt1_failure = cp(STUDY / "failure-completion-observations-v1.json", stage,
                          "attempt1-failure-completion.json")
    attempt1_acceptance = cp(STUDY / "failure-independent-acceptance-v1.json", stage,
                             "attempt1-failure-independent-acceptance.json")
    code = {
        k: binding(stage / n, REMOTE / "code-v1" / n)
        for k, n in pilot_driver.CODE_FILES.items()
    }
    payload = json.loads((ROOT / "cases-v1.json").read_text())
    old = json.loads(sp.read_text())
    sm = json.loads((RETRY_RUN / "recipient/training/step-00128.json").read_text())
    if (
        sm.get("sha256") != pilot_driver.START_SHA
        or sm.get("bytes") != pilot_driver.START_BYTES
    ):
        raise ValueError("starting endpoint binding changed")
    starting = {
        **sm,
        "path": str(
            Path(old["output_root"]) / "run-v1/recipient/training/step-00128.pt"
        ),
    }
    protocol = {
        "schema": pilot_driver.SCHEMA,
        "worker_id": "h100",
        "seed": 2026100107,
        "case_count": 16,
        "train_cases": 16,
        "dev_cases": 0,
        "scored_tokens": 64,
        "training_arms": list(pilot_driver.ARMS),
        "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "comparison_baselines": ["starting_checkpoint"],
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "source_alias": "phi3",
        "target_alias": "granite",
        "source_load_dtype": "float16",
        "target_load_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS,
        "updates_per_arm": 512,
        "checkpoint_steps": [0, 128, 512],
        "endpoint_step": 512,
        "timeout_seconds": 5400,
        "stage_timeout_seconds": {"source": 600, "training": 3600, "evaluation": 900},
        "operator_timeout_seconds": 5460,
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "objectives": {x: objective_switch.specification(x) for x in pilot_driver.ARMS},
        "training_schedule_sha256": pilot_driver.canonical(payload["schedule"]),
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
        "output_root": str(REMOTE_STUDY / "attempt-v2/h100"),
        "manifest": binding(
            stage / "roster-manifest-v1.json",
            REMOTE / "code-v1/roster-manifest-v1.json",
        ),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "retry_amendment": binding(stage / "RETRY-AMENDMENT.md",
                                   REMOTE / "code-v1/RETRY-AMENDMENT.md"),
        "attempt1_protocol": binding(attempt1_protocol,
                                     REMOTE / "code-v1/attempt1-protocol-h100-v1.json"),
        "attempt1_failure_completion": binding(attempt1_failure,
            REMOTE / "code-v1/attempt1-failure-completion.json"),
        "attempt1_failure_acceptance": binding(attempt1_acceptance,
            REMOTE / "code-v1/attempt1-failure-independent-acceptance.json"),
        "source_checkpoint_protocol": binding(
            sp, REMOTE / "code-v1/source-protocol-h100-v3.json"
        ),
        "source_training_acceptance": binding(
            ta, REMOTE / "code-v1/source-training-acceptance.json"
        ),
        "source_evaluation_acceptance": binding(
            ea, REMOTE / "code-v1/source-evaluation-acceptance.json"
        ),
        "source_evaluation_comparison": binding(
            ec, REMOTE / "code-v1/source-evaluation-comparison.json"
        ),
        "source_initialization_report": binding(
            ir, REMOTE / "code-v1/source-initialization-report.json"
        ),
        "source_solver_validation": binding(
            sv, REMOTE / "code-v1/source-solver-validation.json"
        ),
        "starting_checkpoint": starting,
        "training_authorized": True,
        "evaluation_before_endpoints_frozen": False,
        "training_only": True,
        "fit_diagnostic_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    pp = stage / "protocol-h100-v1.json"
    pp.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(pp, ROOT / pp.name)
    inv = [binding(p, REMOTE / "code-v1" / p.name) for p in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "phi-granite-training-fit-diagnostic-retry-v2-bundle/v1",
                "files": inv,
                "no_model_or_cache_tensor_upload": True,
                "training_only": True,
                "fit_diagnostic_only": True,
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
                "protocol": binding(pp, REMOTE / "code-v1/protocol-h100-v1.json"),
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
