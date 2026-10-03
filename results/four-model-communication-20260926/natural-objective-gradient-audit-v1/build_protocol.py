"""Build the local upload bundle and frozen GH200 audit protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import audit_driver


ROOT = Path(__file__).resolve().parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/natural-objective-gradient-audit-v1")
SCALE = ROOT.parent / "natural-scale-pilot-v1"


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {"path": str(remote), "bytes": local.stat().st_size,
            "sha256": hashlib.sha256(local.read_bytes()).hexdigest()}


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    files = [*audit_driver.CODE_FILES.values(), "cases-v1.json", "roster-manifest-v1.json",
             "PLAN.md", "DATA.md", "provenance-v1.json"]
    for name in files:
        shutil.copyfile(ROOT / name, stage / name)
    shutil.copyfile(SCALE / "comparison-v1.json", stage / "scale-comparison-v1.json")
    shutil.copyfile(SCALE / "GRADIENT-AUDIT-DESIGN-REVIEW.md",
                    stage / "GRADIENT-AUDIT-DESIGN-REVIEW.md")
    code = {key: binding(stage / name, REMOTE / "code-v1" / name)
            for key, name in audit_driver.CODE_FILES.items()}
    old = json.loads((SCALE / "protocol-gh200-v1.json").read_text())
    endpoint = json.loads((SCALE / "retrieved-v1/gh200/run-v1/recipient/training/step-02048.json").read_text())
    protocol = {
        "schema": audit_driver.SCHEMA, "worker_id": "gh200", "seed": 2026100104,
        "case_count": 32, "train_cases": 32, "dev_cases": 0, "scored_tokens": 64,
        "updates": 0, "training_authorized": False, "optimizer_authorized": False,
        "timeout_seconds": 1800, "stage_timeout_seconds": {"source": 600, "recipient": 1200},
        "source_alias": "qwen3", "target_alias": "phi3",
        "source_load_dtype": "float16", "target_load_dtype": "float16",
        "target_execution_dtype": "float32", "attention": "eager",
        "checkpoint_labels": ["parent", "endpoint"],
        "checkpoints": {"parent": old["checkpoint"], "endpoint": endpoint},
        "dimensions": audit_driver.DIMENSIONS, "arms": audit_driver.ARMS,
        "objective": {"ce": 1.0, "kl_native_to_mapped": 1.0,
                      "normalized_prefix_cache_mse": 0.02},
        "gradient_groups": {"encoder": ["encoder"], "decoder_bias": ["decoder", "bias"],
                            "residual": ["residual_down", "residual_up"],
                            "film": ["film_scale_weight", "film_scale_bias",
                                     "film_shift_weight", "film_shift_bias"]},
        "decision_rules": {
            "analytic_equal_ce_kl_optimum_mean_kl_gate": 0.02,
            "required_buckets": ["approximately-256", "approximately-512"],
            "classification_if_both_bucket_means_strictly_above_gate":
                "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH",
            "classification_otherwise":
                "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT"},
        "gradient_interpretation": "descriptive_pre_optimizer_transmission_only",
        "parity": old["parity"], "cuda": old["cuda"], "lock": old["lock"],
        "runtime_versions": old["runtime_versions"], "code": code,
        "output_root": str(REMOTE / "attempt-v1" / "gh200"),
        "manifest": binding(stage / "roster-manifest-v1.json",
                            REMOTE / "code-v1/roster-manifest-v1.json"),
        "data": binding(stage / "cases-v1.json", REMOTE / "code-v1/cases-v1.json"),
        "plan": binding(stage / "PLAN.md", REMOTE / "code-v1/PLAN.md"),
        "design_review": binding(stage / "GRADIENT-AUDIT-DESIGN-REVIEW.md",
                                 REMOTE / "code-v1/GRADIENT-AUDIT-DESIGN-REVIEW.md"),
        "provenance": binding(stage / "provenance-v1.json",
                              REMOTE / "code-v1/provenance-v1.json"),
        "scale_comparison": binding(stage / "scale-comparison-v1.json",
                                     REMOTE / "code-v1/scale-comparison-v1.json"),
        "quality_certified": False, "promotion_allowed": False,
    }
    (stage / "protocol-gh200-v1.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(stage / "protocol-gh200-v1.json", ROOT / "protocol-gh200-v1.json")
    inventory = [binding(path, REMOTE / "code-v1" / path.name)
                 for path in sorted(stage.iterdir())]
    (ROOT / "upload-manifest-v1.json").write_text(json.dumps({
        "scope": "code/config/public TRAIN text and frozen scale comparison only",
        "no_model_or_cache_tensor_upload": True, "files": inventory,
        "quality_certified": False}, indent=2, sort_keys=True) + "\n")
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)


if __name__ == "__main__":
    main()
