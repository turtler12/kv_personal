"""Independently validate completed V11 FP64 ridge-fit evidence."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "remote-evidence"
STRICT_PATH = HERE / "validate_results_v11.py"
PARENT_AUDIT_SHA256 = "0813740b4473d8c398cb0c40a18854b414e78b63f730f3693324b42f4fbb9032"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def load_strict():
    spec = importlib.util.spec_from_file_location("scale72_v11_ridge_contract", STRICT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reports_equal_after_config_substitution(
    current: dict, parent: dict, parent_config_sha256: str
) -> bool:
    normalized = deepcopy(current)
    normalized["config_sha256"] = parent_config_sha256
    return normalized == parent


def validate(campaign: Path) -> dict:
    root = campaign.resolve()
    assert root.name == "campaign-v11"
    train_done_path = root / "train/DONE.json"
    assert train_done_path.is_file(), "completed train/DONE.json is required"
    strict = load_strict()
    config = read(root / "config.json")
    iteration = strict._require_iteration(root, config)
    assert iteration["schema_version"] == "scale72-residual-two-pass/v1"
    strict._require_fp64_ridge_evidence(root, config)

    parent_root = EVIDENCE / "campaign-v7"
    parent_audit_path = EVIDENCE / "campaign-v7-ridge-validation-v1.json"
    assert sha(parent_audit_path) == PARENT_AUDIT_SHA256
    parent_audit = read(parent_audit_path)
    assert parent_audit["schema_version"] == "independent-scale72-v7-ridge-fit-validation/v1"
    assert parent_audit["validation_passed"] is True
    assert parent_audit["all_80_layers_present_and_ordered"] is True
    assert all(parent_audit["layer_checks"].values())
    parent_report_path = parent_root / "train/ridge-fit.json"
    parent_config_path = parent_root / "config.json"
    parent_manifest_path = parent_root / "train/capture-manifest.json"
    parent_contexts_path = parent_root / "train/paired-capture-contexts.json"
    assert parent_audit["artifact_sha256"]["ridge_fit"] == sha(parent_report_path)
    assert parent_audit["artifact_sha256"]["config"] == sha(parent_config_path)
    assert parent_audit["artifact_sha256"]["capture_manifest"] == sha(parent_manifest_path)
    assert parent_audit["artifact_sha256"]["paired_capture_contexts"] == sha(
        parent_contexts_path
    )

    ridge_path = root / "train/ridge-fit.json"
    report, parent_report = read(ridge_path), read(parent_report_path)
    assert reports_equal_after_config_substitution(
        report, parent_report, sha(parent_config_path)
    ), "V11 ridge report differs from validated V7 beyond config_sha256"
    assert report["config_sha256"] == sha(root / "config.json")
    assert report["capture_manifest_sha256"] == sha(root / "train/capture-manifest.json")
    assert report["paired_capture_contexts_sha256"] == sha(
        root / "train/paired-capture-contexts.json"
    )
    assert report["capture_manifest_sha256"] == sha(parent_manifest_path)
    assert report["paired_capture_contexts_sha256"] == sha(parent_contexts_path)
    train_done = read(train_done_path)
    assert train_done["ridge_fit_sha256"] == sha(ridge_path)
    assert train_done["smoke_done_sha256"] == sha(root / "smoke/DONE.json")
    assert train_done["development_or_final_evaluated"] is False
    assert set(train_done["checkpoint_sha256"]) == {
        f"step-{step:05d}.pt" for step in strict._checkpoint_steps(config)
    }

    layers = report["layers"]
    relative = [row["relative_residual"] for row in layers]
    weights = [row["max_abs_weight"] for row in layers]
    norms = [row["max_output_column_l2_norm"] for row in layers]
    bounds = [row["max_spd_ridge_bound"] for row in layers]
    assert len(layers) == 80 and [row["layer"] for row in layers] == list(range(80))
    assert all(math.isfinite(value) for values in (relative, weights, norms, bounds) for value in values)

    artifact_paths = {
        "config": root / "config.json",
        "iteration": root / "iteration.json",
        "models": root / "train/models.json",
        "capture_manifest": root / "train/capture-manifest.json",
        "paired_capture_contexts": root / "train/paired-capture-contexts.json",
        "ridge_fit": ridge_path,
        "smoke_done": root / "smoke/DONE.json",
        "train_done": train_done_path,
        "v7_independent_ridge_validation": parent_audit_path,
        "v7_ridge_fit": parent_report_path,
    }
    return {
        "schema_version": "independent-scale72-v11-ridge-fit-validation/v1",
        "campaign": root.name,
        "validation_passed": True,
        "scope": (
            "Completed training-stage FP64 ridge numerical records and metadata bindings; "
            "no answer-quality, latency, selection, or final-acceptance claim."
        ),
        "artifact_sha256": {name: sha(path) for name, path in artifact_paths.items()},
        "audit_script_sha256": sha(Path(__file__)),
        "parent_reference": {
            "campaign": "campaign-v7",
            "independent_audit_sha256": PARENT_AUDIT_SHA256,
            "full_report_equal_after_config_sha256_substitution": True,
        },
        "report_bindings": {
            "config_sha256_matches": True,
            "capture_manifest_sha256_matches": True,
            "paired_capture_contexts_sha256_matches": True,
            "train_done_ridge_fit_sha256_matches": True,
            "train_done_smoke_sha256_matches": True,
        },
        "execution_policy": {
            "float32_matmul_precision": report["float32_matmul_precision"],
            "cuda_matmul_allow_tf32": report["cuda_matmul_allow_tf32"],
        },
        "layer_count": len(layers),
        "row_count_per_layer": layers[0]["rows"],
        "regularization": layers[0]["regularization"],
        "layer_checks": {
            "all_relative_residual_at_most_1e_8": max(relative) <= 1e-8,
            "all_finite_weight": all(row["finite_weight"] for row in layers),
            "all_cholesky_info_zero": all(row["cholesky_info"] == 0 for row in layers),
            "all_bound_satisfied": all(row["bound_satisfied"] for row in layers),
            "all_coefficient_column_norms_within_spd_bound": all(
                norm <= bound + 5.1e-5 for norm, bound in zip(norms, bounds, strict=True)
            ),
        },
        "layer_summary": {
            "minimum_relative_residual": min(relative),
            "maximum_relative_residual": max(relative),
            "maximum_absolute_weight": max(weights),
            "maximum_output_column_l2_norm": max(norms),
            "minimum_spd_ridge_bound": min(bounds),
            "maximum_spd_ridge_bound": max(bounds),
        },
        "training_completion": {
            "train_done_present": True,
            "train_done_ridge_bound": True,
            "checkpoint_manifest_entries": len(train_done["checkpoint_sha256"]),
            "development_or_final_evaluated": False,
        },
        "limitations": [
            "Private capture tensors were not retrieved or recomputed; this validates the recorded solve diagnostics and their exact V7 reference equality.",
            "Checkpoint payloads are bound through train/DONE but are audited separately by the residual-only checkpoint proof.",
            "Answer quality, long-context behavior, latency, selection, and final acceptance are outside this audit.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.campaign)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "campaign": result["campaign"], "validation_passed": True,
        "audit_sha256": sha(args.output),
    }))


if __name__ == "__main__":
    main()
