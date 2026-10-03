"""Build a new hash-bound candidate; never overwrite an installed study bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent / "qwen-phi-selected-layer-comparison-v1"))
import pilot_driver
import selected_layer_training  # pyright: ignore[reportMissingImports]


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-phi-supervised-init-receiver-v1-candidate-v5")
COVERAGE = RESULTS / "natural-pure-kl-coverage-v1/upload-v1"
AUDIT = RESULTS / "layer-correspondence-audit-v1/gh200-admission-retry-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict:
    return {"path": str(remote), "bytes": path.stat().st_size, "sha256": sha(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, help="New local candidate directory name")
    args = parser.parse_args()
    if Path(args.candidate).name != args.candidate or args.candidate in {".", ".."}:
        raise ValueError("candidate must be a single directory name")
    out = ROOT / args.candidate
    out.mkdir(exist_ok=False)
    stage = out / "upload-v1"
    stage.mkdir()
    source = {
        name: ROOT / name if (ROOT / name).is_file() else COVERAGE / name
        for name in pilot_driver.CODE_FILES.values()
    }
    prior_root = RESULTS / "qwen-phi-multisource-receiver-v1/initialization-retry-v1"
    accepted_code = RESULTS / "qwen-phi-multisource-receiver-v1/initialization-retry-v1/upload-v1"
    source = {name: (ROOT / name if (ROOT / name).is_file() else accepted_code / name)
              for name in pilot_driver.CODE_FILES.values()}
    source["reference_pilot.py"] = accepted_code / "reference_pilot.py"
    extras = {
        "compare_receiver.py": ROOT / "compare_receiver.py",
        "frozen_measurement_validator.py": RESULTS / "native-relative-transfer-v1/compare_results.py",
        "queue_job.py": accepted_code / "queue_job.py",
        "cpu_preflight.py": ROOT / "cpu_preflight.py",
        "roster-manifest-v1.json": COVERAGE / "roster-manifest-v1.json",
        "PLAN.md": ROOT / "PLAN.md", "cases-v1.json": ROOT / "cases-v1.json",
        "training-captures-v1.json": ROOT / "training-captures-v1.json",
        "data-readiness-v1.json": ROOT / "data-readiness-v1.json",
        "data-independent-readiness-v1.json": ROOT / "data-independent-readiness-v1.json",
        "exclusions-v1.json": ROOT / "exclusions-v1.json",
        "native-domain-reference-v1.json": accepted_code / "native-domain-reference-v1.json",
        "layer-audit-result.json": AUDIT / "retrieved-v1/gh200/run-v1/result.json",
        "FROZEN-MAPPINGS.json": AUDIT / "retrieved-v1/gh200/run-v1/FROZEN-MAPPINGS.json",
        "layer-audit-acceptance.json": AUDIT / "completion-independent-acceptance-v1.json",
    }
    prior_run = prior_root / "retrieved-v1/gh200/run-v1"
    arm = prior_run / "recipient/training/multisource"
    recovery = prior_root
    baseline_files = {
        "protocol": prior_root / "protocol-gh200-v1.json",
        "endpoint": arm / "endpoint-02048.json",
        "adapter_after": arm / "adapter-after.json",
        "initialization_report": arm / "initialization-report.json",
        "initialization_layers": arm / "initialization-layers.jsonl",
        "initialization_inputs": arm / "initialization-inputs.json",
        "updates": arm / "updates.jsonl",
        "training_summary": arm / "training-summary.json",
        "endpoints_frozen": prior_run / "recipient/ENDPOINTS-FROZEN.json",
        "physical_closure": recovery / "physical-completion-v3.json",
        "independent_acceptance": recovery / "independent-acceptance-v1.json",
    }
    extras.update({"baseline-" + key + path.suffix: path
                   for key, path in baseline_files.items()})
    extras["probe-acceptance.json"] = RESULTS / "layer-correspondence-audit-v1/multisource-probe-v1/cleanup-retry-v1/independent-acceptance-v1.json"
    for name, path in {**source, **extras}.items():
        shutil.copyfile(path, stage / name)
    code = {key: binding(stage / name, REMOTE / "code-v1" / name)
            for key, name in pilot_driver.CODE_FILES.items()}
    prior = json.loads((COVERAGE / "protocol-gh200-v1.json").read_text())
    data = json.loads((ROOT / "cases-v1.json").read_text())
    protocol = {
        "schema": pilot_driver.SCHEMA, "worker_id": "gh200", "seed": 2026100111,
        "output_root": str(REMOTE / "attempt-v1/gh200"), "code": code,
        "source_alias": "qwen3", "target_alias": "phi3", "source_load_dtype": "float16",
        "target_load_dtype": "float16", "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": pilot_driver.DIMENSIONS, "scored_tokens": 64, "case_count": 2112,
        "train_cases": 2048, "dev_cases": 64, "initialization_cases": 16,
        "initialization_case_ids_sha256": pilot_driver.canonical(data["initialization_ids"]),
        "training_schedule_sha256": pilot_driver.canonical(pilot_driver.training_schedule(data)),
        "evaluation_case_ids_sha256": pilot_driver.canonical(data["validation_ids"]),
        "training_arms": list(pilot_driver.ARMS), "evaluation_candidates": list(pilot_driver.CANDIDATES),
        "measurement_arms": list(pilot_driver.MEASUREMENT_ARMS),
        "mappings": {label: list(selected_layer_training.PRIMARY_MONOTONE) for label in pilot_driver.CANDIDATES},
        "multisource": pilot_driver.MULTISOURCE,
        "baseline_reference": {key: binding(stage / ("baseline-" + key + path.suffix),
                REMOTE / "code-v1" / ("baseline-" + key + path.suffix))
                for key, path in baseline_files.items()},
        "probe_acceptance": binding(stage / "probe-acceptance.json", REMOTE / "code-v1/probe-acceptance.json"),
        "selection_seed": 2026100208,
        "initialization": {"seed": 2026100112, "ridge_fraction": 0.01, "rank": 256,
                           "maximum_tokens": 16384, "chunk_rows": 128, "expected_rows": 6491},
        "optimizer": prior["optimizer"], "objective": "pure_kl", "updates_per_arm": 2048,
        "checkpoint_steps": [2048], "endpoint_step": 2048,
        "stage_timeout_seconds": {"source": 1200, "training": 9000, "evaluation": 1800},
        "timeout_seconds": 14400, "operator_timeout_seconds": 14460,
        "parity": prior["parity"], "comparison_gates": prior["generalization_gates"],
        "absolute_references": prior["absolute_references"], "cuda": prior["cuda"],
        "lock": prior["lock"], "runtime_versions": prior["runtime_versions"],
        "evaluation_before_endpoints_frozen": False, "training_authorized": True, **pilot_driver.FLAGS,
    }
    for key, filename in {
        "manifest": "roster-manifest-v1.json", "data": "cases-v1.json", "plan": "PLAN.md",
        "postprocessor": "compare_receiver.py",
        "data_readiness": "data-readiness-v1.json",
        "data_independent_readiness": "data-independent-readiness-v1.json",
        "training_capture_index": "training-captures-v1.json",
        "layer_audit_result": "layer-audit-result.json", "frozen_mappings": "FROZEN-MAPPINGS.json",
        "layer_audit_acceptance": "layer-audit-acceptance.json",
        "native_domain_reference": "native-domain-reference-v1.json",
    }.items():
        protocol[key] = binding(stage / filename, REMOTE / "code-v1" / filename)
    if set(protocol) != pilot_driver.PROTOCOL_KEYS:
        raise ValueError(f"protocol fields differ: {set(protocol) ^ pilot_driver.PROTOCOL_KEYS}")
    pp = stage / "protocol-gh200-v1.json"
    pp.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(pp, out / pp.name)
    inventory = {path.name: binding(path, REMOTE / "code-v1" / path.name) for path in sorted(stage.iterdir())}
    manifest = {"schema": "supervised-init-receiver-upload/v1", "remote_directory": str(REMOTE / "code-v1"),
                "contains_tensors": False, "files": inventory, **pilot_driver.FLAGS}
    (out / "upload-manifest-v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tarfile.open(out / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"candidate": str(out), "files": len(inventory), "protocol_sha256": sha(pp),
                      "archive_sha256": sha(out / "code-config-data-v1.tar.gz"),
                      "manifest_sha256": sha(out / "upload-manifest-v1.json"),
                      "uploaded": False, "gpu_started": False}, sort_keys=True))


if __name__ == "__main__":
    main()
