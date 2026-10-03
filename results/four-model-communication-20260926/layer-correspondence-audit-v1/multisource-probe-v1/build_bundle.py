"""Build the tensor-free fixed multisource probe payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-phi-multisource-probe-v1-output-retry-v1"
)
AUDIT_REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/layer-correspondence-audit-v1/attempt-v2/gh200/run-v1"
)
FILES = ("multi_source_probe.py", "compare_probe.py", "queue_job.py", "PLAN.md",
         "sample-manifest-v1.json", "audit-acceptance-v1.json")
FLAGS = {"quality_certified": False, "qualification_allowed": False,
         "route_qualified": False, "promotion_allowed": False,
         "winner_selected": False}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": sha(local)}


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sample_manifest() -> dict[str, object]:
    cases = json.loads((PARENT / "cases-v1.json").read_text())["edges"]["qwen3_to_phi3"]["cases"]
    metadata_root = PARENT / "gh200-admission-retry-v1/retrieved-v1/gh200/run-v1"
    rows = []
    for case in cases:
        metadata = json.loads((metadata_root / f"{case['case_id']}.json").read_text())
        if metadata["audit_split"] != case["audit_split"]:
            raise ValueError("accepted sample split changed")
        rows.append({"case_id": case["case_id"], "split": case["audit_split"],
                     "positions": metadata["positions"],
                     "probe_positions": case["probe_positions"],
                     "sample": metadata["samples"]})
    return {"schema": "qwen-phi-multisource-samples/v1", "rows": rows, **FLAGS}


def main() -> None:
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    write(ROOT / "sample-manifest-v1.json", sample_manifest())
    acceptance = PARENT / "gh200-admission-retry-v1/completion-independent-acceptance-v1.json"
    shutil.copyfile(acceptance, ROOT / "audit-acceptance-v1.json")
    for name in FILES:
        shutil.copyfile(ROOT / name, stage / name)
    result = PARENT / "gh200-admission-retry-v1/retrieved-v1/gh200/run-v1/result.json"
    mappings = PARENT / "gh200-admission-retry-v1/retrieved-v1/gh200/run-v1/FROZEN-MAPPINGS.json"
    protocol = {
        "schema": "qwen-phi-multisource-probe-protocol/v1",
        "worker_id": "gh200",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
        "output_root": str(REMOTE / "attempt-v1/gh200"),
        "minimum_free_bytes": 50 * 1024**3,
        "allocator_limit_bytes": 44 * 1024**3,
        "process_ceiling_bytes": 48 * 1024**3,
        "timeout_seconds": 1800,
        "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                 "device": 64769, "inode": 19190451},
        "ridge_fraction": 0.01,
        "bootstrap_samples": 10_000,
        "bootstrap_seed": 2026100203,
        "primary_map": list(__import__("multi_source_probe").PRIMARY),
        "depth_map": list(__import__("multi_source_probe").DEPTH),
        "treated_targets": list(__import__("multi_source_probe").TREATED),
        "untreated_targets": list(__import__("multi_source_probe").UNTREATED),
        "support_gates": {"mean_k_delta": 0.02, "mean_v_delta": 0.02,
                          "joint_layers": 16, "bootstrap_lower_strictly_positive": True,
                          "null_k_delta": 0.02, "null_v_delta": 0.02,
                          "untreated_tolerance": 1e-10},
        "samples": binding(stage / "sample-manifest-v1.json", REMOTE / "code-v1/sample-manifest-v1.json"),
        "audit_acceptance": binding(stage / "audit-acceptance-v1.json", REMOTE / "code-v1/audit-acceptance-v1.json"),
        "audit_result": binding(result, AUDIT_REMOTE / "result.json"),
        "frozen_mappings": binding(mappings, AUDIT_REMOTE / "FROZEN-MAPPINGS.json"),
        "code": {name: binding(stage / name, REMOTE / f"code-v1/{name}") for name in FILES},
        "postprocessor": binding(
            stage / "compare_probe.py", REMOTE / "code-v1/compare_probe.py"
        ),
        **FLAGS,
    }
    protocol_path = ROOT / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    shutil.copyfile(protocol_path, stage / protocol_path.name)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE / "code-v1"),
        "files": {path.name: binding(path, REMOTE / f"code-v1/{path.name}")
                  for path in sorted(stage.iterdir())},
        "contains_tensors": False,
        **FLAGS,
    }
    write(ROOT / "upload-manifest-v1.json", manifest)
    with tarfile.open(ROOT / "code-config-data-v1.tar.gz", "w:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"protocol_sha256": sha(protocol_path),
                      "manifest_sha256": sha(ROOT / "upload-manifest-v1.json"),
                      "archive_sha256": sha(ROOT / "code-config-data-v1.tar.gz"),
                      "files": len(manifest["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
