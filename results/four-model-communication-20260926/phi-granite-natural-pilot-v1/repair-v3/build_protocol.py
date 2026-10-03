"""Build the bounded H100 TRAIN-only CUDA-FP64 repair validation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1")


def binding(local: Path, remote: Path) -> dict[str, object]:
    return {
        "path": str(remote),
        "bytes": local.stat().st_size,
        "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
    }


def main() -> None:
    v1 = json.loads((STUDY / "protocol-h100-v1.json").read_text())
    data = json.loads((STUDY / "cases-v1.json").read_text())
    retrieved = STUDY / "retrieved-v1/h100/run-v1"
    failed_run = REMOTE / "attempt-v1/h100/run-v1"
    code_remote = REMOTE / "repair-v3/code-v1"
    protocol = {
        "schema": "phi-granite-cuda-fp64-ridge-protocol/v1",
        "seed": 2026100103,
        "timeout_seconds": 600,
        "v1_protocol": binding(
            STUDY / "protocol-h100-v1.json", REMOTE / "code-v1/protocol-h100-v1.json"
        ),
        "source_captures_index": binding(
            retrieved / "source/captures.json", failed_run / "source/captures.json"
        ),
        "failed_run_root": str(failed_run),
        "output_root": str(REMOTE / "repair-v3/run-v1"),
        "code": {
            "repair_driver": binding(HERE / "repair_driver.py", code_remote / "repair_driver.py"),
            "cuda_fp64_ridge": binding(
                HERE / "cuda_fp64_ridge.py", code_remote / "cuda_fp64_ridge.py"
            ),
            "validate_repair": binding(
                HERE / "validate_repair.py", code_remote / "validate_repair.py"
            ),
            "diagnose_initializer": binding(
                HERE / "diagnose_initializer.py", code_remote / "diagnose_initializer.py"
            ),
        },
        "cuda": v1["cuda"],
        "lock": v1["lock"],
        "runtime_versions": v1["runtime_versions"],
        "initialization_ids_sha256": data["initialization_ids_sha256"],
        "data_sha256": v1["data"]["sha256"],
        "source_manifest_sha256": json.loads(
            (retrieved / "source/parameter-before.json").read_text()
        )["manifest_sha256"],
        "expected_layers": 40,
        "expected_rows_per_layer": 7_715,
        "backward_error_maximum": 1e-10,
        "ridge": 0.01,
        "maximum_tokens": 16_384,
        "training_authorized": False,
        "optimizer_allowed": False,
        "dev_access_allowed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    for key, name in {
        "v1_run_record": "RUN.json",
        "source_parameter_before": "source/parameter-before.json",
        "source_parameter_after": "source/parameter-after.json",
        "source_cleanup": "source/cleanup.json",
        "v1_failed_record": "FAILED.json",
        "initialization_stage_error": "initialization_scratch/stage-error.json",
    }.items():
        protocol[key] = binding(retrieved / name, failed_run / name)
    path = HERE / "repair-protocol-v1.json"
    if path.exists():
        path.unlink()
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
