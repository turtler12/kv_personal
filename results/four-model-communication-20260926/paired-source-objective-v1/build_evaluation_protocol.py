"""Build one of three evaluation protocols from completed, hash-bound evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/paired-source-objective-v1")
OLD_REMOTE = Path("/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/cuda-v4")
OLD_LOCAL = (
    HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/retrieved-completion-v4/cuda-v4"
)
OLD_RELEASE = HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/experiment-release-cuda-v4.json"
PARENT_SHA256 = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"


def binding(local: Path, remote: Path) -> dict[str, Any]:
    if not local.is_file():
        raise FileNotFoundError(local)
    digest = hashlib.sha256()
    with local.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return {
        "path": str(remote), "bytes": local.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _expectation(arm: str, result: Mapping[str, Any] | None) -> dict[str, Any]:
    if arm == "parent":
        if result is not None:
            raise ValueError("parent must not have an endpoint result")
        return {"arm": arm, "step": 4608, "source_identity": SOURCE_IDENTITY,
                "target_identity": TARGET_IDENTITY}
    if not isinstance(result, Mapping):
        raise ValueError("endpoint result is required")
    required = ("training_protocol_sha256", "plan_sha256", "prepared_sha256",
                "capture_manifest_sha256")
    if any(not isinstance(result.get(name), str) for name in required):
        raise ValueError("endpoint result lacks provenance")
    return {"arm": arm, "step": 64, "source_identity": SOURCE_IDENTITY,
            "target_identity": TARGET_IDENTITY, "parent_checkpoint_sha256": PARENT_SHA256,
            "training_protocol_sha256": result["training_protocol_sha256"],
            "training_plan_sha256": result["plan_sha256"],
            "prepared_sha256": result["prepared_sha256"],
            "capture_manifest_sha256": result["capture_manifest_sha256"]}


def build_protocol(
    *, arm: str, output: Path, checkpoint: Path, remote_checkpoint: Path,
    endpoint_result: Path | None = None, endpoint_done: Path | None = None,
    endpoint_exit: Path | None = None, endpoint_release: Path | None = None,
    training_protocol: Path | None = None, remote_endpoint_root: Path | None = None,
    remote_source_release: Path = REMOTE / "evaluation-inputs-v1/original-source-release.json",
) -> dict[str, Any]:
    """Write a protocol exclusively; all endpoint paths are mandatory together."""
    if arm not in ("parent", "control", "sensitivity"):
        raise ValueError("invalid arm")
    if output.exists():
        raise FileExistsError(output)
    endpoint_paths = (endpoint_result, endpoint_done, endpoint_exit, endpoint_release, training_protocol)
    if arm == "parent" and any(path is not None for path in endpoint_paths):
        raise ValueError("parent cannot bind endpoint evidence")
    if arm != "parent" and any(path is None for path in endpoint_paths):
        raise ValueError("endpoint result, DONE, exit, release and protocol are required")
    capture = json.loads((HERE / "capture-protocol-v1.json").read_text())
    code_root = REMOTE / "evaluation-code-v2"
    inputs = {
        "checkpoint": binding(checkpoint, remote_checkpoint),
        "source_manifest": binding(OLD_LOCAL / "source/sources/manifest.json", OLD_REMOTE / "source/sources/manifest.json"),
        "source_done": binding(OLD_LOCAL / "source-DONE.json", OLD_REMOTE / "source-DONE.json"),
        "source_result": binding(OLD_LOCAL / "source/result.json", OLD_REMOTE / "source/result.json"),
        "source_exit": binding(OLD_LOCAL / "stage-source-result.json", OLD_REMOTE / "stage-source-result.json"),
        "source_release": binding(OLD_RELEASE, remote_source_release),
    }
    endpoint_data = None
    if arm != "parent":
        assert endpoint_result is not None
        assert endpoint_done is not None
        assert endpoint_exit is not None
        assert endpoint_release is not None
        assert training_protocol is not None
        if remote_endpoint_root is None:
            raise ValueError("remote endpoint root is required")
        inputs.update({
            "endpoint_result": binding(endpoint_result, remote_endpoint_root / "result.json"),
            "endpoint_done": binding(endpoint_done, remote_endpoint_root / "DONE.json"),
            "endpoint_exit": binding(endpoint_exit, remote_endpoint_root.with_suffix(".exit.json")),
            "endpoint_release": binding(endpoint_release, remote_endpoint_root.parent / f"{remote_endpoint_root.name}-release.json"),
            "training_protocol": binding(training_protocol, REMOTE / "training-plan-v1" / f"{arm}.json"),
        })
        endpoint_data = json.loads(endpoint_result.read_text())
        checkpoint_record = endpoint_data.get("checkpoint")
        if (
            endpoint_data.get("arm") != arm
            or endpoint_data.get("training_protocol_sha256")
            != inputs["training_protocol"]["sha256"]
            or endpoint_data.get("parent_checkpoint_sha256") != PARENT_SHA256
            or not isinstance(checkpoint_record, dict)
            or any(checkpoint_record.get(key) != inputs["checkpoint"][key]
                   for key in ("path", "bytes", "sha256"))
        ):
            raise ValueError("endpoint result and checkpoint binding differ")
    elif inputs["checkpoint"]["sha256"] != PARENT_SHA256:
        raise ValueError("parent checkpoint changed")
    protocol = {
        "schema": "paired-source-evaluation-protocol/v1", "arm": arm,
        "case_count": 32, "variants_per_case": 2, "evaluation_arms": 6,
        "expected_rows": 384, "timeout_seconds": 8100,
        "quality_certified": False, "promotion_allowed": False, "training_allowed": False,
        "output": str(REMOTE / f"evaluate-{arm}-v2"),
        "resource_limits": {"minimum_free_bytes": 64 << 30,
            "allocator_limit_bytes": 52 << 30, "observed_process_ceiling_bytes": 60 << 30,
            "disk_bytes": 30 << 30},
        "code": {
            "evaluation_driver": binding(HERE / "evaluation_driver.py", code_root / "evaluation_driver.py"),
            "pair_evaluate": binding(HERE / "pair_evaluate.py", code_root / "pair_evaluate.py"),
            "capture_driver": capture["code"]["capture_driver"],
            "launch": binding(HERE / "launch_evaluate.py", code_root / "launch_evaluate.py"),
        },
        "inputs": inputs, "base": capture["base"],
        "checkpoint_expectation": _expectation(arm, endpoint_data),
        "source_capture_plan_sha256": "a40275d148cc6b275260c31ae0e1b23c9fa53076639ed460eb1814908d711367",
        "all_six_arms_recomputed": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return protocol
