"""Operator for the fixed TRAIN-only fit diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath("/home/ubuntu/model-mesh-20260926/qwen-granite-1536-train-fit-v1")
FLAGS = tuple(("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected"))


def transport() -> Any:
    path = ROOT.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab":
        raise RuntimeError("frozen upload transport changed")
    spec = importlib.util.spec_from_file_location("train_fit_upload_transport", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("frozen transport unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"gh200": "192.222.58.253"})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, claimed: str) -> dict[str, Any]:
    argv = [base.REMOTE_PYTHON, "-u", str(REMOTE / "code-v1/train_fit_phase.py"), "--config", str(config), "--config-sha256", claimed, "--output", str(REMOTE / "attempt-v1/run-v1"), "--validate-only"]
    try:
        result = base._remote_command("gh200", argv, timeout=120)
    except subprocess.CalledProcessError as error:
        raise RuntimeError("remote CPU preflight failed: " + str(error.stderr)) from error
    receipt = json.loads(result.stdout)
    expected_helpers = sorted(("continuation_scoring", "fit_probe", "mesh_adapter", "mesh_architectures", "mesh_rendering", "resource_guard", "roster_runtime", "selected_layer_training", "transfer_controls", "transfer_runtime"))
    if (
        receipt.get("schema") != "qwen-granite-1536-train-fit-cpu-validation/v1"
        or receipt.get("config_sha256") != claimed
        or receipt.get("cpu_validation_passed") is not True
        or receipt.get("gpu_started") is not False
        or receipt.get("training_cases_verified") != 64
        or receipt.get("dev_source_tensors_loaded") != 0
        or receipt.get("imported_helpers") != expected_helpers
        or receipt.get("torch_imported") is not True
        or receipt.get("cuda_initialized") is not False
        or any(receipt.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("actual remote CPU preflight failed")
    return receipt


def validate_review(review: dict[str, Any], config_sha: str, manifest_sha: str, archive_sha: str, files: dict[str, Any]) -> None:
    names = {"driver": "train_fit_phase.py", "launcher": "launch_evaluation.py", "collector": "collect_train_fit.py", "comparator": "compare_train_fit.py"}
    expected = {"schema": "qwen-granite-1536-train-fit-independent-readiness/v1", "verdict": "APPROVE_FIXED_TRAIN_FIT_RUN", "approved": True, "config_sha256": config_sha, "manifest_sha256": manifest_sha, "archive_sha256": archive_sha, **{key + "_sha256": files[name]["sha256"] for key, name in names.items()}, **{key: False for key in FLAGS}}
    if set(review) != set(expected) or review != expected:
        raise ValueError("exact independent readiness is missing")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("upload", "validate", "run", "status"))
    args = parser.parse_args()
    base = transport()
    if args.action == "upload":
        base.upload("gh200")
        return
    if args.action == "status":
        script = "import json,pathlib,sys; r=pathlib.Path(sys.argv[1]); read=lambda p: json.loads(p.read_bytes()) if p.is_file() else None; print(json.dumps({'run':(r/'run-v1').exists(),'failed':read(r/'run-v1/FAILED.json'),'complete':(r/'run-v1/WORK-COMPLETE.json').exists(),'launcher_error':read(r/'error.json'),'exit':read(r/'exit.json')}))"
        print(
            base._remote_python(
                "gh200", script, [str(REMOTE / "attempt-v1")]
            ).stdout.strip()
        )
        return
    manifest, manifest_sha, archive_sha, config_sha = base._local_bundle("gh200")
    installed = base._verify_remote("gh200", manifest_sha)
    config = REMOTE / "code-v1/protocol-gh200-v1.json"
    preflight = cpu_preflight(base, config, config_sha)
    if args.action == "validate":
        print(json.dumps({"installed": installed, "driver": preflight}, sort_keys=True))
        return
    review = json.loads((ROOT / "independent-readiness-v1.json").read_bytes())
    validate_review(review, config_sha, manifest_sha, archive_sha, manifest["files"])
    with (ROOT / "prelaunch-cpu-preflight-v1.json").open("x") as stream:
        json.dump({"installed": installed, "driver": preflight}, stream, indent=2, sort_keys=True)
        stream.write("\n")
    argv = [base.REMOTE_PYTHON, "-u", str(REMOTE / "code-v1/launch_evaluation.py"), "--config", str(config), "--config-sha256", config_sha]
    print(base._remote_command("gh200", argv, timeout=60).stdout.strip())


if __name__ == "__main__":
    main()
