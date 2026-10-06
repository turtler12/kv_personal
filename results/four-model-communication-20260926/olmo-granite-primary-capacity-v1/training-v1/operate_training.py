"""Local operator reusing the frozen, hash-checked task upload transport.

The prospective plan review approves scientific scope only. GPU dispatch also
requires a separate, immutable local independent-readiness receipt binding the
exact config, manifest, archive, driver and launcher. ``run`` checks that receipt
and repeats actual remote CPU validation before invoking the bound launcher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import os
import stat
from pathlib import Path, PurePosixPath
import sys
import types
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/training-v1"
)


def _verified_bytes(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("frozen upload transport is not regular")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError("frozen upload transport changed during read")
        return raw
    finally:
        os.close(descriptor)


def transport() -> Any:
    path = ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    raw = _verified_bytes(path)
    if (
        hashlib.sha256(raw).hexdigest()
        != "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
    ):
        raise RuntimeError("frozen upload transport changed")
    module = types.ModuleType("olmo_primary_capacity_paired_training_transport")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"h100": "192.222.52.111"})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/training_phase.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
        "--output",
        str(REMOTE / "attempt-v1/run-v1"),
        "--validate-only",
    ]
    try:
        result = base._remote_command("h100", argv, timeout=120)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "remote CPU preflight failed: " + str(error.stderr)
        ) from error
    receipt = json.loads(result.stdout)
    expected = sorted(
        [
            "continuation_scoring",
            "mesh_architectures",
            "mesh_rendering",
            "resource_guard",
            "roster_runtime",
            "transfer_runtime",
            "mesh_adapter",
            "selected_layer_training",
            "objective_switch",
            "train_core",
            "fit_probe",
            "exact_zero_gate",
            "predecessor_phase",
            "primary_capacity_adapter",
        ]
    )
    receipt_keys = {
        "schema",
        "config_sha256",
        "cpu_validation_passed",
        "torch_imported",
        "cuda_initialized",
        "arms_verified",
        "total_updates_planned",
        "unique_source_files_statted",
        "initialized_checkpoint_files_statted",
        "seeded_control_files_statted",
        "tensor_values_loaded",
        "gpu_started",
        "imported_helpers",
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    }
    if (
        set(receipt) != receipt_keys
        or receipt.get("schema")
        != "olmo-granite-primary-capacity-paired-training-cpu-validation/v1"
        or receipt.get("config_sha256") != config_sha
        or receipt.get("cpu_validation_passed") is not True
        or receipt.get("imported_helpers") != expected
        or receipt.get("arms_verified") != 2
        or receipt.get("total_updates_planned") != 4096
        or receipt.get("unique_source_files_statted") != 2048
        or receipt.get("initialized_checkpoint_files_statted") != 1
        or receipt.get("seeded_control_files_statted") != 1
        or type(receipt.get("tensor_values_loaded")) is not int
        or receipt.get("tensor_values_loaded") != 0
        or receipt.get("gpu_started") is not False
        or any(
            receipt.get(key) is not False
            for key in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        )
        or receipt.get("torch_imported") is not True
        or receipt.get("cuda_initialized") is not False
    ):
        raise ValueError("actual remote CPU preflight failed")
    expected_versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    version_script = (
        "import importlib.metadata,json\n"
        'names=("torch","transformers","tokenizers","jinja2","MarkupSafe")\n'
        "print(json.dumps({n:importlib.metadata.version(n) for n in names}))"
    )
    versions = json.loads(base._remote_python("h100", version_script, []).stdout)
    if versions != expected_versions:
        raise ValueError("frozen runtime versions changed")
    receipt["runtime_versions"] = versions
    return receipt


def validate_review(
    review: dict[str, Any],
    config_sha: str,
    manifest_sha: str,
    archive_sha: str,
    files: dict[str, Any],
    config: dict[str, Any],
) -> None:
    expected = {
        "schema": "olmo-granite-primary-capacity-paired-training-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": files["training_phase.py"]["sha256"],
        "launcher_sha256": files["launch_training.py"]["sha256"],
        "collector_sha256": files["collect_training.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "proposal_review_sha256": config["proposal_review"]["sha256"],
        "serialization_bound_review_sha256": config["serialization_bound_review"][
            "sha256"
        ],
        "adapter_review_sha256": config["adapter_review"]["sha256"],
        "feasibility_acceptance_sha256": files["feasibility-acceptance.json"]["sha256"],
        "feasibility_result_sha256": files["feasibility-result.json"]["sha256"],
        "feasibility_physical_closure_sha256": files[
            "feasibility-physical-closure.json"
        ]["sha256"],
        "predecessor_config_sha256": files["predecessor-config.json"]["sha256"],
        "primary_capacity_adapter_sha256": config["primary_capacity_adapter"]["sha256"],
        **{
            key: False
            for key in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        },
    }
    if set(review) != set(expected) or any(
        review.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("exact bundle independent readiness is missing")


def status_script() -> str:
    return r"""
import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json'):
    p=root/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','cleanup.json'):
    p=run/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
for name in ('result.json',):
    p=run/name
    if p.is_file():
        report=json.loads(p.read_bytes()); out[name]={k:v for k,v in report.items() if k in ('arms','total_updates','optimizer_steps','strict_zero_cleanups','endpoints_written','quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')}
arm_names=('fixed_primary_control','independent_rank64_treatment')
out['arm_updates']={name:sum(1 for _ in (run/name/'updates.jsonl').open('rb')) if (run/name/'updates.jsonl').is_file() else 0 for name in arm_names}
out['endpoint_files']=sum(len(list((run/name).glob('adapter-endpoint-*.pt'))) for name in arm_names if (run/name).is_dir())
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(out,sort_keys=True))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("upload", "validate", "run", "status"))
    args = parser.parse_args()
    base = transport()
    if args.action == "upload":
        base.upload("h100")
        return
    if args.action == "status":
        print(
            base._remote_python(
                "h100", status_script(), [str(REMOTE / "attempt-v1")]
            ).stdout.strip()
        )
        return
    manifest, manifest_sha, archive_sha, config_sha = base._local_bundle("h100")
    installed = base._verify_remote("h100", manifest_sha)
    config = REMOTE / "code-v1/protocol-h100-v1.json"
    if args.action == "validate":
        print(
            json.dumps(
                {
                    "installed": installed,
                    "driver": cpu_preflight(base, config, config_sha),
                },
                sort_keys=True,
            )
        )
        return
    review = json.loads(_verified_bytes(ROOT / "independent-readiness-v1.json"))
    local_config = json.loads(_verified_bytes(ROOT / "protocol-h100-v1.json"))
    validate_review(
        review,
        config_sha,
        manifest_sha,
        archive_sha,
        manifest["files"],
        local_config,
    )
    preflight = cpu_preflight(base, config, config_sha)
    with (ROOT / "prelaunch-cpu-preflight-v1.json").open("x") as stream:
        json.dump(
            {"installed": installed, "driver": preflight},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/launch_training.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
    ]
    result = base._remote_command("h100", argv, timeout=60)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
