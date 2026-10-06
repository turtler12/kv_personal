"""Local operator for the frozen four-probe H100 feasibility payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import types
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-allocator42-v1"
)
TRANSPORT_SHA256 = "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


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
    if hashlib.sha256(raw).hexdigest() != TRANSPORT_SHA256:
        raise RuntimeError("frozen upload transport changed")
    module = types.ModuleType("two_source_feasibility_transport")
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
        str(REMOTE / "code-v1/feasibility_phase.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
        "--output",
        str(REMOTE / "attempt-v1/run-v1"),
        "--validate-only",
    ]
    receipt = json.loads(base._remote_command("h100", argv, timeout=120).stdout)
    expected = {
        "schema": "olmo-granite-two-source-gate-feasibility-cpu-validation/v1",
        "config_sha256": config_sha,
        "cpu_validation_passed": True,
        "probes_verified": 4,
        "forward_backward_passes_planned": 8,
        "optimizer_steps_planned": 4,
        "unique_source_files_statted": 2,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(
            (
                "resource_guard",
                "roster_runtime",
                "mesh_architectures",
                "mesh_rendering",
                "continuation_scoring",
                "mesh_adapter",
                "objective_switch",
                "train_core",
                "transfer_runtime",
                "selected_layer_training",
                "fit_probe",
                "exact_zero_gate",
            )
        ),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }
    if receipt != expected:
        raise ValueError("actual remote CPU preflight failed")
    expected_versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    script = "import importlib.metadata,json\nnames=('torch','transformers','tokenizers','jinja2','MarkupSafe')\nprint(json.dumps({n:importlib.metadata.version(n) for n in names}))"
    versions = json.loads(base._remote_python("h100", script, []).stdout)
    if versions != expected_versions:
        raise ValueError("frozen runtime versions changed")
    return {**receipt, "runtime_versions": versions}


def validate_review(
    review: dict[str, Any],
    config_sha: str,
    manifest_sha: str,
    archive_sha: str,
    files: dict[str, Any],
) -> None:
    expected = {
        "schema": "olmo-granite-two-source-gate-feasibility-allocator42-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_ALLOCATOR42_FEASIBILITY",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": files["feasibility_phase.py"]["sha256"],
        "launcher_sha256": files["launch_feasibility.py"]["sha256"],
        "collector_sha256": files["collect_feasibility.py"]["sha256"],
        "code_review_sha256": files["code-review-v1.json"]["sha256"],
        "resource_amendment_sha256": files["feasibility-resource-amendment-v1.json"][
            "sha256"
        ],
        "amendment_review_sha256": files[
            "feasibility-resource-amendment-review-v1.json"
        ]["sha256"],
        "retry_amendment_sha256": files["retry-amendment-v1.json"]["sha256"],
        "previous_failure_sha256": files["previous-failure-evidence-v1.json"]["sha256"],
        "bit_preservation_amendment_sha256": files["BIT-PRESERVATION-AMENDMENT.md"][
            "sha256"
        ],
        "bit_preservation_approval_sha256": files[
            "bit-preservation-plan-review-v1.json"
        ]["sha256"],
        "bit_preservation_diagnostic_result_sha256": files[
            "bit-preservation-diagnostic-result.json"
        ]["sha256"],
        "bit_preservation_diagnostic_closure_sha256": files[
            "bit-preservation-diagnostic-closure.json"
        ]["sha256"],
        "bit_preservation_diagnostic_acceptance_sha256": files[
            "bit-preservation-diagnostic-acceptance.json"
        ]["sha256"],
        "memory_amendment_sha256": files["MEMORY-AMENDMENT.md"]["sha256"],
        "memory_approval_sha256": files["memory-plan-review-v1.json"]["sha256"],
        "memory_failure_sha256": files["memory-failure-evidence-v1.json"]["sha256"],
        "original_exact_zero_gate_sha256": files["original_exact_zero_gate.py"][
            "sha256"
        ],
        "exact_zero_gate_sha256": files["exact_zero_gate.py"]["sha256"],
        "allocator_amendment_sha256": files["ALLOCATOR-AMENDMENT.md"]["sha256"],
        "allocator_approval_sha256": files["allocator-plan-review-v1.json"]["sha256"],
        "allocator_failure_sha256": files["allocator-failure-evidence-v1.json"]["sha256"],
        "allocator_raw_failure_sha256": files[
            "allocator-raw-failure-response-v1.json"
        ]["sha256"],
        **FLAGS,
    }
    if set(review) != set(expected) or any(
        review.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("exact bundle independent readiness is missing")


def status_script() -> str:
    return r"""import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]);out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json','error.json'):
 p=root/name;out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','cleanup.json'):
 p=run/name;out[name]=json.loads(p.read_bytes()) if p.is_file() else None
out['result_exists']=(run/'result.json').is_file()
out['completed_probes']=len(list((run/'probes').glob('probe-*.json'))) if (run/'probes').is_dir() else 0
out['completed_cleanups']=len(list((run/'cleanups').glob('probe-*.json'))) if (run/'cleanups').is_dir() else 0
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines();print(json.dumps(out,sort_keys=True))"""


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
    validate_review(review, config_sha, manifest_sha, archive_sha, manifest["files"])
    preflight = cpu_preflight(base, config, config_sha)
    with (ROOT / "prelaunch-cpu-preflight-v1.json").open("x") as stream:
        json.dump(
            {"installed": installed, "driver": preflight},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
    result = base._remote_command(
        "h100",
        [
            base.REMOTE_PYTHON,
            "-u",
            str(REMOTE / "code-v1/launch_feasibility.py"),
            "--config",
            str(config),
            "--config-sha256",
            config_sha,
        ],
        timeout=60,
    )
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
