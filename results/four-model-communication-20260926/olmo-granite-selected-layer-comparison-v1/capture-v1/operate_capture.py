"""Local operator reusing the frozen, hash-checked task upload transport."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/capture-v1"
)


def transport() -> Any:
    path = ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
    ):
        raise RuntimeError("frozen upload transport changed")
    spec = importlib.util.spec_from_file_location("olmo_upload_transport", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("frozen task transport unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"h100": "192.222.52.111"})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/capture_phase.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
        "--output",
        str(REMOTE / "attempt-v1/run-v1"),
        "--validate-only",
    ]
    result = base._remote_command("h100", argv, timeout=120)
    receipt = json.loads(result.stdout)
    expected = sorted(
        [
            "continuation_scoring",
            "mesh_architectures",
            "mesh_rendering",
            "resource_guard",
            "roster_runtime",
            "transfer_runtime",
        ]
    )
    if (
        receipt.get("config_sha256") != config_sha
        or receipt.get("cpu_validation_passed") is not True
        or receipt.get("imported_helpers") != expected
        or receipt.get("reused_source_files_verified") != 0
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
) -> None:
    expected = {
        "schema": "olmo-granite-selected-layer-source-capture-independent-readiness/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": files["capture_phase.py"]["sha256"],
        "launcher_sha256": files["launch_capture.py"]["sha256"],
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
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError("exact bundle independent readiness is missing")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("upload", "validate", "run", "status"))
    args = parser.parse_args()
    base = transport()
    if args.action == "upload":
        base.upload("h100")
        return
    if args.action == "status":
        script = r"""
import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json'):
    p=root/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','source-cleanup.json'):
    p=run/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
for name in ('report.json','result.json'):
    p=run/name
    if p.is_file():
        report=json.loads(p.read_bytes()); out[name]={k:v for k,v in report.items() if k in ('classification','passed','cases','flags','projection','projections','cleanup')}
progress=run/'source/new-captures.jsonl'
if progress.is_file():
    rows=progress.read_text().splitlines();out['new_captures_complete']=len(rows)
    out['latest_capture']=json.loads(rows[-1])['case_id'] if rows else None
else:out['new_captures_complete']=0
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(out,sort_keys=True))
"""
        print(
            base._remote_python(
                "h100", script, [str(REMOTE / "attempt-v1")]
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
    review = json.loads((ROOT / "independent-readiness-v1.json").read_bytes())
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
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/launch_capture.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
    ]
    result = base._remote_command("h100", argv, timeout=60)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
