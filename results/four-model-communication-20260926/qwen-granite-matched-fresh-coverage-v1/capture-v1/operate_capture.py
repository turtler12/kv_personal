"""Local operator for the reviewed cache-supervision source capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import types
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-matched-fresh-coverage-v1/capture-v1"
)


def transport() -> Any:
    path = ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
    ):
        raise RuntimeError("frozen upload transport changed")
    module = types.ModuleType("repeat_pass_capture_transport")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"gh200": "192.222.58.253"})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    result = base._remote_command(
        "gh200",
        [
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
        ],
        timeout=120,
    )
    receipt = json.loads(result.stdout)
    expected_helpers = sorted(
        (
            "roster_runtime",
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "transfer_runtime",
            "fit_probe",
            "mesh_adapter",
            "selected_layer_training",
            "transfer_controls",
        )
    )
    expected = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-cpu-validation/v1",
        "config_sha256": config_sha,
        "cpu_validation_passed": True,
        "cases_verified": 1024,
        "reused_source_files_verified": 0,
        "imported_helpers": expected_helpers,
        "torch_imported": True,
        "cuda_initialized": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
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
    version_script = (
        "import importlib.metadata,json\n"
        'names=("torch","transformers","tokenizers","jinja2","MarkupSafe")\n'
        "print(json.dumps({n:importlib.metadata.version(n) for n in names}))"
    )
    versions = json.loads(base._remote_python("gh200", version_script, []).stdout)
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
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-independent-readiness/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": files["capture_phase.py"]["sha256"],
        "launcher_sha256": files["launch_capture.py"]["sha256"],
        "collector_sha256": files["collect_capture.py"]["sha256"],
        "data_acceptance_sha256": files["data-independent-acceptance-v1.json"][
            "sha256"
        ],
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    if set(review) != set(expected) or any(
        review.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("exact bundle independent readiness is missing")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("upload", "validate", "run", "status"))
    args = parser.parse_args()
    base = transport()
    if args.action == "upload":
        base.upload("gh200")
        return
    if args.action == "status":
        script = r"""
import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json','error.json'):
 p=root/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','source-cleanup.json'):
 p=run/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
out['result_exists']=(run/'result.json').is_file()
progress=run/'source/new-captures.jsonl'
out['new_captures_complete']=len(progress.read_text().splitlines()) if progress.is_file() else 0
out['captures_frozen']=(run/'source/SOURCE-CAPTURES-FROZEN.json').is_file()
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(out,sort_keys=True))
"""
        print(
            base._remote_python(
                "gh200", script, [str(REMOTE / "attempt-v1")]
            ).stdout.strip()
        )
        return
    manifest, manifest_sha, archive_sha, config_sha = base._local_bundle("gh200")
    installed = base._verify_remote("gh200", manifest_sha)
    config = REMOTE / "code-v1/protocol-gh200-v1.json"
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
    result = base._remote_command(
        "gh200",
        [
            base.REMOTE_PYTHON,
            "-u",
            str(REMOTE / "code-v1/launch_capture.py"),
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
