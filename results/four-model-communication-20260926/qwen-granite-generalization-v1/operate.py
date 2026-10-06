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
    "/home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1"
)


def transport() -> Any:
    path = ROOT.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
    ):
        raise RuntimeError("frozen upload transport changed")
    spec = importlib.util.spec_from_file_location("qwen_granite_upload_transport", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("frozen task transport unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"gh200": "192.222.58.253"})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/eval_phase.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
        "--validate-only",
    ]
    result = base._remote_command("gh200", argv, timeout=120)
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
            "transfer_controls",
            "fit_probe",
        ]
    )
    if (
        receipt.get("config_sha256") != config_sha
        or receipt.get("cpu_validation_passed") is not True
        or receipt.get("helpers") != expected
        or receipt.get("gpu_started") is not False
        or receipt.get("cases") != 64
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
    versions = json.loads(base._remote_python("gh200", version_script, []).stdout)
    if versions != expected_versions:
        raise ValueError("frozen runtime versions changed")
    receipt["runtime_versions"] = versions
    return receipt


def fresh_capacity(base: Any) -> dict[str, Any]:
    script = r"""
import fcntl,json,os,pathlib,subprocess,sys,time
uuid='GPU-6921986c-762e-7cca-b03f-abc354e13109';lock=pathlib.Path('/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock')
owners=[]
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
 p=[x.strip() for x in line.split(',')]
 if p and p[0]==uuid:owners.append({'pid':int(p[1]),'used_mib':int(p[2])})
gpu=None
for line in subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).splitlines():
 p=[x.strip() for x in line.split(',')]
 if p[0]==uuid:gpu={'uuid':p[0],'free_bytes':int(p[1])<<20,'total_bytes':int(p[2])<<20}
with lock.open('r') as f:
 st=os.fstat(f.fileno());fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f.fileno(),fcntl.LOCK_UN)
tasks=subprocess.check_output(['ps','-eo','pid=,args='],text=True)
tasks=[x for x in tasks.splitlines() if 'qwen-granite-generalization-v1' in x and 'ps -eo' not in x]
out={'schema':'qwen-granite-generalization-fresh-capacity/v1','unix':time.time(),'gpu':gpu,'owners':owners,'task_processes':tasks,'lock':{'device':st.st_dev,'inode':st.st_ino,'free':True},'old_protected_pid_present':pathlib.Path('/proc/25085').exists()}
if owners or tasks or out['old_protected_pid_present'] or (st.st_dev,st.st_ino)!=(64769,19190451) or gpu is None or gpu['free_bytes']<(50<<30):raise RuntimeError('fresh GH200 capacity/ownership gate failed')
print(json.dumps(out,sort_keys=True))
"""
    return json.loads(base._remote_python("gh200", script, []).stdout)


def validate_review(
    review: dict[str, Any],
    config_sha: str,
    manifest_sha: str,
    archive_sha: str,
    files: dict[str, Any],
) -> None:
    expected = {
        "schema": "qwen-granite-generalization-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_GENERALIZATION_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": files["eval_phase.py"]["sha256"],
        "launcher_sha256": files["launch_evaluation.py"]["sha256"],
        "comparator_sha256": files["compare_generalization.py"]["sha256"],
        "postprocessor_sha256": files["evaluate_generalization.py"]["sha256"],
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
        base.upload("gh200")
        return
    if args.action == "status":
        script = r"""
import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json'):
    p=root/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','cleanup.json'):
    p=run/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
for name in ('report.json','result.json'):
    p=run/name
    if p.is_file():
        report=json.loads(p.read_bytes()); out[name]={k:v for k,v in report.items() if k in ('classification','passed','cases','flags','projection','projections','cleanup')}
out['files']=[str(p.relative_to(root)) for p in sorted(root.rglob('*')) if p.is_file()]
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
    capacity = fresh_capacity(base)
    with (ROOT / "prelaunch-cpu-preflight-v1.json").open("x") as stream:
        json.dump(
            {"installed": installed, "driver": preflight, "fresh_capacity": capacity},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
    argv = [
        base.REMOTE_PYTHON,
        "-u",
        str(REMOTE / "code-v1/launch_evaluation.py"),
        "--config",
        str(config),
        "--config-sha256",
        config_sha,
    ]
    result = base._remote_command("gh200", argv, timeout=60)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
