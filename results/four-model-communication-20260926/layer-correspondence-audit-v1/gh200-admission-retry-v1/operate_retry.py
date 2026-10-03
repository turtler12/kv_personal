"""Install and later validate/run the one-field GH200 audit admission retry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
from typing import Any

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
HOST = "192.222.58.253"
REMOTE_ROOT = PurePosixPath("/home/ubuntu/model-mesh-20260926/layer-correspondence-audit-v1")
REMOTE_CODE = REMOTE_ROOT / "code-v1"
REMOTE_STAGE = REMOTE_ROOT / "gh200-admission-retry-v1"
REMOTE_PROTOCOL = REMOTE_CODE / "protocol-gh200-admission-retry-v1.json"
REMOTE_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
SSH = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2")
PROTECTED_PID = 25085
MINIMUM_FREE_BYTES = 53_687_091_200


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def local_closure() -> dict[str, Any]:
    original_path = BASE / "protocol-gh200-v1.json"
    retry_path = HERE / "protocol-gh200-v1.json"
    original, retry = read(original_path), read(retry_path)
    changed = {key for key in set(original) | set(retry) if original.get(key) != retry.get(key)}
    if changed != {"output"}:
        raise ValueError(f"retry protocol changed fields other than output: {sorted(changed)}")
    if retry["output"] != str(REMOTE_ROOT / "attempt-v2/gh200/run-v1"):
        raise ValueError("retry output path changed")
    if (
        retry.get("host") != HOST
        or retry.get("worker") != "gh200"
        or retry.get("protected_pid") != PROTECTED_PID
        or retry.get("minimum_free_bytes") != MINIMUM_FREE_BYTES
        or retry.get("lock") != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
    ):
        raise ValueError("GH200 admission identity changed")
    manifest = read(BASE / "upload-manifest-v1.json")
    files = manifest.get("files")
    if (
        manifest.get("schema") != "layer-audit-upload/v1"
        or manifest.get("remote_directory") != str(REMOTE_CODE)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or len(files) != 12
    ):
        raise ValueError("original upload manifest changed")
    for name, binding in files.items():
        path = BASE / "upload-v1" / name
        if (
            not path.is_file() or path.is_symlink()
            or binding != {"path": str(REMOTE_CODE / name), "bytes": path.stat().st_size,
                           "sha256": sha(path)}
        ):
            raise ValueError(f"original staged binding changed: {name}")
    diff = read(HERE / "protocol-diff-v1.json")
    if (
        diff.get("source_protocol", {}).get("sha256") != sha(original_path)
        or diff.get("retry_protocol", {}).get("sha256") != sha(retry_path)
        or diff.get("changed_fields") != {
            "output": {"before": original["output"], "after": retry["output"]}
        }
        or diff.get("science_changed") is not False
        or diff.get("resource_limits_changed") is not False
        or diff.get("thresholds_reduced") is not False
    ):
        raise ValueError("retry diff evidence changed")
    return {"protocol_sha256": sha(retry_path), "manifest": manifest,
            "manifest_sha256": sha(BASE / "upload-manifest-v1.json")}


def remote(argv: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    command = " ".join(shlex.quote(value) for value in argv)
    return subprocess.run(["ssh", *SSH, f"ubuntu@{HOST}", command], check=True,
                          capture_output=True, text=True, timeout=timeout)


def remote_python(script: str, args: list[str], *, timeout: int = 300) -> dict[str, Any]:
    result = remote([REMOTE_PYTHON, "-c", script, *args], timeout=timeout)
    return json.loads(result.stdout)


VERIFY_INSTALLED = r'''
import hashlib,json,pathlib,sys
manifest=pathlib.Path(sys.argv[1]); code=pathlib.Path(sys.argv[2]); wanted=sys.argv[3]
if not manifest.is_file() or manifest.is_symlink(): raise RuntimeError("manifest missing")
if hashlib.sha256(manifest.read_bytes()).hexdigest()!=wanted: raise RuntimeError("manifest hash changed")
m=json.loads(manifest.read_text()); files=m.get("files")
if not isinstance(files,dict) or len(files)!=12: raise RuntimeError("manifest inventory changed")
for name,b in files.items():
 p=code/name
 observed={"path":str(p),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
 if not p.is_file() or p.is_symlink() or b!=observed: raise RuntimeError("installed binding changed: "+name)
print(json.dumps({"files":len(files),"verified":True},sort_keys=True))
'''

ADMISSION = r'''
import fcntl,json,os,pathlib,subprocess,sys
protocol=json.loads(pathlib.Path(sys.argv[1]).read_text()); own=os.getpid()
output=pathlib.Path(protocol["output"])
if output.exists() or output.parent.exists(): raise RuntimeError("retry output is not fresh")
lock=pathlib.Path(protocol["lock"]["path"]); stream=lock.open("r+"); st=os.fstat(stream.fileno())
if (st.st_dev,st.st_ino)!=(protocol["lock"]["device"],protocol["lock"]["inode"]): raise RuntimeError("lock identity changed")
fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
ps=subprocess.run(["ps","-eo","pid=,args="],capture_output=True,text=True,check=True).stdout.splitlines()
blocked=[]
for line in ps:
 parts=line.strip().split(None,1)
 if len(parts)!=2 or int(parts[0])==own: continue
 if any(token in parts[1] for token in ("audit_driver.py","queue_job.py","verify_remote_completion.py")) and "layer-correspondence-audit-v1" in parts[1]: blocked.append(line.strip())
if blocked: raise RuntimeError("prior audit process or verifier present")
query=subprocess.run(["nvidia-smi","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True).stdout.splitlines()
gpus={line.split(",")[0].strip():int(line.split(",")[1].strip())*1024*1024 for line in query}
free=gpus.get(protocol["gpu_uuid"])
if free is None or free<protocol["minimum_free_bytes"]: raise RuntimeError("original 50 GiB admission floor not met")
apps=subprocess.run(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_gpu_memory","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True).stdout.splitlines()
owners=[]
for line in apps:
 pid,gpu,used=[x.strip() for x in line.split(",")]
 if gpu==protocol["gpu_uuid"]: owners.append({"pid":int(pid),"used_mib":int(used)})
if {row["pid"] for row in owners}!={protocol["protected_pid"]}: raise RuntimeError("GPU owners differ from protected service only")
print(json.dumps({"admission_passed":True,"fresh_output":True,"free_bytes":free,"gpu_owners":owners,"lock_device":st.st_dev,"lock_inode":st.st_ino,"prior_processes":blocked},sort_keys=True))
'''


def verify_installed(closure: dict[str, Any]) -> dict[str, Any]:
    return remote_python(VERIFY_INSTALLED, [str(REMOTE_ROOT / "upload-manifest-v1.json"),
                                            str(REMOTE_CODE), closure["manifest_sha256"]])


def validate_admission(value: dict[str, Any]) -> dict[str, Any]:
    owners = value.get("gpu_owners")
    if (
        value.get("admission_passed") is not True
        or value.get("fresh_output") is not True
        or value.get("free_bytes", -1) < MINIMUM_FREE_BYTES
        or not isinstance(owners, list)
        or len(owners) != 1
        or not isinstance(owners[0], dict)
        or owners[0].get("pid") != PROTECTED_PID
        or value.get("lock_device") != 64769
        or value.get("lock_inode") != 19190451
        or value.get("prior_processes") != []
    ):
        raise ValueError("fresh GH200 admission evidence changed")
    used = owners[0].get("used_mib")
    if isinstance(used, bool) or not isinstance(used, int) or used < 0:
        raise ValueError("protected service memory evidence changed")
    return value


def install() -> None:
    closure = local_closure()
    verify_installed(closure)
    remote_python(
        "import pathlib,sys; pathlib.Path(sys.argv[1]).mkdir(exist_ok=False); print('{}')",
        [str(REMOTE_STAGE)],
    )
    subprocess.run(["scp", *SSH, str(HERE / "protocol-gh200-v1.json"),
                    f"ubuntu@{HOST}:{REMOTE_STAGE}/protocol-gh200-v1.json"],
                   check=True, timeout=120)
    receipt = remote_python(
        """import hashlib,json,os,pathlib,sys
src=pathlib.Path(sys.argv[1]); dst=pathlib.Path(sys.argv[2]); wanted=sys.argv[3]
if not src.is_file() or src.is_symlink() or hashlib.sha256(src.read_bytes()).hexdigest()!=wanted: raise RuntimeError('retry protocol transfer changed')
os.link(src,dst)
print(json.dumps({'installed':True,'path':str(dst),'sha256':wanted},sort_keys=True))""",
        [str(REMOTE_STAGE / "protocol-gh200-v1.json"), str(REMOTE_PROTOCOL),
         closure["protocol_sha256"]],
    )
    print(json.dumps(receipt, sort_keys=True))


def _verify_retry(closure: dict[str, Any]) -> None:
    remote_python(
        """import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]); wanted=sys.argv[2]
if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=wanted: raise RuntimeError('installed retry protocol changed')
print(json.dumps({'protocol_verified':True},sort_keys=True))""",
        [str(REMOTE_PROTOCOL), closure["protocol_sha256"]],
    )


def validate() -> None:
    closure = local_closure()
    verify_installed(closure)
    _verify_retry(closure)
    admission = validate_admission(remote_python(ADMISSION, [str(REMOTE_PROTOCOL)]))
    result = remote([REMOTE_PYTHON, "-u", str(REMOTE_CODE / "audit_driver.py"),
                     "--protocol", str(REMOTE_PROTOCOL), "--sha256",
                     closure["protocol_sha256"], "--validate-only"], timeout=300)
    print(json.dumps({"admission": admission, "driver": json.loads(result.stdout)}, sort_keys=True))


def run() -> None:
    closure = local_closure()
    verify_installed(closure)
    _verify_retry(closure)
    receipt_path = HERE / "launch-readiness-v1.json"
    receipt = read(receipt_path)
    if (
        receipt.get("schema") != "layer-correspondence-audit-gh200-admission-retry-readiness/v1"
        or receipt.get("verdict") != "APPROVE_ADMISSION_RETRY"
        or receipt.get("protocol_sha256") != closure["protocol_sha256"]
        or receipt.get("operator_sha256") != sha(Path(__file__))
    ):
        raise ValueError("independent launch-readiness receipt changed")
    remote([REMOTE_PYTHON, "-u", str(REMOTE_CODE / "audit_driver.py"), "--protocol",
            str(REMOTE_PROTOCOL), "--sha256", closure["protocol_sha256"],
            "--validate-only"], timeout=300)
    validate_admission(remote_python(ADMISSION, [str(REMOTE_PROTOCOL)]))
    result = remote([REMOTE_PYTHON, "-u", str(REMOTE_CODE / "queue_job.py"),
                     "--protocol", str(REMOTE_PROTOCOL), "--sha256",
                     closure["protocol_sha256"]], timeout=120)
    print(result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("install", "validate", "run"))
    args = parser.parse_args()
    globals()[args.action]()


if __name__ == "__main__":
    main()
