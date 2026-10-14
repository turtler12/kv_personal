#!/usr/bin/env python3
"""Install one reviewed public-text evaluator bundle and run CPU-only preflight.

This command never launches evaluation, reads scientific cases, or transfers
model/checkpoint tensors. A failed exclusive source namespace is preserved.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any


HOST = "ubuntu@82.70.210.241"
ROOT = "/home/ubuntu/cross-family-long-context-training-20261009"
NAMESPACE = "evaluation-src-v2"
APPROVAL_SHA256 = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def reviewed_payload(path: Path, expected_payload_sha256: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular reviewed deployment payload required")
    body = path.read_bytes()
    if len(expected_payload_sha256) != 64 or digest(body) != expected_payload_sha256:
        raise ValueError("externally reviewed deployment payload digest differs")
    payload = json.loads(body)
    if payload.get("namespace") != NAMESPACE or payload.get("root") != ROOT:
        raise ValueError("only the new fixed evaluator source namespace is admitted")
    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("explicit public source inventory is required")
    manifest_body = files.get("source-manifest.json")
    if (not isinstance(manifest_body, str)
            or digest(manifest_body.encode()) != payload.get("source_manifest_sha256")):
        raise ValueError("source manifest bytes differ")
    manifest = json.loads(manifest_body)
    if (manifest.get("version") != NAMESPACE
            or set(files) != set(manifest.get("files", {})) | {"source-manifest.json"}):
        raise ValueError("source closure differs")
    for name, text in files.items():
        relative = Path(name)
        if (not isinstance(text, str) or relative.is_absolute() or ".." in relative.parts
                or relative.as_posix() != name
                or (relative.suffix not in {".py", ".json"} and name != "NUMERICAL-METHOD-v2.md")
                or "private" in relative.parts):
            raise ValueError("only canonical public Python/JSON source text is admitted")
        if name != "source-manifest.json" and digest(text.encode()) != manifest["files"][name]:
            raise ValueError("source file digest differs")
        if relative.suffix == ".py":
            ast.parse(text, filename=name)
        elif relative.suffix == ".json":
            json.loads(text)
    return payload


REMOTE_SCRIPT = r'''
import ast, hashlib, json, os, pathlib, subprocess, sys, time
sys.dont_write_bytecode = True
p = json.load(sys.stdin)
r = pathlib.Path('/home/ubuntu/cross-family-long-context-training-20261009')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value):
    with path.open('xb') as stream: stream.write(value)
    path.chmod(0o400)
def write_json(path, value):
    write(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())
assert sha(pathlib.Path('/etc/machine-id')) == '897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert sha(r/'selected-parent-v1/USER-APPROVAL.json') == 'ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d'
assert p['namespace'] == 'evaluation-src-v2' and p['root'] == str(r)
source = r / p['namespace']
reservation = r / 'evaluation-source-deployment-reserved-v2.json'
preflight = r / 'evaluation-source-preflight-v2.json'
done = r / 'evaluation-source-deployment-v2.json'
failure = r / 'evaluation-source-deployment-failed-v2.json'
for path in (source, reservation, preflight, done, failure):
    assert not path.exists() and not path.is_symlink(), 'Existing immutable namespace: '+str(path)
files = p['files']
manifest_text = files['source-manifest.json']
assert hashlib.sha256(manifest_text.encode()).hexdigest() == p['source_manifest_sha256']
manifest = json.loads(manifest_text)
assert manifest['version'] == 'evaluation-src-v2'
assert set(files) == set(manifest['files']) | {'source-manifest.json'}
for name, text in files.items():
    relative = pathlib.Path(name)
    assert isinstance(text,str) and not relative.is_absolute() and '..' not in relative.parts
    assert relative.as_posix() == name and 'private' not in relative.parts
    assert relative.suffix in ('.py','.json') or name == 'NUMERICAL-METHOD-v2.md'
    if name != 'source-manifest.json':
        assert hashlib.sha256(text.encode()).hexdigest() == manifest['files'][name]
    if relative.suffix == '.py': ast.parse(text,filename=name)
    elif relative.suffix == '.json': json.loads(text)
write_json(reservation, {'schema':'evaluation-source-deployment/v2','started_at':time.time(),
    'source_manifest_sha256':p['source_manifest_sha256'],'source_files':len(manifest['files']),
    'source_text_only':True,'scientific_cases_read':False,'gpu_work_launched':False})
try:
    source.mkdir(mode=0o700)
    for name, text in files.items():
        path=source/name
        path.parent.mkdir(parents=True,exist_ok=True)
        write(path,text.encode())
    assert sha(source/'source-manifest.json') == p['source_manifest_sha256']
    for name, expected in manifest['files'].items(): assert sha(source/name) == expected
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','USE_TF':'0','USE_FLAX':'0',
        'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
        'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True',
        'PYTHONPATH':str(source)+os.pathsep+str(source/'research')}
    code = """import json, pathlib, sys
import evaluation_host_admission_v2 as host
import run_evaluation_campaign_v2
import run_final_evaluation_v2
import audit_evaluation_stage_v2
import audit_final_evaluation_stage_v2
manifest=pathlib.Path(sys.argv[1])
files=host.verify_source_bundle(manifest,sys.argv[2])
host.training.verify_runtime_versions()
host.adapter.verify_pre_cuda_method()
host.rows.load_policy()
assert not host.torch.cuda.is_initialized()
print(json.dumps({'status':'cpu_imports_and_source_closure_passed','source_files':len(files),
 'cuda_initialized':False,'scientific_cases_read':False,'training_admission_claimed':False,
 'gpu_work_launched':False},sort_keys=True))
"""
    result=subprocess.run([str(r/'runtime-v3/bin/python'),'-c',code,
        str(source/'source-manifest.json'),p['source_manifest_sha256']],
        cwd=source,env=env,capture_output=True,text=True)
    evidence={'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr,
        'source_manifest_sha256':p['source_manifest_sha256'],'cuda_visible_devices':'',
        'scientific_cases_read':False,'gpu_work_launched':False}
    write_json(preflight,evidence)
    assert result.returncode == 0, 'CPU source/import preflight failed; see preserved receipt'
    checked=json.loads(result.stdout)
    assert checked['status'] == 'cpu_imports_and_source_closure_passed'
    assert checked['cuda_initialized'] is False and checked['scientific_cases_read'] is False
    for name, expected in manifest['files'].items(): assert sha(source/name) == expected
    assert {str(x.relative_to(source)) for x in source.rglob('*') if x.is_file() or x.is_symlink()} == set(files)
    receipt={'schema':'evaluation-source-deployment/v2','status':'source_installed_cpu_preflight_passed',
        'finished_at':time.time(),'source_manifest_sha256':p['source_manifest_sha256'],
        'reservation_sha256':sha(reservation),'preflight_sha256':sha(preflight),
        'source_files':len(manifest['files']),'scientific_cases_read':False,'gpu_work_launched':False}
    write_json(done,receipt)
    print(json.dumps({'receipt':receipt,'receipt_sha256':sha(done),'preflight':evidence},sort_keys=True))
except BaseException as error:
    write_json(failure,{'schema':'evaluation-source-deployment/v2','status':'failed','failed_at':time.time(),
        'error_type':type(error).__name__,'error_sha256':hashlib.sha256(str(error).encode()).hexdigest(),
        'partial_source_preserved':True,'gpu_work_launched':False,'scientific_cases_read':False})
    raise
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--expected-payload-sha256", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists() or args.receipt.is_symlink():
        raise ValueError("new local receipt path required; never repeat a deployment")
    payload = reviewed_payload(args.payload, args.expected_payload_sha256)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
               "python3 -c " + shlex.quote(REMOTE_SCRIPT)]
    result = subprocess.run(command, input=json.dumps(payload).encode(), capture_output=True)
    if result.returncode:
        print(result.stdout.decode())
        print(result.stderr.decode())
        raise SystemExit(result.returncode)
    value = json.loads(result.stdout)
    receipt = (json.dumps(value["receipt"], sort_keys=True, indent=2) + "\n").encode()
    if digest(receipt) != value["receipt_sha256"]:
        raise ValueError("returned deployment receipt bytes differ")
    with args.receipt.open("xb") as stream:
        stream.write(receipt)
    print(json.dumps(value, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
