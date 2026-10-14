#!/usr/bin/env python3
"""Deploy one immutable public-tiny VJP numerical qualification, under nine leases."""

from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

LOCAL = Path(__file__).resolve().parent
HOST = "ubuntu@82.70.210.241"
ROOT = "/home/ubuntu/cross-family-long-context-training-20261009"
BASE_MANIFEST = "5f6508a21c6e254b5b868d1c2488bca94a83bdd43e9574bcc905bf8c9d5ef2d6"
APPROVAL_SHA = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"
RUNTIME_SHA: str | None = "1ff3a2a165135dbf07d155b8a3bac1a1a6b3db58495447f9feee2b222e2ed70a"
RUNNER_SHA: str | None = "80d1aeee49d24081624e43c960e667ab662c3ff5452703b6aa5555700336814f"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def make_payload() -> dict:
    if RUNTIME_SHA is None or RUNNER_SHA is None:
        raise ValueError("Reviewed VJP source pins remain unresolved")
    previous = json.loads(
        (LOCAL / "public-capacity-src-v7-deployment.json").read_bytes()
    )
    assert previous["source_manifest_sha256"] == BASE_MANIFEST
    assert digest(previous["files"]["source-manifest.json"].encode()) == BASE_MANIFEST
    manifest = json.loads(previous["files"]["source-manifest.json"])
    assert set(previous["files"]) == set(manifest["files"]) | {"source-manifest.json"}
    files = {name: previous["files"][name] for name in manifest["files"]}
    for name, expected in manifest["files"].items():
        assert digest(files[name].encode()) == expected
    for name in (
        "long_context_runtime_v7.py",
        "test_long_context_runtime_v7.py",
        "vjp_qualification_runner_v1.py",
        "test_vjp_qualification_runner_v1.py",
    ):
        assert name not in files
        files[name] = (LOCAL / name).read_text()
    assert digest(files["long_context_runtime_v7.py"].encode()) == RUNTIME_SHA
    assert digest(files["vjp_qualification_runner_v1.py"].encode()) == RUNNER_SHA
    for name, body in files.items():
        if name.endswith(".py"):
            ast.parse(body, filename=name)
    new = {
        "version": "vjp-qualification-src-v1",
        "files": {name: digest(body.encode()) for name, body in sorted(files.items())},
    }
    files["source-manifest.json"] = json.dumps(new, indent=2, sort_keys=True) + "\n"
    assert (
        digest((LOCAL / "user-start-all-approval-v1.json").read_bytes()) == APPROVAL_SHA
    )
    preserved = json.loads(
        (LOCAL / "capacity-v7-failure-evidence-v1/RETRIEVAL.json").read_bytes()
    )["files"]
    return {
        "root": ROOT,
        "namespace": new["version"],
        "files": files,
        "source_manifest_sha256": digest(files["source-manifest.json"].encode()),
        "preserved_metadata_sha256": preserved,
        "approval_sha256": APPROVAL_SHA,
        "deploy_script_sha256": digest(Path(__file__).read_bytes()),
    }


REMOTE = r"""
import ast,hashlib,importlib.util,json,os,pathlib,subprocess,sys,time
sys.dont_write_bytecode=True
p=json.load(sys.stdin);r=pathlib.Path(p['root'])
assert str(r)=='/home/ubuntu/cross-family-long-context-training-20261009'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,body):
 with path.open('xb') as stream:stream.write(body)
 path.chmod(0o400)
def write_json(path,value):write(path,(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
assert sha(pathlib.Path('/etc/machine-id'))=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert sha(r/'selected-parent-v1/USER-APPROVAL.json')==p['approval_sha256']
for rel,expected in p['preserved_metadata_sha256'].items():assert sha(r/rel)==expected
for pid in (52258,52263,53524,55464,55469,57658,58700,59616,59621,60973,60978,61435):
 assert not pathlib.Path('/proc',str(pid)).exists(),'Prior PID still exists'
assert json.loads((r/'pending-training-controller-v2/FAILED.json').read_bytes())['gpu_launch_receipt_exists'] is False
s=r/p['namespace'];out=r/'vjp-qualification-v1';sup=r/'vjp-qualification-supervisor-v1'
phase=r/'vjp-qualification-phases-v1.json';reservation=r/'vjp-qualification-deployment-reserved-v1.json'
receipt=r/'vjp-qualification-launch-v1.json';log_path=r/'vjp-qualification-supervisor-v1.log'
prelaunch=r/'vjp-qualification-prelaunch-v1.json'
for path in (s,out,sup,phase,reservation,receipt,log_path,prelaunch,r/'mapper-training-launch-v2.json',r/'mapper-training-v2'):
 assert not path.exists() and not path.is_symlink(),'Existing namespace: '+str(path)
files=p['files'];assert hashlib.sha256(files['source-manifest.json'].encode()).hexdigest()==p['source_manifest_sha256']
manifest=json.loads(files['source-manifest.json']);assert set(files)==set(manifest['files'])|{'source-manifest.json'}
for name,expected in manifest['files'].items():
 rel=pathlib.Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 assert hashlib.sha256(files[name].encode()).hexdigest()==expected
 if name.endswith('.py'):ast.parse(files[name],filename=name)
old=r/'public-capacity-src-v7/gpu_lease_supervisor.py';assert sha(old)==manifest['files']['gpu_lease_supervisor.py']
spec=importlib.util.spec_from_file_location('supervisor',old);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def inventory():
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 module.verify_gpu_rows(rows,apps)
 return {'time':time.time(),'gpus':rows,'processes':apps}
initial=inventory()
write_json(reservation,{'schema':'vjp-qualification-deployment/v1','started':time.time(),
 'source_manifest_sha256':p['source_manifest_sha256'],'approval_sha256':p['approval_sha256'],
 'preserved_metadata_sha256':p['preserved_metadata_sha256'],'deploy_script_sha256':p['deploy_script_sha256'],
 'parent_checkpoint_loaded':False,'experiment_split_read':False,'training_admitted':False})
s.mkdir(mode=0o700)
for name,body in files.items():
 target=s/name;target.parent.mkdir(parents=True,exist_ok=True);write(target,body.encode())
module.verify_sources(s,manifest);assert sha(s/'source-manifest.json')==p['source_manifest_sha256']
command=[str(r/'runtime-v3/bin/python'),str(s/'vjp_qualification_runner_v1.py'),
 '--output',str(out),'--canonical-qualified-done',str(r/'canonical-qualification-v3/DONE.json'),
 '--capacity-v7-failed',str(r/'public-capacity-v7/FAILED.json')]
write_json(phase,{'source':str(s),'source_manifest_sha256':p['source_manifest_sha256'],
 'phases':[{'name':'tiny-vjp-qualification','command':command}],
 'allocator_config':'expandable_segments:True','numerical_qualification_only':True,
 'private_cases_read':False,'parent_checkpoint_loaded':False})
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','USE_TF':'0','USE_FLAX':'0','HF_HUB_OFFLINE':'1',
 'TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1','CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7',
 'CUDA_DEVICE_ORDER':'PCI_BUS_ID','PYTHONPATH':str(s)+os.pathsep+str(s/'research'),
 'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
code="import vjp_qualification_runner_v1 as q; from pathlib import Path; q.source_index(); q.load_policy(); q.admission(Path("+repr(str(r/'canonical-qualification-v3/DONE.json'))+"),Path("+repr(str(r/'public-capacity-v7/FAILED.json'))+")); print('vjp-source-and-prerequisites-ok')"
checked=subprocess.run([str(r/'runtime-v3/bin/python'),'-c',code],cwd=s,env={**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
assert checked.returncode==0,checked.stderr
fresh=inventory();write_json(prelaunch,{'initial':initial,'fresh':fresh,'cpu_preflight':checked.stdout,
 'recorded_processes_exited':[60973,60978,61435],'source_manifest_sha256':p['source_manifest_sha256']})
launch=[str(r/'runtime-v3/bin/python'),str(s/'gpu_lease_supervisor.py'),'--root',str(r),'--manifest',str(phase),'--output',str(sup)]
started=time.time()
with log_path.open('xb') as log:
 child=subprocess.Popen(launch,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
value={'schema':'vjp-qualification-launch/v1','pid':child.pid,'started':started,'command':launch,
 'qualification_command':command,'source_manifest_sha256':p['source_manifest_sha256'],
 'phase_manifest_sha256':sha(phase),'prelaunch_sha256':sha(prelaunch),'approval_sha256':p['approval_sha256'],
 'parent_checkpoint_loaded':False,'experiment_split_read':False,'numerical_qualification_only':True}
write_json(receipt,value);print(json.dumps({'launch':value,'launch_sha256':sha(receipt)},sort_keys=True),flush=True)
"""


def main() -> None:
    payload = make_payload()
    with (LOCAL / "vjp-qualification-src-v1-deployment.json").open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            HOST,
            "python3 -c " + shlex.quote(REMOTE),
        ],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
    )
    if result.returncode:
        print(result.stdout.decode())
        print(result.stderr.decode())
        raise SystemExit(result.returncode)
    proof = json.loads(result.stdout)
    body = (json.dumps(proof["launch"], sort_keys=True, indent=2) + "\n").encode()
    assert digest(body) == proof["launch_sha256"]
    with (LOCAL / "vjp-qualification-launch-v1.json").open("xb") as stream:
        stream.write(body)
    print(json.dumps(proof, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
