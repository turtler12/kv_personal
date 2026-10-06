"""Deploy source/hash metadata and launch exactly one authorized diagnostic."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
VERSION = "kv-hybrid-src-v1"
NAME = "neighbor-kv-hybrid-v1"
FILES = {
    "diagnostic_neighbor_kv_hybrids_v2.py": HERE / "diagnostic_neighbor_kv_hybrids_v2.py",
    "supervise_neighbor_kv_hybrids_v1.py": HERE / "supervise_neighbor_kv_hybrids_v1.py",
    "policy.json": HERE / "neighbor-kv-hybrid-policy-v1.json",
    "dev-next-iteration-analysis-v10.md": HERE / "dev-next-iteration-analysis-v10.md",
    "independent-development-validation.json": HERE / "remote-evidence"
    / "neighbor-margin-evaluation-v1/independent-development-validation.json",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("deploy", "launch"))
    args = parser.parse_args()
    payload = {name: base64.b64encode(path.read_bytes()).decode() for name, path in FILES.items()}
    manifest = {"version": VERSION, "files": {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in FILES.items()}}
    encoded = base64.b64encode(json.dumps({"payload": payload, "manifest": manifest}).encode()).decode()
    script = f'''
import ast,base64,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
root=Path({ROOT!r});source=root/{VERSION!r};name={NAME!r};stage={args.stage!r}
data=json.loads(base64.b64decode({encoded!r}))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\\n')
lock=(root/'h100-campaign.lock').open('a+')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
for p in [root/name,root/(name+'-supervisor.json'),root/(name+'-launch.json'),root/(name+'-exit.json')]:
 if p.exists():raise FileExistsError('diagnostic already attempted: '+str(p))
if stage=='deploy':
 if source.exists():raise FileExistsError('preserve existing immutable source')
 for n,b in data['payload'].items():
  raw=base64.b64decode(b)
  if hashlib.sha256(raw).hexdigest()!=data['manifest']['files'][n]:raise ValueError('upload checksum differs')
  if n.endswith('.py'):ast.parse(raw)
 policy=json.loads(base64.b64decode(data['payload']['policy.json']))
 for p,d in policy['input_sha256'].items():
  if sha(root/p)!=d:raise ValueError('completed original-host input differs: '+p)
 audit=root/'neighbor-margin-evaluation-v1/independent-development-validation.json'
 raw=base64.b64decode(data['payload'][audit.name])
 if audit.exists():
  if audit.read_bytes()!=raw:raise ValueError('preserve different independent audit')
 else:
  with audit.open('xb') as f:f.write(raw)
  audit.chmod(0o444)
 source.mkdir()
 for n,b in data['payload'].items():
  with (source/n).open('xb') as f:f.write(base64.b64decode(b))
  (source/n).chmod(0o444)
 write(source/'deployment-manifest.json',data['manifest'])
 (source/'deployment-manifest.json').chmod(0o444)
 receipt={{'time':time.time(),'source':str(source),'source_manifest_sha256':sha(source/'deployment-manifest.json'),'private_tensors_transferred':False,'frozen_datasets_transferred':False,'files':data['manifest']['files']}}
 write(root/(name+'-deployment.json'),receipt)
else:
 manifest=json.loads((source/'deployment-manifest.json').read_text())
 if manifest!=data['manifest']:raise ValueError('deployed manifest differs')
 for n,d in manifest['files'].items():
  if sha(source/n)!=d:raise ValueError('deployed source differs')
 if json.loads((root/'neighbor-margin-evaluation-v1-development-supervisor.json').read_text())['status']!='development_rejected':raise ValueError('predecessor not terminal rejected')
 gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
 selected={{parts[1].strip() for line in gpus.splitlines() if int((parts:=line.split(','))[0]) in range(4)}}
 if len(selected)!=4 or any(int(line.split(',')[2])<74000 for line in gpus.splitlines() if int(line.split(',')[0]) in range(4)):raise RuntimeError('selected GPUs lack capacity')
 compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader,nounits'],text=True)
 if any(line.split(',')[0].strip() in selected for line in compute.splitlines()):raise RuntimeError('selected GPUs occupied')
 for p in [root/'neighbor-margin-evaluation-v1/final',root/(name+'-worker.log'),root/(name+'-FAILED.json')]:
  if p.exists():raise FileExistsError('unexpected prior diagnostic/final artifact')
 command=[str(root/'runtime-v2/bin/python'),'-u',str(source/'supervise_neighbor_kv_hybrids_v1.py')]
 env={{**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0'}}
 for key in ['CUBLAS_WORKSPACE_CONFIG','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE']:
  if key in env:raise RuntimeError('unexpected numerical override')
 receipt={{'time':time.time(),'command':command,'source_manifest_sha256':sha(source/'deployment-manifest.json'),'gpus':gpus,'preserved_compute_processes':compute,'status':'launch_reserved'}}
 launch=root/(name+'-launch.json');write(launch,receipt)
 # Reserve the unique launch before releasing admission lock; supervisor reacquires it.
 fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
 with (root/(name+'-supervisor.log')).open('x') as log:
  child=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt.update(pid=child.pid,status='launched')
 temporary=launch.with_suffix('.partial');write(temporary,receipt);os.replace(temporary,launch)
print(json.dumps(receipt))
'''
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
         "-o", "ServerAliveCountMax=3", "ubuntu@209.20.157.40", "python3", "-"],
        input=script, text=True, capture_output=True, timeout=120, check=True)
    receipt = json.loads(result.stdout)
    out = HERE / "remote-evidence" / f"{NAME}-{args.stage}-receipt.json"
    with out.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
