"""Stage immutable code/aggregate metadata and launch one bounded campaign phase."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
SOURCE = "attention-response-src-v1"
CANDIDATE = "attention-response-v1"
FILES = {
    name: HERE / name for name in (
        "train_attention_response_v1.py", "attention_response_objective_v1.py",
        "neighbor_margin_objective_v1.py", "supervise_attention_response_v1.py",
        "audit_attention_response_preparation_v1.py", "dev-next-iteration-analysis-v11.md",
    )
}
FILES.update({
    "policy.json": HERE / "attention-response-policy-v1.json",
    "independent-development-validation-lower-lr-v2.json": HERE / "remote-evidence"
    / "length-adaptation-evaluation-v3/independent-development-validation.json",
})
HYBRID_AUDIT = "neighbor-kv-hybrid-v1/independent-validation.json"

REMOTE = r'''
import ast,base64,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
bundle=json.loads(base64.b64decode(__BUNDLE__))
root=Path(bundle['root']); source=root/bundle['source']; candidate=bundle['candidate']; phase=bundle['phase']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write(chr(10))
lock=(root/'h100-campaign.lock').open('a+')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
for predecessor in ['neighbor-margin-evaluation-v1','neighbor-kv-hybrid-v1']:
 if (root/predecessor/'final').exists():raise RuntimeError('unexpected final artifacts')
if phase=='deploy':
 if source.exists() or (root/candidate).exists():raise FileExistsError('preserve attempted source/output')
 for name,encoded in bundle['files'].items():
  raw=base64.b64decode(encoded)
  if Path(name).name!=name or hashlib.sha256(raw).hexdigest()!=bundle['manifest']['files'][name]:raise ValueError('source upload differs')
  if name.endswith('.py'):ast.parse(raw)
 audit=root/bundle['audit_path'];raw=base64.b64decode(bundle['audit'])
 if hashlib.sha256(raw).hexdigest()!=bundle['audit_sha256']:raise ValueError('aggregate audit upload differs')
 if audit.exists():
  if audit.read_bytes()!=raw:raise ValueError('preserve different existing audit')
 else:
  with audit.open('xb') as f:f.write(raw)
  audit.chmod(0o444)
 source.mkdir()
 for name,encoded in bundle['files'].items():
  with (source/name).open('xb') as f:f.write(base64.b64decode(encoded))
  (source/name).chmod(0o444)
 write(source/'deployment-manifest.json',bundle['manifest']);(source/'deployment-manifest.json').chmod(0o444)
 receipt={'time':time.time(),'source':str(source),'source_manifest_sha256':sha(source/'deployment-manifest.json'),
          'private_tensors_transferred':False,'frozen_datasets_transferred':False,'files':bundle['manifest']['files'],
          'aggregate_hybrid_audit_sha256':sha(audit)}
 write(root/(candidate+'-deployment.json'),receipt)
else:
 manifest=json.loads((source/'deployment-manifest.json').read_text())
 if manifest!=bundle['manifest']:raise ValueError('deployed source manifest differs')
 for name,digest in manifest['files'].items():
  if sha(source/name)!=digest:raise ValueError('deployed source differs')
 name={'prepare':'prepare-'+candidate,'audit':'audit-'+candidate,'gpu':candidate}[phase]
 for suffix in ['-supervisor.json','-launch.json','-FAILED.json','-supervisor.log']:
  if (root/(name+suffix)).exists():raise FileExistsError('phase already attempted: '+name+suffix)
 if phase=='prepare' and (root/candidate).exists():raise FileExistsError('preparation already attempted')
 if phase=='audit' and (root/candidate/'prepare/independent-audit.json').exists():raise FileExistsError('audit already attempted')
 if phase=='gpu' and any((root/candidate/stage).exists() for stage in ['smoke','train','development','final']):raise FileExistsError('GPU phase already attempted')
 command=[str(root/'runtime-v2/bin/python'),'-u',str(source/'supervise_attention_response_v1.py'),'--phase',phase]
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8',
      'USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
      'PYTHONHASHSEED':'0','HF_HUB_OFFLINE':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
 for key in ['CUBLAS_WORKSPACE_CONFIG','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE']:
  if key in env:raise RuntimeError('unexpected numerical override')
 receipt={'time':time.time(),'command':command,'phase':phase,'source_manifest_sha256':sha(source/'deployment-manifest.json'),'status':'launch_reserved'}
 launch=root/(name+'-launch.json');write(launch,receipt)
 # The supervisor rechecks source/terminal evidence and GPU admission under its own lock.
 fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
 with (root/(name+'-supervisor.log')).open('x') as log:
  child=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt.update(pid=child.pid,status='launched');temp=launch.with_suffix('.partial');write(temp,receipt);os.replace(temp,launch)
print(json.dumps(receipt))
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "prepare", "audit", "gpu"))
    phase = parser.parse_args().phase
    payload = {name: base64.b64encode(path.read_bytes()).decode() for name, path in FILES.items()}
    manifest = {"version": SOURCE, "files": {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in FILES.items()}}
    raw_audit = (HERE / "remote-evidence" / HYBRID_AUDIT).read_bytes()
    audit_hash = hashlib.sha256(raw_audit).hexdigest()
    if audit_hash != "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185":
        raise ValueError("independently validated aggregate audit differs")
    bundle = {
        "root": ROOT, "source": SOURCE, "candidate": CANDIDATE, "phase": phase,
        "files": payload, "manifest": manifest, "audit_path": HYBRID_AUDIT,
        "audit": base64.b64encode(raw_audit).decode(), "audit_sha256": audit_hash,
    }
    script = REMOTE.replace("__BUNDLE__", repr(base64.b64encode(json.dumps(bundle).encode()).decode()))
    ast.parse(script)
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
         "-o", "ServerAliveCountMax=3", "ubuntu@209.20.157.40", "python3", "-"],
        input=script, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr)
    receipt = json.loads(result.stdout)
    out = HERE / "remote-evidence" / f"{CANDIDATE}-{phase}-receipt.json"
    with out.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
