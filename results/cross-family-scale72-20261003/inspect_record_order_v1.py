"""Read phase status and retrieve only allowlisted completed JSON metadata."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
REMOTE = r'''
import base64,hashlib,json,subprocess,time
from pathlib import Path
r=Path('/home/ubuntu/cross-family-scale72-20261003');name='record-order-v1'
result={'time':time.time(),'receipts':{},'files':{},'logs':{},'train_progress':[]}
for phase in ['prepare-'+name,'audit-'+name,name]:
 for suffix in ['-launch.json','-supervisor.json','-FAILED.json']:
  p=r/(phase+suffix)
  if p.exists():
   raw=p.read_bytes();value=json.loads(raw);result['receipts'][p.name]=value
   if suffix!='-supervisor.json' or value.get('status') in ['complete','failed','training_complete_evaluation_pending']:
    result['files'][p.name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
 for suffix in ['-supervisor.log']:
  p=r/(phase+suffix)
  if p.exists():result['logs'][p.name]=p.read_text(errors='replace')[-2400:]
for rel in ['record-order-src-v1/deployment-manifest.json',name+'/config.json',name+'/prepare/DONE.json',
            name+'/prepare/neighbor-negative-audit.json',name+'/prepare/record-order-augmentation-audit.json',
            name+'/prepare/independent-audit.json',name+'/smoke/DONE.json',name+'/smoke/result.json',
            name+'/train/DONE.json',name+'/train/state-proof.json',
            name+'-prepare-exit.json',name+'-smoke-exit.json',name+'-train-exit.json']:
 p=r/rel
 if p.exists():
  raw=p.read_bytes()
  try:json.loads(raw)
  except json.JSONDecodeError:continue
  result['files'][rel]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
for stage in ['prepare','smoke','train']:
 p=r/(name+'-'+stage+'.log')
 if p.exists():result['logs'][p.name]=p.read_text(errors='replace')[-2400:]
p=r/name/'train/events.jsonl'
if p.exists():
 for line in p.read_text().splitlines()[-2:]:
  try:result['train_progress'].append(json.loads(line))
  except json.JSONDecodeError:pass
result['gpus']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
result['compute']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,process_name','--format=csv,noheader,nounits'],text=True)
print(json.dumps(result))
'''


def main() -> None:
    call = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
         "-o", "ServerAliveCountMax=3", "ubuntu@209.20.157.40", "python3", "-"],
        input=REMOTE, text=True, capture_output=True, timeout=90)
    if call.returncode:
        raise RuntimeError(call.stderr)
    result = json.loads(call.stdout)
    files = result.pop("files")
    evidence = HERE / "remote-evidence"
    result["retrieved_sha256"] = {}
    for relative, item in files.items():
        path = evidence / relative
        raw = base64.b64decode(item["base64"])
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("metadata transfer hash differs")
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("preserve different existing terminal metadata: " + relative)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
        result["retrieved_sha256"][relative] = item["sha256"]
    snapshot = evidence / "snapshots" / f"record-order-status-{int(result['time'])}.json"
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"snapshot": str(snapshot), "time": result["time"],
                      "states": {key: {k: value.get(k) for k in ("pid", "status", "stage", "error")}
                                 for key, value in result["receipts"].items()
                                 if key.endswith(("-supervisor.json", "-FAILED.json"))},
                      "logs": {name: "\n".join(value.splitlines()[-5:])[-1200:]
                               for name, value in result["logs"].items()},
                      "train_progress": result["train_progress"],
                      "gpus": result["gpus"], "compute": result["compute"],
                      "retrieved_files": list(files)}, indent=2))


if __name__ == "__main__":
    main()
