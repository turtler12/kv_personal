"""Read-only inspection of the additive GH200 audit attempt."""

import json
from pathlib import Path
import shlex
import subprocess
import sys


SCRIPT = r'''
import json,pathlib,subprocess,time
parent=pathlib.Path('/home/ubuntu/model-mesh-20260926/layer-correspondence-audit-v1/attempt-v2/gh200')
run=parent/'run-v1'
value={'unix':time.time(),'output':str(run)}
for key,path in [('launch',parent/'launch.json'),('exit',parent/'exit.json'),('done',run/'DONE.json'),('failed',run/'FAILED.json')]:
    value[key]=json.loads(path.read_text()) if path.is_file() else None
p=run/'progress.jsonl'
rows=p.read_text().splitlines() if p.is_file() else []
value['progress_rows']=len(rows)
value['latest_progress']=json.loads(rows[-1]) if rows else None
value['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
print(json.dumps(value,sort_keys=True))
'''


if __name__ == "__main__":
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o",
         "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15", "-o",
         "ServerAliveCountMax=2", "ubuntu@192.222.58.253",
         shlex.join(["python3", "-c", SCRIPT])],
        capture_output=True, text=True, check=True, timeout=60,
    )
    value = json.loads(result.stdout)
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(value, sort_keys=True))
