"""Read compact progress from the authorized remote run without changing it."""

from pathlib import Path
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100"
)
OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
]
CODE = """import json,pathlib,subprocess,time
root=pathlib.Path(REMOTE_ROOT)
run=root/'run-v1'
out={'unix':time.time()}
for name in ['run-v1.launch.json','run-v1.exit.json']:
 p=root/name
 if p.is_file():out[name]=json.loads(p.read_text())
for name in ['FAILED.json','recipient/stage-error.json','DONE.json']:
 p=run/name
 if p.is_file():out[name]=json.loads(p.read_text())
p=run/'resource-observations.jsonl'
if p.is_file():
 rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
 if rows:out['latest_progress']=rows[-1]
 train=[r for r in rows if r['progress']['stage']=='training']
 if len(train)>1:
  elapsed=train[-1]['unix']-train[0]['unix']
  rate=(train[-1]['progress']['completed']-train[0]['progress']['completed'])/elapsed
  out['training_seconds_remaining_at_observation']=(128-train[-1]['progress']['completed'])/rate
p=run/'recipient/training/updates.jsonl'
if p.is_file():
 rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
 out['update_rows']=len(rows)
 if rows:out['latest_update']={k:rows[-1][k] for k in ['step','block','case_id','loss','pre_clip_grad_norm','input_cache_gradient_norm','teacher_forward_calls','mapped_forward_calls']}
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(out))
""".replace("REMOTE_ROOT", repr(REMOTE_ROOT))


def main():
    result = subprocess.run(
        ["ssh", *OPTS, "ubuntu@192.222.52.111", "python3 -c " + shlex.quote(CODE)],
        capture_output=True,
        text=True,
        check=True,
    )
    observed = json.loads(result.stdout)
    with (ROOT / "progress-observations.jsonl").open("a") as stream:
        stream.write(json.dumps(observed, sort_keys=True) + "\n")
    print(json.dumps(observed, indent=2))


if __name__ == "__main__":
    main()
