"""Read compact progress from the authorized remote run without changing it."""
from pathlib import Path
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v3'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
CODE = '''import json,pathlib,subprocess,time
root=pathlib.Path(REMOTE_ROOT)
run=root/'run-v1'
out={'unix':time.time()}
for name in ['run-v1.launch.json','run-v1.exit.json']:
 p=root/name
 if p.is_file():out[name]=json.loads(p.read_text())
for name in ['repair-validation-report.json','all-layer-validation.json']:
 p=run/name
 if p.is_file():
  value=json.loads(p.read_text())
  keys=['validation_complete','execution_error','teacher_count','layer_count','strict_zero_cleanup','all_backward_errors_at_most_1e-10','all_postcast_coefficients_and_reports_finite','all_regularized_training_objectives_no_worse_than_zero']
  out[name]={key:value[key] for key in keys if key in value}
p=run/'layer-evidence.jsonl'
if p.is_file():
 rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
 if rows:out['evidence_events']=len(rows);out['latest_progress']=rows[-1]
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(out))
'''.replace('REMOTE_ROOT', repr(REMOTE_ROOT))


def main():
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.52.111', 'python3 -c ' + shlex.quote(CODE)],
                            capture_output=True, text=True, check=True, timeout=180)
    observed = json.loads(result.stdout)
    with (ROOT / 'progress-observations.jsonl').open('a') as stream:
        stream.write(json.dumps(observed, sort_keys=True) + '\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
