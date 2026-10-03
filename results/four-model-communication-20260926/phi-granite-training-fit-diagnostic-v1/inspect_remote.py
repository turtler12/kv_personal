"""Read compact progress without changing the remote experiment."""
from pathlib import Path
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-diagnostic-v1/attempt-v1/h100'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
CODE = '''import json,pathlib,subprocess,time
root=pathlib.Path(REMOTE_ROOT);run=root/'run-v1';out={'unix':time.time()}
for name in ['run-v1.launch.json','run-v1.exit.json']:
 p=root/name
 if p.is_file():out[name]=json.loads(p.read_text())
for name in ['FAILED.json','cleanup-error.json','result.json']:
 p=run/name
 if p.is_file():out[name]=json.loads(p.read_text())
p=run/'resource-observations.jsonl'
if p.is_file():
 lines=p.read_text().splitlines()
 if lines:out['latest_progress']=json.loads(lines[-1])
out['training_counts']={}
for label in ['ce_kl_cache','kl_cache','pure_kl']:
 p=run/'recipient'/'training'/label/'updates.jsonl'
 if p.is_file():out['training_counts'][label]=sum(1 for line in p.read_text().splitlines() if line.strip())
out['measurement_counts']={}
for label in ['starting_checkpoint','ce_kl_cache','kl_cache','pure_kl']:
 p=run/'recipient/evaluation'/label/'measurements.jsonl'
 if p.is_file():out['measurement_counts'][label]=sum(1 for line in p.read_text().splitlines() if line.strip())
out['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(out))
'''.replace('REMOTE_ROOT',repr(REMOTE_ROOT))


def main():
    result = subprocess.run(['ssh', *OPTS, 'ubuntu@192.222.52.111',
                             'python3 -c ' + shlex.quote(CODE)],
                            capture_output=True, text=True, check=True, timeout=30)
    observed = json.loads(result.stdout)
    with (ROOT / 'progress-observations.jsonl').open('a') as stream:
        stream.write(json.dumps(observed, sort_keys=True) + '\n')
    print(json.dumps(observed, indent=2))


if __name__ == '__main__':
    main()
