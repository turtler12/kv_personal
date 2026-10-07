"""Read only bounded task status and retain the observation locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time

HOSTS = ['68.209.74.213', '68.209.73.165']
CODE = r'''import pathlib,json,subprocess,time
root=pathlib.Path('/home/ubuntu/kv-domain-ablation-20261006')
out={'observed_unix':time.time(),'jobs':{},'runs':{},'captures':{}}
for d in sorted((root/'jobs').glob('*')):
 item={}
 for name in ('launch.json','status.json'):
  p=d/name
  if p.exists():item[name]=json.loads(p.read_text())
 for p in sorted(d.glob('*.log'))[-2:]:
  with p.open('rb') as stream:
   stream.seek(max(0,p.stat().st_size-5000));item[p.name]=stream.read().decode(errors='replace')
 out['jobs'][d.name]=item
for d in sorted((root/'runs').glob('*')):
 item={}
 for name in ('SMOKE.json','DONE.json','run.json','evaluation.json'):
  p=d/name
  if p.exists() and p.stat().st_size<200000:item[name]=json.loads(p.read_text())
 for p in sorted(d.glob('*.jsonl')):
  lines=p.read_text().splitlines();item[p.name]={'lines':len(lines),'last':lines[-1] if lines else None}
 out['runs'][d.name]=item
for d in sorted((root/'captures').glob('*')):
 out['captures'][d.name]={'pt_files':sum(1 for _ in (d/'records').glob('*.pt')),'complete':(d/'index.json').exists()}
out['gpu_inventory']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
print(json.dumps(out))
'''


def inspect(host):
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'ubuntu@' + host, 'python3 -c ' + shlex.quote(CODE)], capture_output=True,
        text=True, timeout=30)
    if result.returncode:
        return {'host': host, 'error': result.stderr, 'exit_code': result.returncode}
    return {'host': host, **json.loads(result.stdout)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=HOSTS, action='append')
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--only', help='show only jobs/runs with this prefix')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(inspect, args.host or HOSTS))
    directory = Path(__file__).parent / 'observations'
    directory.mkdir(exist_ok=True)
    path = directory / (str(time.time_ns()) + '.json')
    path.write_text(json.dumps(rows, indent=2) + '\n')
    for row in rows:
        if args.compact:
            summary = {key: row.get(key) for key in ('host', 'error', 'gpu_inventory', 'gpu_owners', 'captures')}
            summary['jobs'] = {key: value.get('status.json') for key, value in row.get('jobs', {}).items()
                               if not args.only or key.startswith(args.only)}
            summary['runs'] = {}
            for name, run in row.get('runs', {}).items():
                if args.only and not name.startswith(args.only):
                    continue
                item = dict(run)
                smoke = item.get('SMOKE.json')
                if smoke:
                    item['SMOKE.json'] = {key: smoke.get(key) for key in (
                        'status', 'record_id', 'learning_rate', 'initial', 'final',
                        'cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes')}
                summary['runs'][name] = item
            print(json.dumps(summary))
        else:
            print(json.dumps(row))
    print(json.dumps({'saved': str(path.resolve())}))
