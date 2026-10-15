"""Read one known Lily transfer attempt without touching its worker or locks."""
import argparse
import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess

REMOTE = r'''
import json,os,pathlib,subprocess,sys,time
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
attempt=root/'runs'/sys.argv[1]
assert attempt.resolve().parent==root/'runs' and attempt.is_dir()
def optional(path):
    return json.loads(path.read_text()) if path.exists() else None
def lines(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
result=attempt/'result'
files={name:optional(result/name) for name in ('status.json','failure.json','manifest.json','native-smoke-summary.json','native-smoke-gate.json','ridge.json','ridge-fit.json','selection.json','best.json','dev-summary.json','natural-dev-summary.json')}
supervisor=optional(attempt/'supervisor-status.json')
pids=[] if not supervisor else [supervisor.get('supervisor_pid'),supervisor.get('child_pid')]
processes={}
for pid in pids:
    if pid is None:continue
    proc=pathlib.Path('/proc')/str(pid)
    try:processes[str(pid)]=dict(command=(proc/'cmdline').read_bytes().decode().replace('\0',' '),status=(proc/'status').read_text().splitlines()[:3])
    except (FileNotFoundError,ProcessLookupError):processes[str(pid)]=None
locks=json.loads(subprocess.check_output(['lslocks','--json','--output','PID,COMMAND,MODE,PATH'],text=True)).get('locks',[])
snapshot=dict(time=time.time(),attempt=attempt.name,files=files,supervisor=supervisor,processes=processes,rows=lines(result/'native-smoke-rows.jsonl'),frozen_model_audit_raw=(attempt/'frozen-model-audit.jsonl').read_text() if (attempt/'frozen-model-audit.jsonl').exists() else None,worker_log_tail=(attempt/'worker.log').read_text()[-5000:] if (attempt/'worker.log').exists() else None,gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True),gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True),locks=[x for x in locks if 'onetriangle' in (x.get('path') or '') or str(root) in (x.get('path') or '')])
snapshot['calibration_rows']=lines(result/'calibration-cases.jsonl')
snapshot['training_rows']=lines(result/'training.jsonl')
snapshot['development_summaries']={p.name:optional(p) for p in sorted(result.glob('dev-step-*-summary.json'))}
snapshot['diagnostic_rows']=lines(result/'dev-rows.jsonl')
snapshot['natural_rows']=lines(result/'natural-dev-rows.jsonl')
snapshot['reconstruction_comparisons']=optional(result/'completed-comparisons.json')
if sys.argv[2]=='full':
    snapshot['cases']=lines(result/'native-smoke-cases.jsonl')
    snapshot['development_rows']={p.name:lines(p) for p in sorted(result.glob('dev-step-*-rows.jsonl'))}
    snapshot['diagnostic_cases']=lines(result/'dev-cases.jsonl')
    artifact_paths={name:result/name for name in ('manifest.json','training.jsonl','dev-rows.jsonl','step-00128.json')}
    artifact_paths['launch-receipt.json']=attempt/'launch-receipt.json'
    snapshot['raw_files']={name:path.read_bytes().decode('utf-8') for name,path in artifact_paths.items() if path.exists()}
    for name in ('launch-receipt.json','step-00128.json'):
        snapshot['files'][name]=optional(artifact_paths[name])
    snapshot['reconstruction_metrics']={str(p.relative_to(result)):optional(p) for p in sorted(result.glob('case-*-repeat-*/metrics.json'))}
    snapshot['reconstruction_vector_receipts']={str(p.relative_to(result)):optional(p) for p in sorted(result.glob('case-*-repeat-*/vector-receipts.json'))}
    snapshot['reconstruction_forward_events']=lines(result/'forward-events.jsonl')
print(json.dumps(snapshot))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'(?:(native|calibrate|train|dev|natural|evaluate)-v00[4567]|native-reconstruction-v001)-lily-[A-Za-z0-9-]+', args.attempt):
        parser.error('expected a known Lily transfer or reconstruction attempt')
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
               'ubuntu@68.209.73.165', shlex.join([
                   '/usr/bin/python3', '-c', REMOTE, args.attempt, 'full' if args.full else 'status'])]
    response = subprocess.run(command, capture_output=True, text=True, timeout=45, check=True)
    snapshot = json.loads(response.stdout)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    here = Path(__file__).resolve().parent
    filename = f'transfer-lily-snapshot-{stamp}.json'
    with (here / filename).open('x') as stream:
        json.dump(snapshot, stream, indent=2)
    pointer = dict(snapshot=filename, attempt=args.attempt, collected_at=stamp)
    (here / 'transfer-lily-latest-snapshot.json').write_text(json.dumps(pointer, indent=2) + '\n')
    print(json.dumps(dict(**pointer, supervisor=snapshot['supervisor'],
                         status=snapshot['files']['status.json'], failure=snapshot['files']['failure.json'],
                         gate=snapshot['files']['native-smoke-gate.json'], rows=len(snapshot['rows']),
                         calibration_rows=len(snapshot['calibration_rows']), training_rows=len(snapshot['training_rows']),
                         diagnostic_rows=len(snapshot['diagnostic_rows']),
                         natural_rows=len(snapshot['natural_rows']),
                         reconstruction_comparisons=len(snapshot['reconstruction_comparisons'] or []),
                         ridge=snapshot['files']['ridge.json'], selection=snapshot['files']['selection.json'],
                         frozen_model_audit_raw=snapshot['frozen_model_audit_raw'],
                         worker_log_tail=snapshot['worker_log_tail'][-1700:] if snapshot['worker_log_tail'] else None,
                         gpus=snapshot['gpus']), indent=2))


if __name__ == '__main__':
    main()
