"""Read the approved source64 run and retain an immutable local snapshot."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess

REMOTE = r'''
import hashlib, json, pathlib, subprocess, time
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
launch=json.loads((root/'source64-v001-launch.json').read_text())
attempt=root/'runs'/launch['attempt']
files={}
input_audits={}
for name in ('source64-v001-launch.json','source64-v001-remote-cpu-tests.json',
             'source64-v001-remote-cpu-tests.log','source64-v001-cancelled-for-lily.json'):
    path=root/name
    if path.exists(): files[name]=path.read_text()
for path in sorted(attempt.rglob('*')):
    if path.is_file() and path.name == 'inputs.jsonl':
        rows=[]
        for line in path.read_text().splitlines():
            row=json.loads(line)
            expected=row.pop('input_sha256')
            valid=hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()==expected
            small={k:v for k,v in row.items() if k not in ('prefix','prompt_ids')}
            small.update(input_sha256=expected,hash_valid=valid)
            rows.append(small)
        input_audits[str(path.relative_to(root))]=dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=rows)
    if path.is_file() and path.name != 'inputs.jsonl':
        if path.suffix in ('.json','.jsonl'):
            files[str(path.relative_to(root))]=path.read_text()
        elif path.suffix=='.log':
            files[str(path.relative_to(root))]=path.read_text()[-6000:]
status=json.loads((attempt/'status.json').read_text())
processes={}
for pid in (launch.get('pid',launch.get('supervisor_pid')),status.get('child_pid')):
    if pid:
        p=pathlib.Path('/proc')/str(pid)
        state=p.joinpath('stat').read_text().split(') ')[1][0] if p.exists() else None
        processes[str(pid)]=dict(alive=p.exists() and state!='Z',state=state,command=p.joinpath('cmdline').read_bytes().decode().replace('\0',' ') if p.exists() else None)
print(json.dumps(dict(time=time.time(),launch=launch,status=status,processes=processes,files=files,input_audits=input_audits,
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True),
    gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True))))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='ubuntu@68.209.73.165',
                        choices=('ubuntu@68.209.73.165', 'ubuntu@209.20.157.40'))
    args = parser.parse_args()
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', args.host,
         shlex.join(['/usr/bin/python3', '-c', REMOTE])],
        check=True, text=True, capture_output=True, timeout=45)
    data = json.loads(result.stdout)
    data['host'] = args.host
    here = Path(__file__).resolve().parent
    label = 'lily' if args.host.endswith('68.209.73.165') else 'original'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = here / f'source64-{label}-snapshot-{stamp}.json'
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')
    for name, text in data['files'].items():
        if '/' not in name:
            destination = here / name.replace('source64-v001-', f'source64-v001-{label}-')
            if not destination.exists():
                destination.write_text(text)
    summaries = {k: json.loads(v) for k, v in data['files'].items()
                 if k.endswith(('summary.json', 'status.json'))}
    logs = {k: v[-1400:] for k, v in data['files'].items()
            if k.endswith('.log') and data['status']['stage'] == 'failed'}
    compact_status = {k: v for k, v in data['status'].items() if k != 'command'}
    processes = {k: {key: value for key, value in v.items() if key != 'command'}
                 for k, v in data['processes'].items()}
    summaries = {k: v for k, v in summaries.items()
                 if k != 'runs/' + data['launch']['attempt'] + '/status.json'}
    print(json.dumps(dict(snapshot=str(path), status=compact_status,
                          processes=processes, gpus=data['gpus'],
                          gpu_processes=data['gpu_processes'], summaries=summaries,
                          log_tails=logs), indent=2))


if __name__ == '__main__':
    main()
