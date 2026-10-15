"""Explicit collision-v001 deployment, bounded admission, and byte-exact collection."""
import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
HOST = 'ubuntu@68.209.73.165'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
VERSION = 'alignment-collision-v001-deployment-v002'

REMOTE = r'''
import base64,datetime,hashlib,importlib.util,json,os,pathlib,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'alignment-collision-v001-deployment-v002'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def module(p):
 raw=p.read_bytes();assert sha(raw)==c['operator_sha256']
 s=importlib.util.spec_from_file_location('collision_transport_operator',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
if c['action']=='deploy':
 assert not bundle.exists(),'immutable deployment exists; inspect instead'
 staging=root/('alignment-collision-v001-deploy-'+c['stamp']);staging.mkdir(exist_ok=False)
 for name in ('bundle.tar','operate_collision_lily.py'):
  item=c['payload'][name];raw=base64.b64decode(item['base64'],validate=True)
  assert sha(raw)==item['sha256']
  with (staging/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 m=module(staging/'operate_collision_lily.py')
 result=m.install(staging/'bundle.tar',c['payload']['bundle.tar']['sha256'],c['deployment_sha256'],bundle)
 m.verify_deployment(bundle,c['deployment_sha256'])
 print(json.dumps({'deployed':True,'staging':str(staging),'manifest':result}));sys.exit(0)
m=module(bundle/'operate_collision_lily.py');m.verify_deployment(bundle,c['deployment_sha256'])
if c['action'] in ('cpu','gpu'):
 stage='cpu-preflight' if c['action']=='cpu' else 'gpu'
 print(json.dumps(m.admit(bundle,c['deployment_sha256'],stage,'alignment-collision-v001-lily-'+stage+'-'+c['stamp'],c.get('cpu_directory'))));sys.exit(0)
assert c['action']=='status'
d=pathlib.Path(c['directory'])
assert d.parent==root/'runs' and d.name.startswith('alignment-collision-v001-lily-')
result={'directory':str(d),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{},'json_inventory':{},'collection_mode':'summary-only' if c.get('summary_only') else 'all-json'}
total=0
for p in sorted(d.rglob('*')):
 if not p.is_file() or p.suffix not in ('.json','.jsonl'):continue
 assert not p.is_symlink() and p.stat().st_size <= (64_000_000 if p.name == 'derivation.json' else 32_000_000)
 raw=p.read_bytes();relative=str(p.relative_to(d))
 result['json_inventory'][relative]={'sha256':sha(raw),'bytes':len(raw)}
 if c.get('summary_only') and (relative.startswith('result/panel/') or p.name=='derivation.json'):continue
 total+=len(raw);assert total<=256_000_000
 result['files'][relative]={'sha256':sha(raw),'base64':base64.b64encode(raw).decode()}
p=d/'supervisor-status.json';result['status']=json.loads(p.read_text()) if p.is_file() else None
for name in ('worker.log','supervisor.log'):
 p=d/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-8000));result[name]=f.read().decode(errors='replace')
state=result['status']
if state and state.get('worker_pid'):
 p=pathlib.Path('/proc')/str(state['worker_pid'])/'cmdline'
 result['worker_cmdline']=p.read_bytes().replace(b'\0',b' ').decode() if p.exists() else None
print(json.dumps(result))
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('deploy', 'cpu', 'gpu', 'status'))
    p.add_argument('--directory')
    p.add_argument('--cpu-directory')
    p.add_argument('--summary-only', action='store_true', help='Collect summary receipts and inventory hashes; retain per-case JSON and derivation remotely')
    args = p.parse_args()
    package = json.loads((HERE / 'operator-readiness-v002/package-receipt.json').read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    request = dict(action=args.action, stamp=stamp, deployment_sha256=package['deployment_sha256'],
                   operator_sha256=package['manifest']['files']['operate_collision_lily.py'],
                   directory=args.directory, cpu_directory=args.cpu_directory, summary_only=args.summary_only)
    if args.action == 'deploy':
        request['payload'] = {}
        for name, path in [('bundle.tar', Path(package['archive'])), ('operate_collision_lily.py', HERE / 'operate_collision_lily.py')]:
            raw = path.read_bytes()
            request['payload'][name] = dict(sha256=hashlib.sha256(raw).hexdigest(), base64=base64.b64encode(raw).decode())
        assert request['payload']['bundle.tar']['sha256'] == package['archive_sha256']
        assert request['payload']['operate_collision_lily.py']['sha256'] == request['operator_sha256']
    evidence = HERE / 'transport-v002'
    evidence.mkdir(exist_ok=True)
    if args.action != 'status':
        with (evidence / (args.action + '-intent.json')).open('x') as f:
            json.dump({k: v for k, v in request.items() if k != 'payload'}, f, indent=2)
    compile(REMOTE, '<collision-remote>', 'exec')
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
                           shlex.join(['/usr/bin/python3', '-c', REMOTE])],
                          input=json.dumps(request), text=True, capture_output=True, timeout=180)
    result = json.loads(proc.stdout) if proc.stdout.strip() else None
    record = dict(action=args.action, stamp=stamp, returncode=proc.returncode, stderr=proc.stderr, result=result)
    if args.action == 'status' and result:
        dest = evidence / ('status-' + stamp)
        dest.mkdir()
        for name, item in result['files'].items():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            raw = base64.b64decode(item.pop('base64'), validate=True)
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            item['local_path'] = str(path)
    receipt = evidence / (args.action + '-' + stamp + '.json')
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    compact = dict(artifact=str(receipt), returncode=proc.returncode)
    if args.action == 'status' and result:
        compact.update(status=result['status'], file_count=len(result['files']),
                       worker_log_tail=result.get('worker.log', '')[-2000:])
    else:
        compact.update(record)
    print(json.dumps(compact))
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())
