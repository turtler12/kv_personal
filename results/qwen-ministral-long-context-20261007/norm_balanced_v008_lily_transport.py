"""Explicit immutable deployment, bounded preflight admission, and receipt collection."""
import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

CAMPAIGN = Path(__file__).resolve().parent
HERE = CAMPAIGN / 'norm-balanced-v008-operator'
HOST = 'ubuntu@68.209.73.165'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
VERSION = 'norm-balanced-v008-operator-v001'
OPERATOR = 'operate_norm_balanced_v008_lily.py'
TRAINING_OPERATOR = 'operate_norm_balanced_v008_training_lily.py'

REMOTE = r'''
import base64,datetime,hashlib,importlib.util,json,os,pathlib,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'norm-balanced-v008-operator-v001'
operator='operate_norm_balanced_v008_lily.py'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text()) if p.is_file() else None
def module(p):
 s=importlib.util.spec_from_file_location('v008_operator_transport',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
if c['action']=='deploy':
 assert not bundle.exists(),'immutable deployment already exists; inspect instead'
 staging=root/('v008-deploy-'+c['stamp']);staging.mkdir(exist_ok=False)
 for name in ('bundle.tar',operator):
  item=c['payload'][name];raw=base64.b64decode(item['base64'])
  assert hashlib.sha256(raw).hexdigest()==item['sha256']
  with (staging/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 m=module(staging/operator)
 result=m.install(staging/'bundle.tar',c['payload']['bundle.tar']['sha256'],bundle)
 m.verify_deployment(bundle,c['deployment_sha256'])
 print(json.dumps({'deployed':True,'staging':str(staging),'manifest':result}));sys.exit(0)
m=module(bundle/operator);m.verify_deployment(bundle,c['deployment_sha256'])
training_bundle=root/'norm-balanced-v008-training-operator-v001'
training_operator='operate_norm_balanced_v008_training_lily.py'
if c['action']=='deploy-training':
 assert not training_bundle.exists(),'immutable training deployment already exists'
 raw=base64.b64decode(c['training_payload']);assert hashlib.sha256(raw).hexdigest()==c['training_operator_sha256']
 compile(raw,training_operator,'exec')
 training_bundle.mkdir(exist_ok=False)
 with (training_bundle/training_operator).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 with (training_bundle/'deployment.json').open('x') as f:
  json.dump({'operator_sha256':c['training_operator_sha256'],'preflight_deployment_sha256':c['deployment_sha256']},f,indent=2)
 print(json.dumps({'deployed':True,'directory':str(training_bundle),'operator_sha256':sha(training_bundle/training_operator)}));sys.exit(0)
if c['action'] in ('train','control','treatment'):
 assert sha(training_bundle/training_operator)==c['training_operator_sha256']
 d=read(training_bundle/'deployment.json')
 assert d=={'operator_sha256':c['training_operator_sha256'],'preflight_deployment_sha256':c['deployment_sha256']}
 t=module(training_bundle/training_operator)
 stage={'train':'train','control':'evaluate_control','treatment':'evaluate_treatment'}[c['action']]
 from types import SimpleNamespace
 a=SimpleNamespace(deployment_sha256=c['deployment_sha256'],operator_sha256=c['training_operator_sha256'],
  stage=stage,attempt='norm-balanced-v008-lily-'+stage+'-'+c['stamp'],preflight_directory=c['preflight_directory'],training_directory=c.get('training_directory'))
 print(json.dumps(t.admit(a)));sys.exit(0)
if c['action'] in ('cpu','gpu'):
 stage='cpu_preflight' if c['action']=='cpu' else 'gpu_train_case_preflight'
 result=m.admit(bundle,c['deployment_sha256'],stage,'norm-balanced-v008-lily-'+stage+'-'+c['stamp'],c.get('cpu_directory'))
 print(json.dumps(result));sys.exit(0)
assert c['action']=='status'
directory=pathlib.Path(c['directory'])
assert directory.parent==root/'runs' and directory.name.startswith('norm-balanced-v008-lily-')
result={'directory':str(directory),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{}}
total=0
for p in sorted(directory.rglob('*')):
 if not p.is_file() or p.suffix not in ('.json','.jsonl'):continue
 assert not p.is_symlink()
 assert p.stat().st_size<=20_000_000
 raw=p.read_bytes();total+=len(raw);assert total<=100_000_000
 result['files'][str(p.relative_to(directory))]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
result['status']=read(directory/'supervisor-status.json')
for name in ('worker.log','supervisor.log'):
 p=directory/name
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
    p.add_argument('action', choices=('deploy', 'cpu', 'gpu', 'status', 'deploy-training', 'train', 'control', 'treatment'))
    p.add_argument('--directory')
    p.add_argument('--cpu-directory')
    p.add_argument('--preflight-directory')
    p.add_argument('--training-directory')
    args = p.parse_args()
    package = json.loads((HERE / 'package-receipt.json').read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    request = dict(action=args.action, stamp=stamp, deployment_sha256=package['deployment_sha256'],
                   directory=args.directory, cpu_directory=args.cpu_directory,
                   preflight_directory=args.preflight_directory, training_directory=args.training_directory)
    if args.action in ('deploy-training', 'train', 'control', 'treatment'):
        raw = (CAMPAIGN / TRAINING_OPERATOR).read_bytes()
        request['training_operator_sha256'] = hashlib.sha256(raw).hexdigest()
        if args.action == 'deploy-training':
            request['training_payload'] = base64.b64encode(raw).decode()
    if args.action == 'deploy':
        request['payload'] = {}
        for name, path in [('bundle.tar', Path(package['archive'])), (OPERATOR, CAMPAIGN / OPERATOR)]:
            raw = path.read_bytes()
            request['payload'][name] = dict(sha256=hashlib.sha256(raw).hexdigest(), base64=base64.b64encode(raw).decode())
        assert request['payload']['bundle.tar']['sha256'] == package['archive_sha256']
        assert request['payload'][OPERATOR]['sha256'] == package['manifest']['files'][OPERATOR]
    if args.action != 'status':
        with (HERE / ('transport-' + args.action + '-intent.json')).open('x') as f:
            json.dump({k: v for k, v in request.items() if k not in ('payload', 'training_payload')}, f, indent=2)
    compile(REMOTE, '<v008-remote>', 'exec')
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
                           shlex.join(['/usr/bin/python3', '-c', REMOTE])],
                          input=json.dumps(request), text=True, capture_output=True, timeout=180)
    result = json.loads(proc.stdout) if proc.stdout.strip() else None
    record = dict(action=args.action, stamp=stamp, returncode=proc.returncode, stderr=proc.stderr, result=result)
    if result and args.action == 'status':
        dest = HERE / ('status-' + stamp)
        dest.mkdir()
        for name, item in result['files'].items():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            raw = base64.b64decode(item.pop('base64'))
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            item['local_path'] = str(path)
    receipt = HERE / ('transport-' + args.action + '-' + stamp + '.json')
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    compact = dict(artifact=str(receipt), returncode=proc.returncode)
    if args.action == 'status' and result:
        compact.update(status=result['status'], files=list(result['files']),
                       worker_log_tail=result.get('worker.log', '')[-1800:])
    else:
        compact.update(record)
    print(json.dumps(compact))
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())
