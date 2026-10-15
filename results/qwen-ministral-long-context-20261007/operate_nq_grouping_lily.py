"""Deploy, validate, launch once, and collect the bounded public-data CPU audit."""
import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
VERSION = 'nq-document-grouping-v001'
HOST = 'ubuntu@68.209.73.165'
PROTOCOL_SHA = '632c6b7acd31de99b2b488a9c48711c3ca027a302bdb711a5832d206f951539c'
FILES = [VERSION + '/' + name for name in (
    'grouping.py', 'run_audit.py', 'protocol.json', 'test_grouping.py',
    'READINESS.md', 'preparation-verification.json',
)] + ['NQ-DOCUMENT-GROUPING-PLAN.md', 'nq-document-grouping-preregistered.json',
     'nq-document-grouping-input-inventory.json']

REMOTE = r'''
import base64,datetime,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
dest=root/'nq-document-grouping-v001'
allowed={
 'nq-document-grouping-v001/'+n for n in ('grouping.py','run_audit.py','protocol.json',
 'test_grouping.py','READINESS.md','preparation-verification.json')
}|{'NQ-DOCUMENT-GROUPING-PLAN.md','nq-document-grouping-preregistered.json','nq-document-grouping-input-inventory.json'}
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text()) if p.is_file() else None
def live():
 found=[]
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit(): continue
  try: args=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,ProcessLookupError,PermissionError): continue
  targets=[dest/'run_audit.py',root/'nq-prefix-eligibility-v003/audit_prefixes.py',root/'nq-eligibility-v002/audit_full_documents.py']
  if any(str(t).encode() in args for t in targets): found.append(int(p.name))
 return found
assert set(c['files'])==allowed
if c['action']=='deploy':
 assert not dest.is_symlink()
 dest.mkdir(exist_ok=True)
 for rel,item in c['files'].items():
  p=root/rel
  assert not p.is_symlink() and p.parent in (root,dest)
  raw=base64.b64decode(item['base64'])
  assert hashlib.sha256(raw).hexdigest()==item['sha256']
  if p.exists(): assert digest(p)==item['sha256'],'immutable destination differs: '+rel
  else:
   with p.open('xb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
 print(json.dumps({'deployed':True,'files':{rel:digest(root/rel) for rel in allowed},'live_auditors':live()}));sys.exit(0)
for rel,item in c['files'].items():
 assert not (root/rel).is_symlink() and digest(root/rel)==item['sha256'],'deployed bytes changed: '+rel
assert digest(dest/'protocol.json')==c['protocol_sha256']
protocol=read(dest/'protocol.json')
assert digest(root/'nq-document-grouping-input-inventory.json')==protocol['input_bindings_sha256']
if c['action']=='test':
 assert not live(),'do not test during a corpus auditor'
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 p=subprocess.run([str(root/'runtime/bin/python'),'-m','pytest','-q',str(dest/'test_grouping.py')],env=env,capture_output=True,text=True,timeout=120)
 result={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'files':{rel:digest(root/rel) for rel in allowed},'protocol_sha256':c['protocol_sha256']}
 receipt=dest/'remote-test-receipt.json'
 with receipt.open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));sys.exit(p.returncode)
if c['action']=='launch':
 with (dest/'launch.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not live(),'prior auditor still running'
  receipt=read(dest/'remote-test-receipt.json')
  assert receipt['returncode']==0 and receipt['protocol_sha256']==c['protocol_sha256']
  assert receipt['files']=={rel:digest(root/rel) for rel in allowed}
  assert c['review']['passed'] is True and c['review']['protocol_sha256']==c['protocol_sha256']
  name=c['attempt'];assert name.startswith('full-') and pathlib.Path(name).name==name
  output=dest/name;assert not output.exists()
  command=['/usr/bin/python3','-u',str(dest/'run_audit.py'),'--bindings',str(root/'nq-document-grouping-input-inventory.json'),
   '--bindings-sha256',protocol['input_bindings_sha256'],'--protocol-sha256',c['protocol_sha256'],'--output-dir',str(output)]
  with (dest/'launch-intent.json').open('x') as f:json.dump({'time':time.time(),'attempt':name,'command':command,'review':c['review']},f,indent=2)
  with (dest/(name+'-supervisor.log')).open('xb') as log:
   p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
  result={'time':time.time(),'attempt':name,'supervisor_pid':p.pid,'command':command,'cpu_only':True,'protocol_sha256':c['protocol_sha256']}
  with (dest/'launch-receipt.json').open('x') as f:json.dump(result,f,indent=2)
  print(json.dumps(result));sys.exit(0)
assert c['action']=='status'
intent=read(dest/'launch-intent.json');assert intent
output=dest/intent['attempt']
result={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'attempt':intent['attempt'],'live_auditors':live(),
 'launch_receipt':read(dest/'launch-receipt.json'),'supervisor':read(output/'supervisor-status.json'),
 'worker':read(output/'worker-status.json'),'grouping':read(output/'grouping-result.json')}
result['artifact_sha256']={name:digest(output/name) for name in ('supervisor-status.json','worker-status.json','grouping-result.json','input-before.json','input-after.json','documents.jsonl','near-duplicate-edges.jsonl') if (output/name).is_file()}
result['document_receipts_so_far']=sum(1 for _ in (output/'documents.jsonl').open()) if (output/'documents.jsonl').is_file() else 0
for name in ('worker.log',):
 p=output/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-4000));result[name]=f.read().decode(errors='replace')
print(json.dumps(result))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('deploy', 'test', 'launch', 'status'))
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    payload = dict(action=args.action, protocol_sha256=PROTOCOL_SHA, files={})
    for rel in FILES:
        raw = (HERE / rel).read_bytes()
        payload['files'][rel] = dict(sha256=hashlib.sha256(raw).hexdigest())
        if args.action == 'deploy':
            payload['files'][rel]['base64'] = base64.b64encode(raw).decode()
    if args.action == 'launch':
        payload['attempt'] = 'full-' + stamp
        payload['review'] = json.loads((HERE / VERSION / 'root-predeployment-review.json').read_text())
        with (HERE / VERSION / 'local-launch-intent.json').open('x') as stream:
            json.dump(payload, stream, indent=2)
    process = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
         shlex.join(['/usr/bin/python3', '-c', REMOTE])],
        input=json.dumps(payload), text=True, capture_output=True, timeout=160,
    )
    result = dict(action=args.action, time=stamp, returncode=process.returncode,
                  stderr=process.stderr, result=json.loads(process.stdout) if process.stdout.strip() else None)
    path = HERE / VERSION / ('lily-' + args.action + '-' + stamp + '.json')
    path.write_text(json.dumps(result, indent=2) + '\n')
    compact = dict(artifact=str(path), returncode=process.returncode)
    if process.returncode:
        compact.update(stderr=process.stderr[-4000:], result=result['result'])
    elif args.action in ('test', 'launch'):
        compact['result'] = result['result']
    elif args.action == 'status':
        data = result['result']
        compact.update(attempt=data['attempt'], live_auditors=data['live_auditors'],
                       supervisor=data['supervisor'], worker=data['worker'],
                       document_receipts_so_far=data['document_receipts_so_far'])
    print(json.dumps(compact))
    return process.returncode


if __name__ == '__main__':
    raise SystemExit(main())
