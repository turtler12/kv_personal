"""Run one bounded CPU-only independent audit after the exact GPU panel completes."""
import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
AUDITOR_SHA = 'fb1f43fbf309680a7e24b93bdd33c1e0ddd76e6c38908fb4653d9c684f7a54f0'
DESIGN_SHA = 'd17c031e19c4f9ba315cc25d7e333937bd8a221903f2ee0029c54e76a1b58857'
REMOTE = r'''
import base64,hashlib,json,os,pathlib,subprocess,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'alignment-collision-v001-deployment-v002'
operator=bundle/'operate_collision_lily.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(operator)=='85f5279ee94f67c47e03849264098ba9f182f1636002b5b3e8214bf3ebb6c557'
if c['action']=='launch':
 a=root/'runs/alignment-collision-v001-lily-gpu-20261014T184158526697Z'
 s=json.loads((a/'supervisor-status.json').read_text())
 w=json.loads((a/'result/worker-receipt.json').read_text())
 p=json.loads((a/'result/panel-progress.json').read_text())
 assert s['stage']=='completed' and s['returncode']==0
 assert w['status']=='completed' and w['deployment_sha256']=='1e6b227842a35391c26e54a4c78ddcac7a0ce12dc6b341a429cc034d1dc7fb02'
 assert p['status']=='completed' and len(p['cases'])==24
 with (root/'alignment-collision-v002-independent-audit-intent.json').open('x') as f:
  json.dump({k:v for k,v in c.items() if k!='payload'},f)
 d=root/'runs'/('alignment-collision-v002-lily-cpu-audit-'+c['stamp']);d.mkdir(exist_ok=False)
 for name in ('audit_results.py','design.json'):
  item=c['payload'][name];raw=base64.b64decode(item['base64'],validate=True)
  assert hashlib.sha256(raw).hexdigest()==item['sha256']
  with (d/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 command=[str(root/'runtime/bin/python'),'-u',str(d/'audit_results.py'),'--attempt-dir',str(a),'--design',str(d/'design.json'),'--output',str(d/'completion-independent-audit.json')]
 supervisor=['/usr/bin/python3',str(operator),'_supervise','--directory',str(d),'--descriptors','[]','--command',json.dumps(command),'--stage','cpu-preflight']
 record={'audit_directory':str(d),'gpu_attempt':str(a),'auditor_sha256':sha(d/'audit_results.py'),'design_sha256':sha(d/'design.json'),'command':command,'cpu_only':True,'hard_wall_seconds':600,'max_group_rss_bytes':8*1024**3}
 with (d/'launch-receipt.json').open('x') as f:json.dump(record,f,indent=2)
 with (d/'supervisor.log').open('x') as log:
  child=subprocess.Popen(supervisor,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 record['supervisor_pid']=child.pid
 with (d/'launched.json').open('x') as f:json.dump(record,f,indent=2)
 print(json.dumps(record));sys.exit(0)
assert c['action']=='status'
d=pathlib.Path(c['directory']);assert d.parent==root/'runs' and d.name.startswith('alignment-collision-v002-lily-cpu-audit-')
result={'directory':str(d),'files':{}}
for name in ('launch-receipt.json','launched.json','supervisor-status.json','completion-independent-audit.json'):
 p=d/name
 if p.is_file():
  assert not p.is_symlink() and p.stat().st_size<=64_000_000
  raw=p.read_bytes();result['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
for name in ('worker.log','supervisor.log'):
 p=d/name
 if p.exists():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-6000));result[name]=f.read().decode(errors='replace')
print(json.dumps(result))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'status'))
    parser.add_argument('--directory')
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    request = dict(action=args.action, directory=args.directory, stamp=stamp)
    evidence = HERE / 'independent-audit-v002'
    evidence.mkdir(exist_ok=True)
    if args.action == 'launch':
        request['payload'] = {}
        for name, digest in [('audit_results.py', AUDITOR_SHA), ('design.json', DESIGN_SHA)]:
            raw = (HERE / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest
            request['payload'][name] = dict(sha256=digest, base64=base64.b64encode(raw).decode())
        with (evidence / 'launch-intent.json').open('x') as f:
            json.dump(dict(stamp=stamp, auditor_sha256=AUDITOR_SHA, design_sha256=DESIGN_SHA), f, indent=2)
    compile(REMOTE, '<remote-cpu-audit>', 'exec')
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                           'ubuntu@68.209.73.165', shlex.join(['/usr/bin/python3', '-c', REMOTE])],
                          input=json.dumps(request), text=True, capture_output=True, timeout=180)
    result = json.loads(proc.stdout) if proc.stdout.strip() else None
    if args.action == 'status' and result:
        destination = evidence / ('status-' + stamp)
        destination.mkdir(exist_ok=False)
        for name, item in result['files'].items():
            assert Path(name).name == name
            raw = base64.b64decode(item.pop('base64'), validate=True)
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            (destination / name).write_bytes(raw)
            item['local_path'] = str(destination / name)
    record = dict(stamp=stamp, action=args.action, returncode=proc.returncode,
                  stderr=proc.stderr, result=result)
    path = evidence / (args.action + '-' + stamp + '.json')
    with path.open('x') as f:
        json.dump(record, f, indent=2)
    print(json.dumps(dict(artifact=str(path), **record)))
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())
