"""Explicit transport and receipt collection for the reviewed Lily diagnostic."""
import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent / 'mapper-gradient-diagnostic-v001'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
HOST = 'ubuntu@68.209.73.165'

REMOTE = r'''
import base64,datetime,hashlib,importlib.util,json,os,pathlib,subprocess,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'mapper-gradient-diagnostic-v001'
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text()) if p.is_file() else None
def module(p):
 s=importlib.util.spec_from_file_location('gradient_operator_transport',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
if c['action']=='deploy':
 assert not bundle.exists(),'immutable deployment already exists; inspect it'
 staging=root/('gradient-deploy-'+c['stamp']);staging.mkdir(exist_ok=False)
 for name in ('bundle.tar','operate_gradient_lily.py'):
  item=c['payload'][name];raw=base64.b64decode(item['base64']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
  with (staging/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 m=module(staging/'operate_gradient_lily.py')
 result=m.install(staging/'bundle.tar',c['payload']['bundle.tar']['sha256'],bundle)
 assert sha(bundle/'deployment.json')==c['deployment_sha256']
 print(json.dumps({'deployed':True,'staging':str(staging),'deployment_sha256':sha(bundle/'deployment.json'),'manifest':result}));sys.exit(0)
m=module(bundle/'operate_gradient_lily.py');m.verify_deployment(bundle,c['deployment_sha256'])
if c['action']=='bind':
 directory=root/'runs'/('mapper-gradient-v001-lily-bind-'+c['stamp']);directory.mkdir(exist_ok=False)
 with (root/'mapper-gradient-diagnostic-v001-bind-intent.json').open('x') as f:json.dump({'directory':str(directory),'deployment_sha256':c['deployment_sha256']},f)
 command=[str(root/'runtime/bin/python'),'-u',str(bundle/'operate_gradient_lily.py'),'bind','--deployment-sha256',c['deployment_sha256'],'--output',str(directory/'cpu-bindings.json')]
 code="import importlib.util,sys; s=importlib.util.spec_from_file_location('gradient_bound_operator',sys.argv[1]); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.supervise(sys.argv[2],[],__import__('json').loads(sys.argv[3]),'cpu-preflight',seconds=600,rss_limit=8*1024**3)"
 with (directory/'supervisor.log').open('x') as f:
  p=subprocess.Popen(['/usr/bin/python3','-c',code,str(bundle/'operate_gradient_lily.py'),str(directory),json.dumps(command)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
 result={'directory':str(directory),'supervisor_pid':p.pid,'command':command,'cpu_only':True}
 with (directory/'launch-receipt.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));sys.exit(0)
if c['action'] in ('cpu','gpu'):
 bind=pathlib.Path(c['binding_directory']);assert bind.parent==root/'runs' and bind.name.startswith('mapper-gradient-v001-lily-bind-')
 state=read(bind/'supervisor-status.json');assert state['stage']=='completed' and state['returncode']==0
 binding=bind/'cpu-bindings.json';mode='cpu-preflight' if c['action']=='cpu' else 'gpu'
 if c['action']=='gpu':
  cpu=pathlib.Path(c['cpu_directory']);assert cpu.parent==root/'runs' and cpu.name.startswith('mapper-gradient-v001-lily-cpu-preflight-')
 else:cpu=None
 result=m.admit(bundle,c['deployment_sha256'],mode,binding,sha(binding),'mapper-gradient-v001-lily-'+mode+'-'+c['stamp'],cpu)
 print(json.dumps(result));sys.exit(0)
assert c['action']=='status'
directory=pathlib.Path(c['directory']);assert directory.parent==root/'runs' and directory.name.startswith('mapper-gradient-v001-lily-')
'''

STATUS = r'''
result={'directory':str(directory),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{}}
for name in ('launch-receipt.json','supervisor-status.json','cpu-bindings.json','gpu-bindings.json','result/worker-receipt.json','result/cpu-preflight.json','result/attribution/manifest.json','result/attribution/rows.jsonl'):
 p=directory/name
 if p.is_file():
  assert p.stat().st_size<30000000
  raw=p.read_bytes();result['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
for name in ('worker.log','supervisor.log'):
 p=directory/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-8000));result[name]=f.read().decode(errors='replace')
status=read(directory/'supervisor-status.json');result['status']=status
if status and status.get('worker_pid'):
 p=pathlib.Path('/proc')/str(status['worker_pid'])
 result['worker_cmdline']=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode() if (p/'cmdline').exists() else None
print(json.dumps(result))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('deploy', 'bind', 'cpu', 'gpu', 'status'))
    parser.add_argument('--directory')
    parser.add_argument('--binding-directory')
    parser.add_argument('--cpu-directory')
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    package = json.loads((HERE / 'package-receipt.json').read_text())
    request = dict(action=args.action, stamp=stamp, deployment_sha256=package['deployment_sha256'],
                   directory=args.directory, binding_directory=args.binding_directory, cpu_directory=args.cpu_directory)
    if args.action == 'deploy':
        request['payload'] = {}
        for name, path in [('bundle.tar', Path(package['archive'])), ('operate_gradient_lily.py', HERE / 'operate_gradient_lily.py')]:
            raw = path.read_bytes()
            request['payload'][name] = dict(sha256=hashlib.sha256(raw).hexdigest(), base64=base64.b64encode(raw).decode())
        assert request['payload']['bundle.tar']['sha256'] == package['archive_sha256']
    if args.action != 'status':
        with (HERE / ('transport-' + args.action + '-intent.json')).open('x') as stream:
            json.dump({k: v for k, v in request.items() if k != 'payload'}, stream, indent=2)
    command = REMOTE + STATUS
    compile(command, '<remote>', 'exec')
    process = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST,
                              shlex.join(['/usr/bin/python3', '-c', command])],
                             input=json.dumps(request), text=True, capture_output=True, timeout=180)
    output = dict(action=args.action, stamp=stamp, returncode=process.returncode, stderr=process.stderr,
                  result=json.loads(process.stdout) if process.stdout.strip() else None)
    if output['result'] and args.action == 'status':
        dest = HERE / ('status-' + stamp)
        dest.mkdir()
        for name, item in output['result']['files'].items():
            raw = base64.b64decode(item.pop('base64'))
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            item['local_path'] = str(path)
    receipt = HERE / ('transport-' + args.action + '-' + stamp + '.json')
    receipt.write_text(json.dumps(output, indent=2) + '\n')
    compact = dict(artifact=str(receipt), returncode=process.returncode)
    if args.action == 'status' and output['result']:
        result = output['result']
        compact.update(status=result['status'], files=result['files'],
                       worker_log_tail=result.get('worker.log', '')[-1800:])
    else:
        compact.update(output)
    print(json.dumps(compact))
    return process.returncode


if __name__ == '__main__':
    raise SystemExit(main())
