"""CPU-only native operator transport; deliberately provides no GPU action."""

import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
HOST = "ubuntu@68.209.73.165"
OPERATOR_SHA = "536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb"
ASSET_PATH = (
    ROOT
    + "/runs/mapper-gradient-v001-lily-bind-20261014T075934079251Z/cpu-bindings.json"
)
ASSET_SHA = "cb1b3a9406772bece51e4701cc43e2e56f448f65e04452c69e0dde50924027b3"
MANIFEST_PATH = (
    ROOT + "/nq-native-export-v001/dev48-20261014T080046446458Z/bundle/manifest.json"
)
MANIFEST_SHA = "1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112"

REMOTE = r"""
import base64,datetime,hashlib,importlib.util,json,os,pathlib,subprocess,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'nq-native-operator-v002'
operator_sha='536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
asset_path=str(root/'runs/mapper-gradient-v001-lily-bind-20261014T075934079251Z/cpu-bindings.json')
asset_sha='cb1b3a9406772bece51e4701cc43e2e56f448f65e04452c69e0dde50924027b3'
manifest_path=str(root/'nq-native-export-v001/dev48-20261014T080046446458Z/bundle/manifest.json')
manifest_sha='1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112'
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text()) if p.is_file() else None
def module(p):
 assert sha(p)==operator_sha,'unreviewed operator bytes'
 s=importlib.util.spec_from_file_location('native_operator_transport',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def live():
 rows=[]
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if any(a.endswith(b'/operate_native_lily.py') or a.endswith(b'/operate_gradient_lily.py') for a in args):
   rows.append({'pid':int(p.name),'argv':[a.decode(errors='replace') for a in args if a]})
 return rows
if c['action']=='inspect':
 print(json.dumps({'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'processes':live(),
 'old_v001_hashes':{name:sha(root/name) for name in ('nq-native-operator-v001/deployment.json','nq-native-operator-v001/operate_native_lily.py','nq-native-operator-v001-bind-intent.json','nq-native-candidate-v001-cpu-preflight-intent.json','runs/nq-native-v001-lily-cpu-preflight-20261014T081238292423Z/supervisor-status.json','runs/nq-native-v001-lily-cpu-preflight-20261014T081238292423Z/result/worker-receipt.json')},'native_deployment_exists':bundle.exists(),'bind_intent':read(root/'nq-native-operator-v002-bind-intent.json'),
 'cpu_intent':read(root/'nq-native-operator-v002-cpu-preflight-intent.json'),
 'gpu_intent':read(root/'nq-native-operator-v002-gpu-intent.json')}));sys.exit(0)
if c['action']=='deploy':
 assert not bundle.exists(),'immutable deployment already exists; inspect it'
 assert not any(v.is_symlink() for v in (root,*root.parents))
 staging=root/('nq-native-deploy-v002-'+c['stamp']);staging.mkdir(exist_ok=False)
 assert set(c['payload'])=={'bundle.tar','operate_native_lily.py'}
 for name,item in c['payload'].items():
  raw=base64.b64decode(item['base64']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
  with (staging/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 m=module(staging/'operate_native_lily.py')
 result=m.install(staging/'bundle.tar',c['payload']['bundle.tar']['sha256'],c['deployment_sha256'],bundle)
 m.verify_deployment(bundle,c['deployment_sha256'])
 print(json.dumps({'deployed':True,'staging':str(staging),'deployment_sha256':sha(bundle/'deployment.json'),'manifest':result}));sys.exit(0)
m=module(bundle/'operate_native_lily.py');m.verify_deployment(bundle,c['deployment_sha256'])
if c['action']=='bind':
 assert sha(asset_path)==asset_sha and sha(manifest_path)==manifest_sha
 directory=root/'runs'/('nq-native-v001-lily-bind-v002-'+c['stamp']);directory.mkdir(exist_ok=False)
 with (root/'nq-native-operator-v002-bind-intent.json').open('x') as f:json.dump({'directory':str(directory),'deployment_sha256':c['deployment_sha256']},f)
 command=[str(root/'runtime/bin/python'),'-u',str(bundle/'operate_native_lily.py'),'bind','--deployment-sha256',c['deployment_sha256'],
 '--asset-bindings',asset_path,'--asset-bindings-sha256',asset_sha,'--manifest',manifest_path,'--manifest-sha256',manifest_sha,'--output',str(directory/'cpu-bindings.json')]
 code="import importlib.util,sys,json; s=importlib.util.spec_from_file_location('native_bind_supervisor',sys.argv[1]); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.verify_deployment(sys.argv[2],sys.argv[3]); g,_,_=m.helpers(sys.argv[2]);g.supervise(sys.argv[4],[],json.loads(sys.argv[5]),'cpu-preflight',seconds=600,rss_limit=8*1024**3)"
 with (directory/'supervisor.log').open('x') as f:
  p=subprocess.Popen(['/usr/bin/python3','-c',code,str(bundle/'operate_native_lily.py'),str(bundle),c['deployment_sha256'],str(directory),json.dumps(command)],
   stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
 result={'directory':str(directory),'supervisor_pid':p.pid,'command':command,'cpu_only':True}
 with (directory/'launch-receipt.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));sys.exit(0)
if c['action']=='cpu':
 bind=pathlib.Path(c['binding_directory']);assert bind.parent==root/'runs' and bind.name.startswith('nq-native-v001-lily-bind-v002-')
 state=read(bind/'supervisor-status.json');assert state['stage']=='completed' and state['returncode']==0
 binding=bind/'cpu-bindings.json'
 result=m.admit(bundle,c['deployment_sha256'],'cpu-preflight',binding,sha(binding),'nq-native-v001-lily-cpu-preflight-v002-'+c['stamp'])
 print(json.dumps(result));sys.exit(0)
assert c['action']=='status'
directory=pathlib.Path(c['directory']);assert directory.parent==root/'runs' and directory.name.startswith(('nq-native-v001-lily-bind-v002-','nq-native-v001-lily-cpu-preflight-v002-'))
result={'directory':str(directory),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{}}
for name in ('launch-receipt.json','supervisor-status.json','cpu-bindings.json','result/worker-receipt.json','result/cpu-preflight.json'):
 p=directory/name
 if p.is_file():
  assert not p.is_symlink() and p.stat().st_size<30000000
  raw=p.read_bytes();result['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
for name in ('worker.log','supervisor.log'):
 p=directory/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-8000));result[name]=f.read().decode(errors='replace')
status=read(directory/'supervisor-status.json');result['status']=status
if status and status.get('worker_pid'):
 p=pathlib.Path('/proc')/str(status['worker_pid'])
 try:result['worker_cmdline']=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
 except (FileNotFoundError,ProcessLookupError,PermissionError):result['worker_cmdline']=None
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("inspect", "deploy", "bind", "cpu", "status")
    )
    parser.add_argument("--directory")
    parser.add_argument("--binding-directory")
    args = parser.parse_args()
    package = json.loads((HERE / "package-receipt.json").read_text())
    assert package["reviewed_operator_sha256"] == OPERATOR_SHA
    assert (
        hashlib.sha256(
            (HERE.parent / "operate_native_lily.py").read_bytes()
        ).hexdigest()
        == OPERATOR_SHA
    )
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    request = dict(
        action=args.action,
        stamp=stamp,
        deployment_sha256=package["deployment_sha256"],
        directory=args.directory,
        binding_directory=args.binding_directory,
    )
    if args.action == "deploy":
        request["payload"] = {}
        for name, path in [
            ("bundle.tar", Path(package["archive"])),
            ("operate_native_lily.py", HERE.parent / "operate_native_lily.py"),
        ]:
            raw = path.read_bytes()
            request["payload"][name] = dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                base64=base64.b64encode(raw).decode(),
            )
        assert request["payload"]["bundle.tar"]["sha256"] == package["archive_sha256"]
    if args.action not in ("inspect", "status"):
        with (HERE / ("transport-" + args.action + "-intent.json")).open("x") as f:
            json.dump({k: v for k, v in request.items() if k != "payload"}, f, indent=2)
    compile(REMOTE, "native_remote_transport", "exec")
    process = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            HOST,
            shlex.join(["/usr/bin/python3", "-c", REMOTE]),
        ],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        timeout=180,
    )
    try:
        result = json.loads(process.stdout) if process.stdout.strip() else None
    except json.JSONDecodeError:
        result = {"unparsed_stdout": process.stdout}
    if result and args.action == "status":
        dest = HERE / ("status-" + stamp)
        dest.mkdir(exist_ok=False)
        for name, item in result["files"].items():
            assert name in (
                "launch-receipt.json",
                "supervisor-status.json",
                "cpu-bindings.json",
                "result/worker-receipt.json",
                "result/cpu-preflight.json",
            )
            raw = base64.b64decode(item.pop("base64"))
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(raw)
            item["local_path"] = str(path)
    record = dict(
        action=args.action,
        stamp=stamp,
        returncode=process.returncode,
        stderr=process.stderr,
        result=result,
    )
    receipt = HERE / ("transport-" + args.action + "-" + stamp + ".json")
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(artifact=str(receipt), **record)))
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
