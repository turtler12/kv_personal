"""Admit the reviewed natural DEV run once, or collect its exact JSON evidence."""

import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
HOST = "ubuntu@68.209.73.165"
ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
OPERATOR_SHA = "536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb"

REMOTE = r'''
import base64,datetime,hashlib,importlib.util,json,pathlib,sys
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'nq-native-operator-v002'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(p.read_text()) if p.is_file() else None
def run_path(value):
 p=pathlib.Path(value)
 assert p.parent==root/'runs' and p.name.startswith('nq-native-v001-lily-')
 assert not p.is_symlink() and p.resolve().parent==(root/'runs').resolve()
 return p
if c['action']=='gpu':
 op=bundle/'operate_native_lily.py'
 assert sha(op)=='536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
 spec=importlib.util.spec_from_file_location('native_gpu_operator',op)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.verify_deployment(bundle,c['deployment_sha256'])
 binding=pathlib.Path(c['binding']);assert binding.name=='cpu-bindings.json'
 run_path(str(binding.parent));cpu=run_path(c['cpu_directory'])
 result=m.admit(bundle,c['deployment_sha256'],'gpu',binding,c['binding_sha256'],
                'nq-native-v001-lily-gpu-'+c['stamp'],cpu_directory=cpu)
 print(json.dumps(result));sys.exit(0)
assert c['action']=='status'
directory=run_path(c['directory'])
assert directory.name.startswith('nq-native-v001-lily-gpu-')
result={'directory':str(directory),'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':read(directory/'supervisor-status.json'),'files':{}}
names=['launch-receipt.json','supervisor-status.json','result/worker-receipt.json','result/cpu-preflight.json']
panel=directory/'result/panel'
if panel.is_dir():names.extend(str(p.relative_to(directory)) for p in sorted(panel.rglob('*.json')))
total=0
for name in names:
 p=directory/name
 if not p.is_file():continue
 assert not p.is_symlink() and p.resolve().is_relative_to(directory.resolve())
 assert p.stat().st_size<20_000_000
 raw=p.read_bytes();total+=len(raw);assert total<100_000_000
 result['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
for name in ('worker.log','supervisor.log'):
 p=directory/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-6000));result[name]=f.read().decode(errors='replace')
status=result['status']
if status and status.get('worker_pid'):
 p=pathlib.Path('/proc')/str(status['worker_pid'])/'cmdline'
 try:result['worker_cmdline']=p.read_bytes().replace(b'\0',b' ').decode()
 except (FileNotFoundError,ProcessLookupError,PermissionError):result['worker_cmdline']=None
print(json.dumps(result))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("gpu", "status"))
    parser.add_argument("--deployment-sha256")
    parser.add_argument("--binding")
    parser.add_argument("--binding-sha256")
    parser.add_argument("--cpu-directory")
    parser.add_argument("--directory")
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record_dir = HERE / "nq-native-candidate-v001" / "gpu-evidence-v002"
    record_dir.mkdir(exist_ok=True)
    request = dict(vars(args), stamp=stamp)
    if args.action == "gpu":
        for key in ("deployment_sha256", "binding", "binding_sha256", "cpu_directory"):
            if not request[key]:
                parser.error("GPU admission requires --" + key.replace("_", "-"))
        with (record_dir / "gpu-admission-intent.json").open("x") as stream:
            json.dump(request, stream, indent=2)
    compile(REMOTE, "native_gpu_remote_transport", "exec")
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
         shlex.join(["/usr/bin/python3", "-c", REMOTE])],
        input=json.dumps(request), text=True, capture_output=True, timeout=180,
    )
    try:
        result = json.loads(process.stdout) if process.stdout.strip() else None
    except json.JSONDecodeError:
        result = {"unparsed_stdout": process.stdout}
    if result and args.action == "status":
        destination = record_dir / ("status-" + stamp)
        destination.mkdir(exist_ok=False)
        for name, item in result.get("files", {}).items():
            relative = Path(name)
            assert not relative.is_absolute() and ".." not in relative.parts
            raw = base64.b64decode(item.pop("base64"))
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
            item["local_path"] = str(target)
    record = dict(action=args.action, stamp=stamp, request=request,
                  returncode=process.returncode, stderr=process.stderr, result=result)
    path = record_dir / ("transport-" + args.action + "-" + stamp + ".json")
    path.write_text(json.dumps(record, indent=2) + "\n")
    compact = dict(artifact=str(path), returncode=process.returncode, stderr=process.stderr)
    if result:
        if args.action == "gpu":
            compact["result"] = result
        else:
            compact.update(status=result.get("status"),
                           collected_files=len(result.get("files", {})),
                           completed_rows=sum(name.endswith('/case-row.json') for name in result.get('files', {})),
                           worker_log_tail=result.get("worker.log", "")[-1800:])
    print(json.dumps(compact))
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
