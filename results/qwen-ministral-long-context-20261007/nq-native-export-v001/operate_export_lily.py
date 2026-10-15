"""Allowlisted immutable upload, CPU fixture test, launch once and collect DEV export."""

import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
HOST = "ubuntu@68.209.73.165"
VERSION = "nq-native-export-v001"
PROTOCOL_SHA = "b101535452862f81a809e48d629b84feb1627ec6501779342da7a26367343c82"
GROUP_RESULT_SHA = "484d218969d74b63d132d985a5796c2d5cd074f8ddf71ce93cc04c505de5fe85"
REVIEW_SHA = {
    "grouping-review.json": "d6c5cec532f7520236760dd5e020f61bf4e3d291aa588b01034260e466a1d2f8",
    "cohort-review.json": "a674ec792105151857bd74c75dedc8057dbd4101b1933abb9bdc9d962710b829",
}
FILES = {
    VERSION + "/" + name: HERE / name
    for name in (
        "export_native.py",
        "run_export.py",
        "test_export_native.py",
        "protocol.json",
        "READINESS.md",
        "preparation-verification.json",
        "independent-review.json",
        "export-inputs.json",
    )
}
FILES.update(
    {
        VERSION + "/" + name: CAMPAIGN / "nq-document-grouping-v001" / name
        for name in REVIEW_SHA
    }
)
FILES.update(
    {
        relative: CAMPAIGN / relative
        for relative in (
            "nq-native-candidate-v001/contracts.py",
            "nq-scoring-adapter-v001/prompt.txt",
            "nq-scoring-adapter-v001/protocol.json",
        )
    }
)

REMOTE = r"""
import base64,datetime,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
c=json.load(sys.stdin)
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
dest=root/'nq-native-export-v001'
allowed={'nq-native-export-v001/'+n for n in ('export_native.py','run_export.py','test_export_native.py','protocol.json',
 'READINESS.md','preparation-verification.json','independent-review.json','export-inputs.json','grouping-review.json','cohort-review.json')}
allowed|={'nq-native-candidate-v001/contracts.py','nq-scoring-adapter-v001/prompt.txt','nq-scoring-adapter-v001/protocol.json'}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1048576):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text()) if p.is_file() else None
def live():
 found=[]
 targets=[dest/'run_export.py',root/'nq-document-grouping-v001/run_audit.py',root/'nq-prefix-eligibility-v003/audit_prefixes.py',root/'nq-eligibility-v002/audit_full_documents.py']
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if any(str(t).encode() in args for t in targets):found.append({'pid':int(p.name),'argv':[v.decode(errors='replace') for v in args if v]})
 return found
assert set(c['files'])==allowed
if c['action']=='inspect':
 print(json.dumps({'time':time.time(),'live_cpu_auditors':live(),'export_intent':read(dest/'launch-intent.json'),
 'grouping_intent':read(root/'nq-document-grouping-v001/launch-intent.json'),
 'grouping_supervisor':read(root/'nq-document-grouping-v001/full-20261014T073050068353Z/supervisor-status.json'),
 'free_disk_bytes':os.statvfs(root).f_bavail*os.statvfs(root).f_frsize}));sys.exit(0)
if c['action']=='deploy':
 assert not live(),'active CPU auditor/exporter'
 for rel,item in c['files'].items():
  p=root/rel
  assert not any(v.is_symlink() for v in (p,*p.parents))
  p.parent.mkdir(exist_ok=True)
  raw=base64.b64decode(item['base64']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
  if p.exists():assert digest(p)==item['sha256'],'immutable destination differs: '+rel
  else:
   with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 print(json.dumps({'deployed':True,'files':{rel:digest(root/rel) for rel in allowed},'live_cpu_auditors':live()}));sys.exit(0)
for rel,item in c['files'].items():
 assert not any(v.is_symlink() for v in (root/rel,*(root/rel).parents)) and digest(root/rel)==item['sha256'],'deployed bytes differ: '+rel
assert digest(dest/'protocol.json')==c['protocol_sha256']
protocol=read(dest/'protocol.json')
for rel,h in protocol['parent_bindings'].items():assert digest(dest/rel)==h,'dependency changed: '+rel
refs=read(dest/'export-inputs.json')
assert len(refs)==7 and digest(pathlib.Path(refs['grouping_result']['path']))==c['grouping_result_sha256']
review=read(dest/'independent-review.json')
assert review['independent_review_passed'] is True and review['protocol_sha256']==c['protocol_sha256']
if c['action']=='test':
 assert not live(),'active CPU auditor/exporter'
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 p=subprocess.run([str(root/'runtime/bin/python'),'-m','pytest','-q',str(dest/'test_export_native.py')],env=env,capture_output=True,text=True,timeout=120)
 result={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'files':{rel:digest(root/rel) for rel in allowed},'protocol_sha256':c['protocol_sha256']}
 with (dest/'remote-test-receipt.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));sys.exit(p.returncode)
if c['action']=='launch':
 with (dest/'launch.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not live(),'prior CPU auditor/exporter still running'
  receipt=read(dest/'remote-test-receipt.json')
  assert receipt['returncode']==0 and receipt['protocol_sha256']==c['protocol_sha256']
  assert receipt['files']=={rel:digest(root/rel) for rel in allowed}
  for name in ('cohort_review','grouping_review'):
   item=refs[name];p=pathlib.Path(item['path']);assert digest(p)==item['sha256']
   approved=read(p);assert approved['approved_for_native_dev'] is True
   assert approved['grouping_result_sha256']==c['grouping_result_sha256']
  name=c['attempt'];assert name.startswith('dev48-') and pathlib.Path(name).name==name
  output=dest/name;assert not output.exists()
  command=['/usr/bin/python3','-u',str(dest/'run_export.py'),'--inputs',str(dest/'export-inputs.json'),
   '--inputs-sha256',digest(dest/'export-inputs.json'),'--protocol-sha256',c['protocol_sha256'],'--output-dir',str(output)]
  with (dest/'launch-intent.json').open('x') as f:json.dump({'time':time.time(),'attempt':name,'command':command},f,indent=2)
  with (dest/(name+'-supervisor.log')).open('xb') as log:
   p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
  result={'time':time.time(),'attempt':name,'supervisor_pid':p.pid,'command':command,'cpu_only':True,'protocol_sha256':c['protocol_sha256']}
  with (dest/'launch-receipt.json').open('x') as f:json.dump(result,f,indent=2)
  print(json.dumps(result));sys.exit(0)
assert c['action'] in ('status','collect')
intent=read(dest/'launch-intent.json');assert intent
output=dest/intent['attempt']
result={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'attempt':intent['attempt'],'live_cpu_auditors':live(),
 'launch_receipt':read(dest/'launch-receipt.json'),'supervisor':read(output/'supervisor-status.json'),
 'worker':read(output/'worker-status.json'),'export':read(output/'bundle/export-status.json')}
result['artifact_sha256']={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}
for name in ('worker.log',):
 p=output/name
 if p.is_file():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-4000));result[name]=f.read().decode(errors='replace')
if c['action']=='collect':
 assert not live(),'collect only after CPU worker exits'
 paths=[p for p in output.rglob('*') if p.is_file()]
 assert sum(p.stat().st_size for p in paths)<=128*1024**2,'bounded collection cap'
 result['raw_files']={str(p.relative_to(output)):base64.b64encode(p.read_bytes()).decode() for p in paths}
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("inspect", "deploy", "test", "launch", "status", "collect")
    )
    args = parser.parse_args()
    import run_export

    run_export.verify_bundle(PROTOCOL_SHA)
    for name, checksum in REVIEW_SHA.items():
        assert (
            hashlib.sha256(
                (CAMPAIGN / "nq-document-grouping-v001" / name).read_bytes()
            ).hexdigest()
            == checksum
        )
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    payload = dict(
        action=args.action,
        protocol_sha256=PROTOCOL_SHA,
        grouping_result_sha256=GROUP_RESULT_SHA,
        files={},
    )
    for rel, path in FILES.items():
        raw = path.read_bytes()
        payload["files"][rel] = dict(sha256=hashlib.sha256(raw).hexdigest())
        if args.action == "deploy":
            payload["files"][rel]["base64"] = base64.b64encode(raw).decode()
    if args.action == "launch":
        payload["attempt"] = "dev48-" + stamp
        with (HERE / "local-launch-intent.json").open("x") as f:
            json.dump(payload, f, indent=2)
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
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=180,
    )
    try:
        result = json.loads(process.stdout) if process.stdout.strip() else None
    except json.JSONDecodeError:
        result = dict(unparsed_stdout=process.stdout)
    if args.action == "collect" and process.returncode == 0:
        collection = HERE / ("evidence-" + result["attempt"])
        collection.mkdir(exist_ok=False)
        for relative, encoded in result.pop("raw_files").items():
            rel = Path(relative)
            assert not rel.is_absolute() and ".." not in rel.parts
            raw = base64.b64decode(encoded)
            assert (
                hashlib.sha256(raw).hexdigest() == result["artifact_sha256"][relative]
            )
            p = collection / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(raw)
        result["local_evidence"] = str(collection)
    record = dict(
        action=args.action,
        time=stamp,
        returncode=process.returncode,
        stderr=process.stderr,
        result=result,
    )
    path = HERE / ("lily-" + args.action + "-" + stamp + ".json")
    path.write_text(json.dumps(record, indent=2) + "\n")
    compact = dict(artifact=str(path), returncode=process.returncode)
    if process.returncode:
        compact.update(stderr=process.stderr[-5000:], result=result)
    elif args.action in ("inspect", "test", "launch"):
        compact["result"] = result
    elif args.action in ("status", "collect"):
        compact.update(
            {
                k: result.get(k)
                for k in (
                    "attempt",
                    "live_cpu_auditors",
                    "supervisor",
                    "worker",
                    "export",
                    "worker.log",
                    "local_evidence",
                )
            }
        )
    print(json.dumps(compact))
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
