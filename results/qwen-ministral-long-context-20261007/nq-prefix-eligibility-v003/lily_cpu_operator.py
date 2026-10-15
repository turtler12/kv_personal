"""Deploy, explicitly launch, and collect this immutable CPU-only audit on Lily."""

import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HOST = "ubuntu@68.209.73.165"
ROOT = "/home/ubuntu/qwen-ministral-long-context-20261007"
DEST = ROOT + "/nq-prefix-eligibility-v003"
SOURCE = "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
TARGET = "/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85"
FILES = {
    "audit_full_documents.py": "f33b14dac5a387869a72d93732ffbf25951783b334cf03689b79dde5d90a89f2",
    "audit_prefixes.py": "a070e28bcad7741fed67007d387ba1d26b8970db25edfc2338cad76018e49bc8",
    "hf-pinned-dev-object-manifest.json": "d3dbbe039c43f210d6b73b7d14264bfb8edf137a34a23e592a117ab07752c5eb",
    "NQ-FIXED-PREFIX-FEASIBILITY-PLAN.md": "b610a23a9d6a3c3b6708c253061c8af666571cee49a25a8aab426d68a385483b",
    "nq-fixed-prefix-feasibility-preregistered.json": "92a698095d13b190d0fd58e6dbfc6fa16411e74aaac01fb2748a8e55cd940a16",
    "PILOT-DOCUMENT-RESERVATION.json": "580f93a4dd6e782441fd338092823e91fd0aff540273d2dbb44581cc29a110cb",
    "prior-input-failures.json": "06d58de4eb2a9e77761ca319e9fd30cc9498803b48f2e05a91d2717a9a73590a",
}

SUPERVISOR = r"""
import json,os,pathlib,subprocess,sys,time,traceback
p=pathlib.Path(sys.argv[1])
c=json.loads((p/'config.json').read_text())
def save(value):
 value.update(time=time.time(),supervisor_pid=os.getpid(),cpu_only=True)
 temp=p/'supervisor-status.json.tmp'
 temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p/'supervisor-status.json')
try:
 save(dict(stage='starting'))
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
 with (p/'worker.log').open('xb') as out:
  worker=subprocess.Popen(c['command'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env)
  save(dict(stage='running',worker_pid=worker.pid,command=c['command']))
  rc=worker.wait()
 save(dict(stage='completed' if rc==0 else 'failed',returncode=rc,worker_pid=worker.pid,command=c['command']))
except BaseException:
 save(dict(stage='supervisor-failed',error=traceback.format_exc()))
 raise
"""

REMOTE = r"""
import base64,fcntl,hashlib,json,os,pathlib,sqlite3,subprocess,sys,time
c=json.load(sys.stdin);dest=pathlib.Path(c['destination'])
assert str(dest)=='/home/ubuntu/qwen-ministral-long-context-20261007/nq-prefix-eligibility-v003'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def optional(p):return json.loads(p.read_text()) if p.is_file() else None
def live():
 rows=[]
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if str(dest/'audit_prefixes.py').encode() in args:rows.append(dict(pid=int(p.name),args=[x.decode() for x in args if x]))
 return rows
if c['action']=='deploy':
 if dest.is_symlink():raise RuntimeError('symlink destination')
 dest.mkdir(exist_ok=True)
 for name,item in c['files'].items():
  assert name in ('audit_full_documents.py','audit_prefixes.py','hf-pinned-dev-object-manifest.json','cpu_supervisor.py','lily_cpu_operator.py','NQ-FIXED-PREFIX-FEASIBILITY-PLAN.md','nq-fixed-prefix-feasibility-preregistered.json','PILOT-DOCUMENT-RESERVATION.json','prior-input-failures.json')
  raw=base64.b64decode(item['base64']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
  path=dest/name
  if path.is_symlink():raise RuntimeError('symlink file')
  if path.exists():assert digest(path)==item['sha256'],'immutable deployed file differs'
  else:
   with path.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
 receipt=dict(time=time.time(),stage='deployed',files={name:digest(dest/name) for name in c['files']},live_auditors=live())
 print(json.dumps(receipt));sys.exit(0)
assert dest.is_dir() and not dest.is_symlink()
if c['action']=='launch':
 stage=c['stage'];assert stage in ('pilot','full')
 with (dest/'launch.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if live():raise RuntimeError('an auditor is already running')
  for name,sha in c['expected'].items():
   p=dest/name;assert p.is_file() and not p.is_symlink() and digest(p)==sha
  work=dest/'audit-fixed-prefix-v001'
  if stage=='pilot' and (work/'audit.sqlite').exists():raise RuntimeError('pilot work already exists; inspect instead')
  if stage=='full':
   assert c.get('pilot_review_sha256'),'full resume needs recorded pilot review'
   review=dest/'pilot-review.json';assert digest(review)==c['pilot_review_sha256']
   r=optional(review);assert r['resume_approved'] is True and r['pilot_supervisor_returncode']==0
   pilot_intent=optional(dest/'launch-pilot-intent.json')
   pilot_attempt=pilot_intent['config']['attempt'];assert r['pilot_attempt']==pilot_attempt
   pilot_path=dest/pilot_attempt;assert pilot_path.parent==dest
   supervisor=optional(pilot_path/'supervisor-status.json')
   assert supervisor['stage']=='completed' and supervisor['returncode']==0
   assert r['pilot_supervisor_sha256']==digest(pilot_path/'supervisor-status.json')
   assert r['files']==c['expected']
   for name in ('terminal-status.json','audit-policy.json','prefix-feasibility.json','dataset-object-manifest.json'):
    assert r['work_files_sha256'][name]==digest(work/name)
   terminal=optional(work/'terminal-status.json');assert terminal['status']=='pilot_complete' and terminal['summary_complete'] is True
   assert terminal['execution_stage']=='pilot'
   assert optional(work/'dataset-object-manifest.json')['all_seven_lfs_hashes_verified'] is True
  intent=dest/('launch-'+stage+'-intent.json')
  with intent.open('x') as out:json.dump(dict(time=time.time(),config=c),out,indent=2)
  attempt=dest/c['attempt'];assert attempt.parent==dest and not attempt.exists();attempt.mkdir()
  (attempt/'config.json').write_text(json.dumps(c,indent=2)+'\n')
  with (attempt/'supervisor.log').open('xb') as out:
   p=subprocess.Popen(['/usr/bin/python3',str(dest/'cpu_supervisor.py'),str(attempt)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
  receipt=dict(time=time.time(),stage='supervisor-started',supervisor_pid=p.pid,attempt=c['attempt'],command=c['command'],cpu_only=True,files=c['expected'])
  (attempt/'launch-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
  print(json.dumps(receipt));sys.exit(0)
assert c['action']=='status'
work=dest/'audit-fixed-prefix-v001';attempt=dest/c['attempt'];assert attempt.parent==dest
result=dict(time=time.time(),attempt=c['attempt'],live_auditors=live(),supervisor=optional(attempt/'supervisor-status.json'),terminal=optional(work/'terminal-status.json'),summary=optional(work/'prefix-feasibility.json'),policy=optional(work/'audit-policy.json'),objects_receipt=optional(work/'dataset-object-manifest.json'))
requested=optional(attempt/'config.json')
result['requested_stage']=requested['stage'] if requested else None
result['shared_work_receipts_current']={name: bool(result[name] and requested and result[name].get('execution_stage')==requested['stage']) for name in ('terminal','summary')}
result['work_files_sha256']={name:digest(work/name) for name in ('terminal-status.json','audit-policy.json','prefix-feasibility.json','dataset-object-manifest.json') if (work/name).is_file()}
result['supervisor_status_sha256']=digest(attempt/'supervisor-status.json') if (attempt/'supervisor-status.json').is_file() else None
for name in ('worker.log','supervisor.log'):
 p=attempt/name
 if p.exists():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-6000));result[name]=f.read().decode(errors='replace')
if (work/'audit.sqlite').exists():
 db=sqlite3.connect('file:'+str(work/'audit.sqlite')+'?mode=ro',uri=True)
 result['state']={key:json.loads(value) for key,value in db.execute('select key,value from state')}
 result['record_count']=db.execute('select count(*) from records').fetchone()[0];db.close()
result['objects']=[dict(name=p.name,size=p.stat().st_size) for p in (work/'objects').glob('*')] if (work/'objects').exists() else []
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "launch", "status"))
    parser.add_argument("--stage", choices=("pilot", "full"))
    parser.add_argument("--attempt")
    parser.add_argument("--pilot-review-sha256")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    expected = dict(
        FILES,
        **{
            "cpu_supervisor.py": hashlib.sha256(SUPERVISOR.encode()).hexdigest(),
            "lily_cpu_operator.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
    )
    config = dict(action=args.action, destination=DEST)
    if args.action == "deploy":
        payload = {name: (here / name).read_bytes() for name in FILES}
        payload["cpu_supervisor.py"] = SUPERVISOR.encode()
        payload["lily_cpu_operator.py"] = Path(__file__).read_bytes()
        assert all(
            hashlib.sha256(raw).hexdigest() == expected[name]
            for name, raw in payload.items()
        )
        config["files"] = {
            name: dict(sha256=expected[name], base64=base64.b64encode(raw).decode())
            for name, raw in payload.items()
        }
    elif args.action == "launch":
        if args.stage is None:
            parser.error("launch requires --stage")
        attempt = f"{args.stage}-{stamp}"
        config.update(
            stage=args.stage,
            attempt=attempt,
            expected=expected,
            pilot_review_sha256=args.pilot_review_sha256,
        )
        config["command"] = [
            ROOT + "/runtime/bin/python",
            "-u",
            DEST + "/audit_prefixes.py",
            "--stage",
            args.stage,
            "--work-dir",
            DEST + "/audit-fixed-prefix-v001",
            "--manifest",
            DEST + "/hf-pinned-dev-object-manifest.json",
            "--source",
            SOURCE,
            "--target",
            TARGET,
            "--campaign-source",
            ROOT + "/src-v006",
            "--reuse-object-dir",
            ROOT + "/nq-eligibility-v002/audit-whole-visible-v001/objects",
        ]
        if args.stage == "full":
            if not args.pilot_review_sha256:
                parser.error("full requires the reviewed pilot SHA256")
            config["command"].extend(
                ["--pilot-review-sha256", args.pilot_review_sha256]
            )
    else:
        if not args.attempt or Path(args.attempt).name != args.attempt:
            parser.error("status requires a plain attempt directory name")
        config["attempt"] = args.attempt
    if args.action == "launch":
        with (here / ("local-launch-" + args.stage + "-intent.json")).open(
            "x"
        ) as stream:
            json.dump(config, stream, indent=2)
    try:
        process = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=12",
                HOST,
                shlex.join(["/usr/bin/python3", "-c", REMOTE]),
            ],
            input=json.dumps(config),
            capture_output=True,
            text=True,
            timeout=45,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        failure = dict(
            time=stamp,
            action=args.action,
            config={k: v for k, v in config.items() if k != "files"},
            error=type(exc).__name__ + ": " + str(exc),
            admission_unknown=args.action == "launch",
            automatic_retry_allowed=False,
        )
        with (here / f"lily-{args.action}-error-{stamp}.json").open("x") as stream:
            json.dump(failure, stream, indent=2)
        raise
    record = dict(
        time=stamp,
        action=args.action,
        returncode=process.returncode,
        stderr=process.stderr,
        config={k: v for k, v in config.items() if k != "files"},
    )
    if process.returncode == 0:
        record["result"] = json.loads(process.stdout)
    else:
        record["stdout"] = process.stdout
    filename = f"lily-{args.action}-{stamp}.json"
    with (here / filename).open("x") as stream:
        json.dump(record, stream, indent=2)
    result = record.get("result", {})
    print(
        json.dumps(
            dict(
                receipt=filename,
                returncode=process.returncode,
                attempt=result.get("attempt"),
                supervisor=result.get("supervisor", result.get("supervisor_pid")),
                record_count=result.get("record_count"),
                terminal=result.get("terminal"),
                error=process.stderr or None,
            ),
            indent=2,
        )
    )
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
