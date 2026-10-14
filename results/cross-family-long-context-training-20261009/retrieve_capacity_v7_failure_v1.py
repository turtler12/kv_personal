"""Retrieve only a fixed completed public-capacity metadata allowlist."""
import hashlib,json,subprocess,shlex,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REL=["public-capacity-v7/RESERVED.json","public-capacity-v7/FAILED.json","public-capacity-supervisor-v7/ADMITTED.json","public-capacity-supervisor-v7/FAILED.json","public-capacity-supervisor-v7/public-capacity-started.json","public-capacity-supervisor-v7/public-capacity-exit.json","pending-training-controller-v2/RESERVED.json","pending-training-controller-v2/FAILED.json","public-capacity-v7/budget-49152/FAILED.json","public-capacity-v7/budget-49152/update-02/FAILED.json"]
REL += [f"public-capacity-v7/budget-{b:05d}/DONE.json" for b in (8192,16384,32768)]
CODE="""
from pathlib import Path
import hashlib,json,sys
r=Path('/home/ubuntu/cross-family-long-context-training-20261009')
a=json.load(sys.stdin)
assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert all(not Path('/proc',str(pid)).exists() for pid in (60973,60978,61435))
assert not (r/'mapper-training-launch-v2.json').exists()
assert not (r/'public-capacity-v7/DONE.json').exists()
out={}
for rel in a:
 p=r/rel
 assert p.is_file() and not p.is_symlink() and p.stat().st_size<200000
 body=p.read_bytes();json.loads(body)
 out[rel]={'sha256':hashlib.sha256(body).hexdigest(),'text':body.decode()}
print(json.dumps(out))
"""
result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','ubuntu@82.70.210.241','python3 -c '+shlex.quote(CODE)],input=json.dumps(REL),text=True,capture_output=True,check=True)
values=json.loads(result.stdout)
assert set(values)==set(REL)
out=ROOT/'capacity-v7-failure-evidence-v1'
out.mkdir(mode=0o700)
for rel,item in values.items():
 body=item['text'].encode();assert hashlib.sha256(body).hexdigest()==item['sha256']
 path=out/rel;path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('xb') as stream:stream.write(body)
 path.chmod(0o400)
receipt={'schema':'completed-capacity-failure-retrieval/v1','retrieved_at':time.time(),'host':'ubuntu@82.70.210.241','pids_exited':[60973,60978,61435],'scientific_training_launched':False,'private_payloads_transferred':False,'files':{rel:item['sha256'] for rel,item in values.items()}}
with (out/'RETRIEVAL.json').open('x') as stream:json.dump(receipt,stream,indent=2,sort_keys=True);stream.write('\n')
print(json.dumps(receipt,indent=2,sort_keys=True))
