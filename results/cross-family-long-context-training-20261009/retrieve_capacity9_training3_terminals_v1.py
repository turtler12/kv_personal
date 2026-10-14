import hashlib,json,pathlib,subprocess,shlex,time
r=pathlib.Path('/Users/medha/Desktop/yc/kv_cache/results/cross-family-long-context-training-20261009')
rels=['public-capacity-v9/DONE.json','public-capacity-supervisor-v9/DONE.json','pending-training-controller-v3/DONE.json','pending-training-controller-v3/CAPACITY-TERMINAL.json','pending-training-controller-v3/CPU-ADMISSION.json','pending-training-controller-v3/SOURCE-RESOLVED.json','mapper-training-launch-v3.json','mapper-training-phases-v3.json','mapper-training-v3/RESERVED.json','training-src-v7/source-manifest.json']
rels += ['mapper-training-supervisor-v3/'+n for n in ['ADMITTED.json','RESERVED.json','FAILED.json','smoke-08192-started.json','smoke-08192-exit.json','smoke-08192.log']]
rels += [f'public-capacity-v9/budget-{b:05d}/{n}.json' for b in (49152,65536) for n in ('DONE','RESULT')]
code="""
import pathlib,hashlib,json,sys
r=pathlib.Path('/home/ubuntu/cross-family-long-context-training-20261009')
assert hashlib.sha256(pathlib.Path('/etc/machine-id').read_bytes()).hexdigest()=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert all(not pathlib.Path('/proc',str(pid)).exists() for pid in (74559,74564,75365,82501,82506))
assert sorted(p.name for p in (r/'mapper-training-v3').iterdir())==['RESERVED.json']
assert hashlib.sha256((r/'public-capacity-v9/DONE.json').read_bytes()).hexdigest()=='5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b'
assert hashlib.sha256((r/'mapper-training-supervisor-v3/FAILED.json').read_bytes()).hexdigest()=='48d902e5631efe8e38a0280c7a388a36baf743f303a5dbca2edf20e2bf87f314'
out={}
for rel in json.load(sys.stdin):
 p=r/rel
 assert p.is_file() and not p.is_symlink() and p.stat().st_size<200000
 body=p.read_bytes()
 if p.suffix=='.json':json.loads(body)
 else:assert hashlib.sha256(body).hexdigest()=='2ce30edf0ecb3bfce7fad7bf425bdf5f17aeb1ddc4c2ef3beefd211eecff7306'
 out[rel]={'sha256':hashlib.sha256(body).hexdigest(),'text':body.decode()}
print(json.dumps(out))
"""
x=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','ubuntu@82.70.210.241','python3 -c '+shlex.quote(code)],input=json.dumps(rels),text=True,capture_output=True,check=True)
values=json.loads(x.stdout);assert set(values)==set(rels)
out=r/'capacity-v9-training-v3-terminal-evidence-v1';out.mkdir(mode=0o700)
for rel,item in values.items():
 body=item['text'].encode();assert hashlib.sha256(body).hexdigest()==item['sha256']
 p=out/rel;p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('xb') as f:f.write(body)
 p.chmod(0o400)
receipt={'schema':'completed-campaign-metadata-retrieval/v1','retrieved_at':time.time(),'host':'ubuntu@82.70.210.241','exited_pids':[74559,74564,75365,82501,82506],'training_phase_outputs_absent':True,'private_payloads_transferred':False,'reviewed_allowlist':rels,'files':{k:v['sha256'] for k,v in values.items()}}
p=out/'RETRIEVAL.json';p.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');p.chmod(0o400)
print(json.dumps({'files':len(values),'receipt_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'output':str(out)}))
