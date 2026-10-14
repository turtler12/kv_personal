#!/usr/bin/env python3
"""Deploy the approved five-budget native-placement capacity ladder once."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

LOCAL = Path(__file__).resolve().parent
HOST = 'ubuntu@82.70.210.241'
ROOT = '/home/ubuntu/cross-family-long-context-training-20261009'
BASE_MANIFEST = '046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27'
APPROVAL_SHA = 'ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d'
PRIOR_FAILURES = {
    'public-prefill-rebalanced-probe-v1/FAILED.json': '32cbf7fc0a53c7e466b42495ecac1c47b5575ab5dff1ce8840908fa9e7271879',
    'public-prefill-rebalanced-probe-supervisor-v1/FAILED.json': '919c9733f73abd06afbd73a5226a82d0c8ff94b7a345600429bc1254c05cbc87',
    'public-prefill-rebalanced-probe-supervisor-v1/native-capture-exit.json': 'f094a1b1a31776c445377a9c535f03953371099a9bee2d50b34a1d81c0b45e42',
    'public-capacity-v3/FAILED.json': '9f273900f3df8ffd741ab3537e6a92ae964c8c67b739525373933d1314b78d23',
    'public-capacity-v3/budget-49152/FAILED.json': '2f4a11b3c102e57d57ef0349fe41964faf488f970e8579bf821253bb28431152',
    'public-capacity-supervisor-v3/FAILED.json': '9ceb790b7daeab5aee0948f3d17a74ab7b572e415ffb4314b9ec73ffca7e1a69',
    'public-prefill-allocator-probe-v1/FAILED.json': '1badd1b96e012358bded3626273c60c39f3532a871621a7fab205a7027758411',
    'public-prefill-allocator-probe-supervisor-v1/FAILED.json': 'e95fc654ade79563a37719c41318f901bf06b55c3e72ab0fb5be1e70cb8c6a7a',
    'qwen-mlp-chunk-qualification-v1/FAILED.json': '5eaabef3bf97a0091878dab64bccc6878c63624c37062b652cba8a7e8bd35f74',
    'qwen-mlp-chunk-qualification-supervisor-v1/FAILED.json': '951e44cf4ddd3d92af60f9e5f0ef8da0319f4008283b75387da1f88d7ef6e78a',
    'qwen-mlp-chunk-qualification-v2/FAILED.json': '3925a0fcf69e9230153bb34ce509b9adbffa583212aecfa9e3eb96a608e9d99b',
    'qwen-mlp-chunk-qualification-supervisor-v2/FAILED.json': '93758aba8237a685b7cf2201d9793e88c084811be52ac597636fc956da710581',
    'pending-training-controller-v1/FAILED.json': '867fed71c36977f8d07aa1c0c97cbe75aa8cc1815cacf215cd383b4f5ea45c70',
}


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def make_payload() -> dict:
    previous = json.loads((LOCAL/'public-capacity-src-v3-deployment.json').read_bytes())
    assert previous['source_manifest_sha256'] == BASE_MANIFEST
    assert digest(previous['files']['source-manifest.json'].encode()) == BASE_MANIFEST
    manifest = json.loads(previous['files']['source-manifest.json'])
    assert set(previous['files']) == set(manifest['files']) | {'source-manifest.json'}
    files = {name: previous['files'][name] for name in manifest['files']}
    for name, expected in manifest['files'].items():
        assert digest(files[name].encode()) == expected
    for name in ['long_context_runtime_v6.py', 'test_long_context_runtime_v6.py', 'run_public_capacity_v7.py', 'test_run_public_capacity_v7.py']:
        assert name not in files
        files[name] = (LOCAL/name).read_text()
    assert digest(files['long_context_runtime_v6.py'].encode()) == '08983e8f1743dde85a4d7ad5b34849ab3074bfd5406037b4e8f119041498779a'
    assert digest(files['run_public_capacity_v7.py'].encode()) == '161b7df70a9dbed0bbc09b6e0ec7e5d07c4860379a980e31cbb9a3b2d6a1a9c5'
    for name, body in files.items():
        if name.endswith('.py'):
            ast.parse(body, filename=name)
    source_manifest = {'version': 'public-capacity-src-v7', 'files': {
        name: digest(body.encode()) for name, body in sorted(files.items())}}
    files['source-manifest.json'] = json.dumps(source_manifest, indent=2, sort_keys=True)+'\n'
    assert digest((LOCAL/'user-start-all-approval-v1.json').read_bytes()) == APPROVAL_SHA
    return {'root': ROOT, 'namespace': source_manifest['version'], 'files': files,
            'source_manifest_sha256': digest(files['source-manifest.json'].encode()),
            'prior_failure_sha256': PRIOR_FAILURES, 'approval_sha256': APPROVAL_SHA,
            'deploy_script_sha256': digest(Path(__file__).read_bytes())}


REMOTE = r'''
import ast, hashlib, importlib.util, json, os, pathlib, subprocess, sys, time
sys.dont_write_bytecode=True
p=json.load(sys.stdin)
r=pathlib.Path(p['root'])
assert str(r)=='/home/ubuntu/cross-family-long-context-training-20261009'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, body):
    with path.open('xb') as stream: stream.write(body)
    path.chmod(0o400)
def write_json(path,value):
    write(path,(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
assert sha(pathlib.Path('/etc/machine-id'))=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
assert sha(r/'selected-parent-v1/USER-APPROVAL.json')==p['approval_sha256']
for rel,expected in p['prior_failure_sha256'].items(): assert sha(r/rel)==expected
assert json.loads((r/'pending-training-controller-v1/FAILED.json').read_bytes())['gpu_launch_receipt_exists'] is False
for pid in (52258,52263,53524,55464,55469,57658,58700,59616,59621): assert not pathlib.Path('/proc',str(pid)).exists(), 'Prior PID still exists'
s=r/p['namespace']
out=r/'public-capacity-v7'
sup=r/'public-capacity-supervisor-v7'
phase=r/'public-capacity-phases-v7.json'
reservation=r/'public-capacity-deployment-reserved-v7.json'
receipt=r/'public-capacity-launch-v7.json'
log_path=r/'public-capacity-supervisor-v7.log'
prelaunch=r/'public-capacity-prelaunch-v7.json'
for path in (s,out,sup,phase,reservation,receipt,log_path,prelaunch,
             r/'training-src-v5',r/'mapper-training-v1',r/'mapper-training-launch-v1.json',
             r/'training-src-v6',r/'mapper-training-v2',r/'mapper-training-launch-v2.json'):
    assert not path.exists() and not path.is_symlink(), 'Existing namespace: '+str(path)
files=p['files']
assert hashlib.sha256(files['source-manifest.json'].encode()).hexdigest()==p['source_manifest_sha256']
manifest=json.loads(files['source-manifest.json'])
assert set(files)==set(manifest['files'])|{'source-manifest.json'}
for name,expected in manifest['files'].items():
    relative=pathlib.Path(name)
    assert not relative.is_absolute() and '..' not in relative.parts
    assert hashlib.sha256(files[name].encode()).hexdigest()==expected
    if name.endswith('.py'): ast.parse(files[name],filename=name)
old_supervisor=r/'public-capacity-src-v3/gpu_lease_supervisor.py'
assert sha(old_supervisor)==manifest['files']['gpu_lease_supervisor.py']
spec=importlib.util.spec_from_file_location('supervisor',old_supervisor)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def inventory():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    module.verify_gpu_rows(rows,apps)
    return {'time':time.time(),'gpus':rows,'processes':apps}
initial=inventory()
write_json(reservation,{'schema':'public-capacity-deployment/v7','started':time.time(),
    'source_manifest_sha256':p['source_manifest_sha256'],'approval_sha256':p['approval_sha256'],
    'prior_failure_sha256':p['prior_failure_sha256'],'deploy_script_sha256':p['deploy_script_sha256'],
    'parent_checkpoint_loaded':False,'experiment_split_read':False,'training_admitted':False})
s.mkdir(mode=0o700)
for name,body in files.items():
    target=s/name
    target.parent.mkdir(parents=True,exist_ok=True)
    write(target,body.encode())
module.verify_sources(s,manifest)
assert sha(s/'source-manifest.json')==p['source_manifest_sha256']
command=[str(r/'runtime-v3/bin/python'),str(s/'run_public_capacity_v7.py'),
    '--output',str(out),'--public-manifest',str(r/'public-reference-manifest-v1.json'),
    '--source-model',str(r/'models/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'),
    '--target-model',str(r/'models/models--Qwen--Qwen2.5-72B-Instruct/snapshots/1793d8dc84ca3da170f80213bdb82b082f9a65c0'),
    '--canonical-qualification-done',str(r/'canonical-qualification-v3/DONE.json'),
    '--canonical-qualification-done-sha256','d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644']
write_json(phase,{'source':str(s),'source_manifest_sha256':p['source_manifest_sha256'],
    'phases':[{'name':'public-capacity','command':command}],
    'allocator_config':'expandable_segments:True','capacity_only':True,'receiver_layer_counts':[10,12,12,12,12,11,11],'original_mlp_operations':True,'runtime_repair':'exclude live attention counters from static provenance comparison'})
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','USE_TF':'0','USE_FLAX':'0',
     'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
     'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
     'PYTHONPATH':str(s)+os.pathsep+str(s/'research'),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
# CPU-only dependency/source/qualification replay before the GPU supervisor exists.
code="import long_context_runtime_v6 as v; import run_public_capacity_v7 as p; p.source_index(); p.verify_execution_policy(); import run_public_capacity_v3 as c; from pathlib import Path; s=c.source_index(); c.verify_canonical_qualification(Path("+repr(str(r/'canonical-qualification-v3/DONE.json'))+"),c.CANONICAL_QUALIFICATION_DONE_SHA256,s); print('source-qualification-import-ok')"
checked=subprocess.run([str(r/'runtime-v3/bin/python'),'-c',code],cwd=s,env={**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
assert checked.returncode==0, checked.stderr
fresh=inventory()
write_json(prelaunch,{'initial':initial,'fresh':fresh,'cpu_preflight':checked.stdout,
    'old_processes_exited':[52258,52263,53524,55464,55469,57658,58700,59616,59621],'source_manifest_sha256':p['source_manifest_sha256']})
launch=[str(r/'runtime-v3/bin/python'),str(s/'gpu_lease_supervisor.py'),'--root',str(r),
        '--manifest',str(phase),'--output',str(sup)]
started=time.time()
with log_path.open('xb') as log:
    child=subprocess.Popen(launch,cwd=s,env=env,stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
value={'schema':'public-capacity-launch/v7','pid':child.pid,'started':started,
    'command':launch,'capacity_command':command,'source_manifest_sha256':p['source_manifest_sha256'],
    'phase_manifest_sha256':sha(phase),'prelaunch_sha256':sha(prelaunch),
    'approval_sha256':p['approval_sha256'],'allocator_config':'expandable_segments:True',
    'parent_checkpoint_loaded':False,'experiment_split_read':False,'capacity_only':True,'receiver_layer_counts':[10,12,12,12,12,11,11],'original_mlp_operations':True,'runtime_repair':'exclude live attention counters from static provenance comparison'}
write_json(receipt,value)
print(json.dumps({'launch':value,'launch_sha256':sha(receipt)},sort_keys=True),flush=True)
'''


def main() -> None:
    payload=make_payload()
    frozen=LOCAL/'public-capacity-src-v7-deployment.json'
    with frozen.open('x') as stream:
        json.dump(payload,stream,indent=2,sort_keys=True)
        stream.write('\n')
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',HOST,
                           'python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload).encode(),
                          capture_output=True,check=False)
    if result.returncode:
        print(result.stdout.decode())
        print(result.stderr.decode())
        raise SystemExit(result.returncode)
    proof=json.loads(result.stdout)
    body=(json.dumps(proof['launch'],sort_keys=True,indent=2)+'\n').encode()
    assert digest(body)==proof['launch_sha256']
    with (LOCAL/'public-capacity-launch-v7.json').open('xb') as stream:
        stream.write(body)
    print(json.dumps(proof,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
