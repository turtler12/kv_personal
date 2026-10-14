#!/usr/bin/env python3
"""Install reviewed public source and directly launch one leased GPU supervisor."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

import build_direct_training_v5 as builder

HERE = Path(__file__).resolve().parent
HOST = "ubuntu@82.70.210.241"
BUILDER_SHA256: str | None = "bb17d0acda1c90ccc1d356b8455d90c2e697ec53345765dfd8dfe3b308389818"


def make_payload() -> dict:
    body = (HERE / "build_direct_training_v5.py").read_bytes()
    builder.require(builder.digest(body) == BUILDER_SHA256, "reviewed builder pin is unresolved or changed")
    payload = builder.build_payload()
    payload["builder_source"] = body.decode()
    payload["builder_sha256"] = BUILDER_SHA256
    payload["deployer_sha256"] = builder.digest(Path(__file__).read_bytes())
    return payload


REMOTE_SCRIPT = r'''
import hashlib, json, os, pathlib, subprocess, sys, time
if not __debug__: raise RuntimeError('optimized deployment interpreter is forbidden')
sys.dont_write_bytecode = True
p = json.load(sys.stdin)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert hashlib.sha256(p['builder_source'].encode()).hexdigest() == '__BUILDER_PIN__'
scope={'__file__':'/home/ubuntu/cross-family-long-context-training-20261009/build_direct_training_v5.py',
       '__name__':'_reviewed_direct_builder'}
exec(compile(p['builder_source'], scope['__file__'], 'exec'),scope)
r=pathlib.Path(scope['ROOT'])
assert p['root']==str(r) and r.resolve()==r
assert sha(pathlib.Path('/etc/machine-id'))==scope['MACHINE_SHA256']
def regular(path):
    assert path.is_file() and not path.is_symlink() and path.resolve()==path, str(path)
def read(path):
    regular(path)
    return json.loads(path.read_bytes())
def pinned(path,expected):
    regular(path)
    assert sha(path)==expected, 'Changed metadata: '+str(path)
def write(path,body):
    with path.open('xb') as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
def write_json(path,value): write(path,scope['canonical'](value).encode())
for name,digest in {**scope['STOP_SHA256'],**scope['CAPACITY_METADATA_SHA256']}.items():
    pinned(r/name,digest)
stop=read(r/'user-cpu-stop-v4.json')
failed=read(r/'pending-training-controller-v4/FAILED.json')
assert stop['controller_pid']==114428 and stop['cpu_worker_pid']==114429
assert stop['gpu_training_launch_exists'] is False and stop['all_previous_outputs_preserved'] is True
assert failed['status']=='failed_no_retry' and failed['gpu_launch_receipt_exists'] is False
assert all(not pathlib.Path('/proc/'+str(pid)).exists() for pid in (114428,114429,74559,74564))
for name in ('mapper-training-launch-v4.json','mapper-training-phases-v4.json',
             'mapper-training-supervisor-v4','mapper-training-v4',
             'pending-training-controller-v4/DONE.json','pending-training-controller-v4/CPU-ADMISSION.json'):
    assert not (r/name).exists() and not (r/name).is_symlink(), 'Old v4 unexpectedly advanced: '+name
preflight=read(r/'pending-training-template-preflight-v4.json')
assert type(preflight['exit_code']) is int and preflight['exit_code']==0
assert preflight['template_manifest_sha256']==scope['TEMPLATE_SHA256']
assert preflight['preparation_before_capacity_import'] is True
assert preflight['actual_capacity_done_sha256']==scope['CAPACITY_DONE_SHA256']
assert preflight['cuda_visible_devices']==''
capacity=read(r/'pending-training-controller-v4/CAPACITY-TERMINAL.json')
assert capacity['capacity_done_sha256']==scope['CAPACITY_DONE_SHA256']
assert capacity['capacity_processes_exited'] is True
capacity_paths={
 'capacity_supervisor_reservation_sha256':'public-capacity-supervisor-v9/RESERVED.json',
 'capacity_supervisor_admitted_sha256':'public-capacity-supervisor-v9/ADMITTED.json',
 'capacity_supervisor_done_sha256':'public-capacity-supervisor-v9/DONE.json',
 'capacity_worker_started_sha256':'public-capacity-supervisor-v9/public-capacity-started.json',
 'capacity_worker_exit_sha256':'public-capacity-supervisor-v9/public-capacity-exit.json'}
for key,name in capacity_paths.items(): pinned(r/name,capacity[key])
assert read(r/capacity_paths['capacity_worker_exit_sha256'])['exit_code']==0
assert [item['budget'] for item in capacity['completed_budgets']]==list(scope['BUDGETS'])
for item in capacity['completed_budgets']:
    folder=r/'public-capacity-v9'/('budget-%05d'%item['budget'])
    for filename,key in (('DONE.json','done_sha256'),('RESULT.json','result_sha256')):
        pinned(folder/filename,item[key])
assert not (r/'public-capacity-v9/FAILED.json').exists()
assert not (r/'public-capacity-supervisor-v9/FAILED.json').exists()
template=r/'training-template-v8'
pinned(template/'source-manifest.json',scope['TEMPLATE_SHA256'])
donor_manifest=read(template/'source-manifest.json')
donor={}
for name in set(donor_manifest['files'])|{'source-manifest.json'}:
    scope['safe_name'](name)
    regular(template/name)
    donor[name]=(template/name).read_text()
previous=read(r/'pending-training-deployment-config-v4.json')
scope['validate_payload'](p,donor,previous)
config=json.loads(p['config'])
source=r/'training-src-v9'
output=r/'mapper-training-v5'
supervisor=r/'mapper-training-supervisor-v5'
config_path=r/'mapper-training-deployment-config-v5.json'
resolution_path=r/'mapper-training-source-resolution-v5.json'
phase_path=r/'mapper-training-phases-v5.json'
launch_path=r/'mapper-training-launch-v5.json'
reservation=r/'mapper-training-deployment-reserved-v5.json'
failure=r/'mapper-training-deployment-failed-v5.json'
log_path=r/'mapper-training-supervisor-v5.log'
for path in (source,output,supervisor,config_path,resolution_path,phase_path,launch_path,reservation,failure,log_path):
    assert not path.exists() and not path.is_symlink(), 'Existing immutable namespace: '+str(path)
approval=r/'user-eight-update-approval-v1.json'
assert hashlib.sha256(p['approval'].encode()).hexdigest()==scope['APPROVAL_SHA256']
if approval.exists() or approval.is_symlink(): pinned(approval,scope['APPROVAL_SHA256'])
else: write(approval,p['approval'].encode())
common={'schema':scope['SCHEMA'],'source_manifest_sha256':p['source_manifest_sha256'],
 'deployment_config_sha256':p['config_sha256'],'user_approval_sha256':scope['APPROVAL_SHA256'],
 'source_template_manifest_sha256':scope['TEMPLATE_SHA256'],
 'capacity_done_sha256':scope['CAPACITY_DONE_SHA256'],
 'successful_preflight_v4_sha256':scope['STOP_SHA256']['pending-training-template-preflight-v4.json'],
 'stopped_predecessor_sha256':scope['STOP_SHA256'],'existing_evidence_sha256':scope['CAPACITY_METADATA_SHA256'],
 'builder_sha256':p['builder_sha256'],'deployer_sha256':p['deployer_sha256'],
 'phases':10,'updates_per_train_arm':8,'updates_per_smoke_arm':1,
 'one_attempt_only':True,'separate_cpu_only_job':False,'worker_startup_verification_retained':True,
 'successor_full_preflight_performed':False,'controller_created':False}
write_json(reservation,{**common,'status':'reserved','created_at':time.time()})
child=None
try:
    source.mkdir(mode=0o700)
    for name,body in p['files'].items():
        scope['safe_name'](name)
        destination=source/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        write(destination,body.encode())
    pinned(source/'source-manifest.json',p['source_manifest_sha256'])
    manifest=read(source/'source-manifest.json')
    for name,digest in manifest['files'].items(): pinned(source/name,digest)
    assert {str(path.relative_to(source)) for path in source.rglob('*') if path.is_file() or path.is_symlink()}==set(p['files'])
    write(config_path,p['config'].encode())
    write(resolution_path,p['source_resolution'].encode())
    plan={'source':str(source),'source_manifest_sha256':p['source_manifest_sha256'],'phases':config['phases']}
    write_json(phase_path,plan)
    output.mkdir(mode=0o700)
    write_json(output/'RESERVED.json',{**common,'status':'parent_namespace_reserved_before_supervisor_launch',
        'created':time.time(),'phase_manifest_sha256':sha(phase_path),
        'source_resolution_sha256':sha(resolution_path),
        'expected_child_outputs':[phase['name'] for phase in config['phases']]})
    pinned(source/'gpu_lease_supervisor.py',scope['SUPERVISOR_SHA256'])
    for name,digest in scope['STOP_SHA256'].items(): pinned(r/name,digest)
    assert all(not pathlib.Path('/proc/'+str(pid)).exists() for pid in (114428,114429))
    command=[str(r/'runtime-v3/bin/python'),str(source/'gpu_lease_supervisor.py'),
             '--root',str(r),'--manifest',str(phase_path),'--output',str(supervisor)]
    env={key:value for key,value in os.environ.items()
         if not key.startswith(('LONG_CONTEXT_','PYTHON'))}
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        USE_TF='0',USE_FLAX='0',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONPATH=str(source)+os.pathsep+str(source/'research'))
    started=time.time()
    with log_path.open('xb') as log:
        child=subprocess.Popen(command,cwd=source,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    value={**common,'status':'gpu_supervisor_spawned','pid':child.pid,'started':started,'command':command,
        'phase_manifest_sha256':sha(phase_path),'source_resolution_sha256':sha(resolution_path),
        'deployment_reservation_sha256':sha(reservation),'training_reservation_sha256':sha(output/'RESERVED.json'),
        'supervisor_sha256':scope['SUPERVISOR_SHA256'],'gpu_admission_pending':True,
        'gpu_leases_acquired_by':'gpu_lease_supervisor.py'}
    write_json(launch_path,value)
    print(json.dumps({'launch':value,'launch_sha256':sha(launch_path),
        'source_resolution_sha256':sha(resolution_path),'phase_manifest_sha256':sha(phase_path),
        'deployment_config_sha256':sha(config_path),'source_manifest_sha256':sha(source/'source-manifest.json')},sort_keys=True),flush=True)
except BaseException as error:
    write_json(failure,{**common,'status':'failed_no_retry','failed_at':time.time(),
        'error_type':type(error).__name__,'error_sha256':hashlib.sha256(str(error).encode()).hexdigest(),
        'supervisor_pid':None if child is None else child.pid,'partial_artifacts_preserved':True})
    raise
'''


def main() -> None:
    payload = make_payload()
    assert isinstance(BUILDER_SHA256, str)
    script = REMOTE_SCRIPT.replace("__BUILDER_PIN__", BUILDER_SHA256)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
               "python3 -c " + shlex.quote(script)]
    result = subprocess.run(command, input=builder.canonical(payload).encode(), capture_output=True, check=False)
    if result.returncode:
        print(result.stdout.decode())
        print(result.stderr.decode())
        raise SystemExit(result.returncode)
    proof = json.loads(result.stdout)
    body = builder.canonical(proof["launch"]).encode()
    builder.require(builder.digest(body) == proof["launch_sha256"], "returned launch bytes differ")
    with (HERE / "mapper-training-launch-v5.json").open("xb") as stream:
        stream.write(body)
    print(builder.canonical(proof))


if __name__ == "__main__":
    main()
