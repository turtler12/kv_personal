import json,os,subprocess,datetime,time
from pathlib import Path
MANIFEST = {'host': '68-209-73-165', 'paths': ['/home/ubuntu/kv-transfer-iteration-20261011', '/home/ubuntu/qwen-ministral-long-context-20261007', '/home/ubuntu/kv-domain-ablation-20261006', '/home/ubuntu/kv-paper-replication-20261008', '/home/ubuntu/transfer-iteration-data-v001.tgz', '/home/ubuntu/transfer-iteration-data-v002.tgz', '/home/ubuntu/.cache', '/home/ubuntu/.pytest_cache', '/home/ubuntu/.nv', '/home/ubuntu/lily', '/tmp/tmpxft_000072fa_00000000', '/tmp/pip-unpack-p5f2gu0d', '/tmp/pip-req-build-emv8md_6', '/tmp/tmpxft_00006e91_00000000-1', '/tmp/tmpxft_000072fa_00000000-2.cpp', '/tmp/pip-modern-metadata-3hzgdoq6', '/tmp/tmp91ixm3vt', '/tmp/tmpygw_ljy6', '/tmp/pip-modern-metadata-pbja4h3j', '/tmp/pip-install-8d82nz2_', '/tmp/onetriangle-gpu-0.lock', '/tmp/pip-unpack-par83m6c', '/tmp/tmpxft_00007353_00000000-2.cpp', '/tmp/pip-modern-metadata-nplt4035', '/tmp/tmpxft_0000733d_00000000-1', '/tmp/tmpxft_00007224_00000000', '/tmp/tmpxft_0000733d_00000000-2.cpp', '/tmp/tmpxft_00006a57_00000000-2.cpp', '/tmp/tmpxft_00007353_00000000-1', '/tmp/pip-build-tracker-_0h8sv45', '/tmp/tmpxft_00007353_00000000-7_flash_bwd_hdim32_bf16_sm80-775654..lgenfe.bc', '/tmp/pip-req-build-gu40rtf0', '/tmp/tmpsuh873gk', '/tmp/tmpxft_00007224_00000000-2.cpp', '/tmp/pip-unpack-inezjwxc', '/tmp/tmpxft_00006a57_00000000', '/tmp/pytest-of-ubuntu', '/tmp/tmpxft_00007353_00000000', '/tmp/pip-req-build-w99ruakv', '/tmp/tmplhdglp20', '/tmp/tmpxft_00006a57_00000000-1', '/tmp/pip-build-tracker-iia3fz9_', '/tmp/tmpxft_00007224_00000000-1', '/tmp/pip-ephem-wheel-cache-b1ax_ho7', '/tmp/tmpxft_00006e91_00000000', '/tmp/tmpxft_000072fa_00000000-1', '/tmp/onetriangle-gpu-1.lock', '/tmp/pip-ephem-wheel-cache-sb2zcie1', '/tmp/pip-install-i2bbjhjp', '/tmp/pip-install-v0cdp1fw', '/tmp/pip-build-tracker-5vy91nzp', '/tmp/pip-ephem-wheel-cache-knklywgv', '/tmp/tmpa8_uankf', '/tmp/tmpxft_00006e91_00000000-2.cpp', '/tmp/tmpxft_0000733d_00000000'], 'unmount': '/lambda/nfs/lily', 'preserve': ['/home/ubuntu/.ssh', '/home/ubuntu/.local/pipx', '/home/ubuntu/.jupyter', 'provider services', 'OS and NVIDIA/CUDA', 'all external filesystem data'], 'authorization': 'User authorized full cleanup of seven hosts excluding deepseek; this execution restricted to lily/scaling-up.'}
def run(a,timeout=240):
 p=subprocess.run(a,capture_output=True,text=True,timeout=timeout)
 return {'command':a,'exit':p.returncode,'stdout':p.stdout[-30000:],'stderr':p.stderr[-4000:]}
assert os.uname().nodename==MANIFEST['host'], 'Wrong host'
gpu=run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'])
assert gpu['exit']==0 and not gpu['stdout'].strip(), 'GPU activity appeared; pause cleanup'
mounts=json.loads(subprocess.check_output(['findmnt','--json'],text=True))['filesystems']
def flatten(ms):
 return [m for x in ms for m in [x]+flatten(x.get('children',[]))]
mounts=flatten(mounts)
for name in MANIFEST['paths']:
 p=Path(name)
 assert p.parent in [Path('/home/ubuntu'),Path('/tmp')], 'Unexpected root'
 assert name not in ['/home/ubuntu/.ssh','/home/ubuntu/.local','/home/ubuntu/.jupyter']
 if p.is_symlink():continue
 assert not any(m['target']==name or m['target'].startswith(name+'/') for m in mounts), 'Mounted path inside deletion target'
 if p.exists():assert p.stat().st_dev==Path('/home/ubuntu' if name.startswith('/home/') else '/tmp').stat().st_dev
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':os.uname().nodename,'manifest':MANIFEST,'disk_before':run(['df','-B1','/']),'actions':[]}
if MANIFEST['unmount']:
 out['unmount']=run(['sudo','-n','umount','--',MANIFEST['unmount']])
for name in MANIFEST['paths']:
 p=Path(name)
 if p.is_symlink():p.unlink();out['actions'].append({'path':name,'unlinked':True})
 elif p.exists():out['actions'].append(run(['rm','-rf','--one-file-system','--',name]))
 else:out['actions'].append({'path':name,'already_absent':True})
out['remaining_allowlisted']=[p for p in MANIFEST['paths'] if os.path.lexists(p)]
out['disk_after']=run(['df','-B1','/'])
out['gpu_first']=run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv'])
out['compute_first']=run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv'])
time.sleep(10)
out['gpu_second']=run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv'])
out['compute_second']=run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv'])
out['remaining_home']=[p.name for p in Path('/home/ubuntu').iterdir()]
out['remaining_tmp']=[p.name for p in Path('/tmp').iterdir()]
out['processes']=run(['ps','-u','ubuntu','-o','pid,ppid,args'])
out['provider_services']=run(['systemctl','is-active','ssh','lambda-jupyter','cloudflared','nvidia-persistenced'])
out['cron']=run(['crontab','-l']);out['timers']=run(['systemctl','--user','list-timers','--all','--no-pager'])
out['external_mount']=run(['findmnt','--target','/lambda/nfs/lily','-o','TARGET,SOURCE,FSTYPE']) if MANIFEST['unmount'] else None
out['finish_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
print(json.dumps(out,indent=2))
