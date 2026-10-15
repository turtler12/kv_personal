import json,os,subprocess,datetime,time
from pathlib import Path
MANIFEST = {'host': '82-70-210-241', 'paths': ['/home/ubuntu/cross-family-long-context-training-20261009', '/home/ubuntu/.cache', '/home/ubuntu/.nv', '/home/ubuntu/.keras', '/tmp/onetriangle-gpu-2.lock', '/tmp/onetriangle-gpu-7.lock', '/tmp/onetriangle-gpu-0.lock', '/tmp/onetriangle-gpu-6.lock', '/tmp/onetriangle-gpu-4.lock', '/tmp/tmpwqyo707t', '/tmp/onetriangle-gpu-5.lock', '/tmp/onetriangle-gpu-1.lock', '/tmp/onetriangle-gpu-3.lock'], 'unmount': None, 'preserve': ['/home/ubuntu/.ssh', '/home/ubuntu/.local/pipx', '/home/ubuntu/.jupyter', 'provider services', 'OS and NVIDIA/CUDA', 'all external filesystem data'], 'authorization': 'User authorized full cleanup of seven hosts excluding deepseek; this execution restricted to lily/scaling-up.'}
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
