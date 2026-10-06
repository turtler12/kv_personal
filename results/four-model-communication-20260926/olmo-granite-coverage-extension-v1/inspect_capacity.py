"""Metadata-only inventory on both authorized servers; never starts GPU work."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
SCRIPT = r'''
import fcntl,json,os,pathlib,shutil,subprocess,sys,time
root=pathlib.Path('/home/ubuntu/model-mesh-20260926')
lock=root/'.counterfactual-cuda-fp32.lock'
s=lock.stat();free=False
with lock.open('r') as f:
 try:
  fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);free=True;fcntl.flock(f.fileno(),fcntl.LOCK_UN)
 except BlockingIOError:pass
ps=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True).splitlines()
own=[x for x in ps if str(root) in x and ' -c ' not in x and 'inspect_capacity' not in x]
mem={line.split(':')[0]:int(line.split()[1])*1024 for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))}
out={'unix':time.time(),'lock':{'device':s.st_dev,'inode':s.st_ino,'free':free},'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),'owners':subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines(),'disk_free':shutil.disk_usage(root).free,'host_memory':mem,'task_processes':own,'protected_pid_present':pathlib.Path('/proc/'+sys.argv[1]).exists()}
print(json.dumps(out,sort_keys=True))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('capacity_transport', ROOT/'operate_capture.py')
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = module.transport()
    base.HOSTS = {'h100':'192.222.52.111','gh200':'192.222.58.253'}
    def read(pair):
        name, pid = pair
        return name, json.loads(base._remote_python(name,SCRIPT,[str(pid)],timeout=45).stdout)
    with ThreadPoolExecutor(max_workers=2) as pool:
        remotes = dict(pool.map(read,[('h100',68068),('gh200',25085)]))
    ps = subprocess.check_output(['ps','-axo','pid,ppid,etime,command'],text=True).splitlines()
    local = [x for x in ps if ('python' in x.lower() and ('real_kv_transfer' in x or 'four-model-communication' in x)) and 'inspect_capacity' not in x and '/bin/zsh -lc' not in x]
    result = {'observed_unix':time.time(),'remote':remotes,'local_task_processes':local,'metadata_only':True,'gpu_job_started':False}
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write('\n')
    print(json.dumps(result,sort_keys=True))


if __name__ == '__main__':
    main()
