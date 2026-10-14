"""Read-only live metadata observation; never read cases or tensor payloads."""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


REMOTE = r'''
import hashlib,json,pathlib,subprocess,time
r=pathlib.Path('/home/ubuntu/cross-family-long-context-training-20261009')
assert hashlib.sha256(pathlib.Path('/etc/machine-id').read_bytes()).hexdigest()=='897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
pins={
 'mapper-training-launch-v5.json':'4af8900cd19adea4c22c89001eda994da98a908e4459ed559bce44668b166a35',
 'mapper-training-phases-v5.json':'460306aed346e37e8732ce9934c53a899b697101f1089787a0f777be91410901',
 'training-src-v9/source-manifest.json':'a22129acdc5b4a61d81836d20cebccb0c166cb71ba4b3e4dccb0853965ff617c',
 'mapper-training-deployment-config-v5.json':'ddd042fec07bacae425eeefd09c10b13a6479254f23c42b5adcbe9fa40ce66c2',
 'mapper-training-source-resolution-v5.json':'59af50c8b956cf0c1755b0a1165d815bb2e50e6474782e6a7f8ab37c47080e38'}
for name,digest in pins.items():
 p=r/name
 assert p.is_file() and not p.is_symlink()
 assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
o={'schema':'training-v5-live-observation/v1','time':time.time(),'verified_pins':pins,
   'private_payloads_transferred':False,'supervisor':{},'phases':[],'processes':[]}
s=r/'mapper-training-supervisor-v5'
def metadata(p):
 assert p.is_file() and not p.is_symlink() and p.stat().st_size<300000
 b=p.read_bytes()
 return {'sha256':hashlib.sha256(b).hexdigest(),'value':json.loads(b)}
for name in ('RESERVED.json','ADMITTED.json','DONE.json','FAILED.json'):
 p=s/name
 if p.exists():o['supervisor'][name]=metadata(p)
pids={115107}
for phase in json.loads((r/'mapper-training-phases-v5.json').read_bytes())['phases']:
 name=phase['name'];folder=r/'mapper-training-v5'/name
 item={'name':name,'output_exists':folder.exists(),'markers':{},'update_metadata_count':0}
 for suffix in ('started','exit'):
  p=s/(name+'-'+suffix+'.json')
  if p.exists():
   item[suffix]=metadata(p)
   if suffix=='started':pids.add(item[suffix]['value']['pid'])
 for marker in ('RESERVED.json','MODELS.json','DONE.json','FAILED.json'):
  p=folder/marker
  if p.exists():
   item['markers'][marker]={'bytes':p.stat().st_size}
   if marker in ('DONE.json','FAILED.json'):
    item['markers'][marker]=metadata(p)
 if (folder/'updates').is_dir():
  item['update_metadata_count']=len(list((folder/'updates').glob('update-*.json')))
 o['phases'].append(item)
for pid in sorted(pids):
 p=pathlib.Path('/proc')/str(pid)
 if p.exists():
  o['processes'].append({'pid':pid,'command':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()[:700],
    'state':(p/'stat').read_text().split()[2]})
o['locks']=[line for line in pathlib.Path('/proc/locks').read_text().splitlines()
            if any((' '+str(pid)+' ') in line for pid in pids)]
o['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
o['apps']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
print(json.dumps(o,sort_keys=True))
'''


def main() -> None:
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
         'ubuntu@82.70.210.241', 'python3 -c ' + shlex.quote(REMOTE)],
        capture_output=True, text=True, check=True,
    )
    value = json.loads(result.stdout)
    stamp = datetime.datetime.fromtimestamp(
        value['time'], datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(__file__).resolve().parent / ('observation-training-v5-' + stamp + '.json')
    body = (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()
    with output.open('xb') as stream:
        stream.write(body)
    output.chmod(0o400)
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(body).hexdigest(),
                     'observation': value}, indent=2))


if __name__ == '__main__':
    main()
