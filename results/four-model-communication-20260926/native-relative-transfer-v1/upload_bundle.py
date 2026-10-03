"""Upload only the approved experiment-code/config/evaluation bundle."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
DEST = '/home/ubuntu/model-mesh-20260926/native-relative-transfer-v1'
OPTS = ['-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes']
ARCHIVE = ROOT / 'code-config-evaluation-v1.tar.gz'
SHA = 'd0f2416e58ebc194afc20015a0ec6d4d88500a5bbf116525249d36d61c107b8f'
INSTALL = '''import hashlib,json,pathlib,tarfile
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/native-relative-transfer-v1')
p=root/'code-config-evaluation-v1.tar.gz'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='d0f2416e58ebc194afc20015a0ec6d4d88500a5bbf116525249d36d61c107b8f'
code=root/'code-v1'
code.mkdir(exist_ok=False)
with tarfile.open(p,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)==17 and all(m.isfile() and '/' not in m.name and m.name not in ('.','..') for m in members)
 for member in members:
  data=tar.extractfile(member).read()
  with (code/member.name).open('xb') as stream: stream.write(data)
for worker in ('gh200','h100'): (root/'attempt-v1'/worker).mkdir(parents=True,exist_ok=False)
print(json.dumps({'bundle_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'files':len(members),'unix':__import__('time').time()}))
'''


def main():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA
    for host, worker in [('192.222.58.253','gh200'),('192.222.52.111','h100')]:
        remote='ubuntu@'+host
        subprocess.run(['ssh',*OPTS,remote,'mkdir -p '+shlex.quote(DEST)+' && test ! -e '+shlex.quote(DEST+'/code-config-evaluation-v1.tar.gz')],check=True)
        subprocess.run(['scp',*OPTS,str(ARCHIVE),remote+':'+DEST+'/code-config-evaluation-v1.tar.gz'],check=True)
        result=subprocess.run(['ssh',*OPTS,remote,'python3 -c '+shlex.quote(INSTALL)],check=True,capture_output=True,text=True)
        protocol=ROOT/f'protocol-{worker}-v1.json'
        protocol_sha=hashlib.sha256(protocol.read_bytes()).hexdigest()
        command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',DEST+'/code-v1/transfer_driver.py',
                 '--protocol',DEST+f'/code-v1/protocol-{worker}-v1.json','--protocol-sha256',protocol_sha,'--validate-only']
        preflight=subprocess.run(['ssh',*OPTS,remote,shlex.join(command)],check=True,capture_output=True,text=True)
        receipt={'host':host,'worker':worker,'unix':time.time(),'upload':json.loads(result.stdout),
                 'cpu_preflight':json.loads(preflight.stdout),'gpu_started':False,'no_tensors_uploaded':True}
        with (ROOT/f'upload-receipt-{worker}-v1.json').open('x') as stream: json.dump(receipt,stream,indent=2)
        print(json.dumps(receipt),flush=True)

if __name__=='__main__': main()
