"""Stdlib-only remote entrypoint verifies every payload byte before any task import."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
DEST = '/home/ubuntu/model-mesh-20260926/native-relative-transfer-v1/code-v1'
OPTS = ['-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes']


def launch(worker, host):
    records=json.loads((ROOT/'upload-manifest-v1.json').read_text())['files']
    protocol=ROOT/f'protocol-{worker}-v1.json'
    digest=hashlib.sha256(protocol.read_bytes()).hexdigest()
    command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',DEST+'/transfer_launch.py',
             '--protocol',DEST+f'/protocol-{worker}-v1.json','--protocol-sha256',digest]
    code='''import hashlib,json,os,pathlib
records=json.loads(RECORDS)
assert len(records)==17
for row in records:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path(DEST) and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],str(p)
command=COMMAND
os.execv(command[0],command)
'''.replace('RECORDS',repr(json.dumps(records))).replace('DEST',repr(DEST)).replace('COMMAND',repr(command))
    with (ROOT/f'remote-entrypoint-{worker}-v1.py').open('x') as stream: stream.write(code)
    result=subprocess.run(['ssh',*OPTS,'ubuntu@'+host,'python3 -c '+shlex.quote(code)],check=True,capture_output=True,text=True)
    receipt={'worker':worker,'host':host,'unix':time.time(),'protocol_sha256':digest,
             'full_payload_preimport_verified':True,'entrypoint_sha256':hashlib.sha256(code.encode()).hexdigest(),
             'launch':json.loads(result.stdout)}
    with (ROOT/f'launch-receipt-{worker}-v1.json').open('x') as stream: json.dump(receipt,stream,indent=2)
    return receipt


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(launch,worker,host) for worker,host in [('gh200','192.222.58.253'),('h100','192.222.52.111')]]
        for future in concurrent.futures.as_completed(futures): print(json.dumps(future.result()),flush=True)

if __name__=='__main__': main()
