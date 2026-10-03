"""Upload the approved diagnostic-only files and run one bounded H100 probe."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent
REMOTE = 'ubuntu@192.222.52.111'
DEST = '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v3/code-v1'
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
PINNED_PROTOCOL_SHA = 'fa122664654f5d1eee29f46d7d103c3bd9ddf8936ced464710d986cbac001de0'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ssh(code):
    return subprocess.run(['ssh', *OPTS, REMOTE, 'python3 -c ' + shlex.quote(code)],
                          capture_output=True, text=True, check=True, timeout=700).stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload', 'run'])
    args = parser.parse_args()
    protocol_path = HERE / 'repair-protocol-v1.json'
    protocol = json.loads(protocol_path.read_text())
    protocol_sha = sha(protocol_path)
    assert protocol_sha == PINNED_PROTOCOL_SHA, 'repair protocol has not been reviewed/frozen'
    scripts = [HERE / name for name in ['repair_driver.py', 'cuda_fp64_ridge.py',
                                      'validate_repair.py', 'diagnose_initializer.py']]
    rows = [{'path': DEST + '/' + path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}
            for path in scripts]
    for row in rows:
        assert row in protocol['code'].values(), 'repair implementation binding changed'
    expected = rows[0]
    protocol_row = {'path': DEST + '/' + protocol_path.name,
                    'bytes': protocol_path.stat().st_size, 'sha256': protocol_sha}
    rows.append(protocol_row)
    if args.action == 'upload':
        ssh(f'import pathlib;pathlib.Path({DEST!r}).mkdir(parents=True,exist_ok=False)')
        for path in [*scripts, protocol_path]:
            subprocess.run(['scp', *OPTS, str(path), REMOTE + ':' + DEST + '/' + path.name], check=True, timeout=180)
    code = f'''import hashlib,json,pathlib,os,signal,subprocess,time
rows={rows!r}
for row in [*rows, *{list(protocol['code'].values())!r}]:
 p=pathlib.Path(row['path'])
 assert p.is_file() and not p.is_symlink() and p.stat().st_size==row['bytes']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
'''
    if args.action == 'upload':
        code += "print(json.dumps({'full_payload_preimport_verified':True,'files':len(rows)}))\n"
    else:
        code += f'''root=pathlib.Path({protocol['output_root']!r})
assert not root.exists(), 'diagnostic output already exists'
root.parent.mkdir(parents=True,exist_ok=True)
log=root.with_suffix('.log')
exit_path=root.with_suffix('.exit.json')
launch_path=root.with_suffix('.launch.json')
assert not log.exists() and not exit_path.exists() and not launch_path.exists()
command=[{PYTHON!r},'-u',{expected['path']!r},'--protocol',{protocol_row['path']!r},'--protocol-sha256',{protocol_sha!r}]
started=time.time()
with log.open('x') as stream:
 child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
 launch={{'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':{protocol_sha!r},'command':command}}
 timed_out=False
 error=None
 def interrupted(signum,frame):
  raise RuntimeError('diagnostic monitor interrupted: '+str(signum))
 for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
 try:
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  child.wait(timeout=620)
 except BaseException as exception:
  timed_out=isinstance(exception,subprocess.TimeoutExpired)
  error={{'type':type(exception).__name__,'message':str(exception)}}
 finally:
  for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,signal.SIG_IGN)
  if child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=20)
  record={{**launch,'finished_unix':time.time(),'returncode':child.returncode,'timed_out':timed_out,'error':error,'driver_running':child.poll() is None,'quality_certified':False}}
  with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
'''
    observed = json.loads(ssh(code))
    receipt = {'unix': time.time(), 'host': REMOTE, 'action': args.action,
               'protocol_sha256': protocol_sha, 'response': observed,
               'files': rows, 'no_tensors_uploaded': True}
    with (HERE / f'repair-{args.action}-receipt-v1.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
