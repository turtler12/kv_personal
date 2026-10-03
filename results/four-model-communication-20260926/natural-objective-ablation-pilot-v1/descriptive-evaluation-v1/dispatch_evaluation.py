"""Dispatch one hash-bound, time-bounded descriptive evaluation on the authorized GH200."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent
REMOTE = 'ubuntu@192.222.58.253'
DEST = '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1'
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
PROTOCOL_SHA = '94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a'
MANIFEST_SHA = 'aa289a6f62919660f96a1c026d8c8f9a08e0e0450978245f502f46bc14c9b5aa'
ARCHIVE_SHA = '2fdf636e0ff24132f3cda660762af9733f752133d7eb56c2a263810a19543b53'
COUNT = 6
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ssh(code):
    return subprocess.run(['ssh', *OPTS, REMOTE, 'python3 -c ' + shlex.quote(code)],
                          check=True, capture_output=True, text=True, timeout=1900).stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload', 'run'])
    args = parser.parse_args()
    protocol_path = HERE / 'descriptive-protocol-v1.json'
    manifest_path = HERE / 'upload-manifest-v1.json'
    archive = HERE / 'code-config-evaluation-v1.tar.gz'
    assert sha(protocol_path) == PROTOCOL_SHA
    assert sha(manifest_path) == MANIFEST_SHA and sha(archive) == ARCHIVE_SHA
    protocol = json.loads(protocol_path.read_text())
    rows = json.loads(manifest_path.read_text())['files']
    assert len(rows) == COUNT
    for row in rows:
        local = HERE / 'upload-v1' / Path(row['path']).name
        assert local.is_file() and not local.is_symlink()
        assert local.stat().st_size == row['bytes'] and sha(local) == row['sha256']
        assert Path(row['path']).parent.as_posix() == DEST + '/code-v1'
    if args.action == 'upload':
        ssh(f'import pathlib;pathlib.Path({DEST!r}).mkdir(exist_ok=False)')
        subprocess.run(['scp', *OPTS, str(archive), REMOTE + ':' + DEST + '/' + archive.name],
                       check=True, timeout=180)
        ssh(f'''import hashlib,pathlib,tarfile
root=pathlib.Path({DEST!r});archive=root/'code-config-evaluation-v1.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={ARCHIVE_SHA!r}
code=root/'code-v1';code.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)=={COUNT} and len(set(m.name for m in members))=={COUNT}
 assert all(m.isfile() and '/' not in m.name and m.name not in ('.','..') for m in members)
 for member in members:
  with (code/member.name).open('xb') as stream:stream.write(tar.extractfile(member).read())
''')
    command = [PYTHON, '-u', DEST + '/code-v1/evaluation_driver.py', '--protocol',
               DEST + '/code-v1/descriptive-protocol-v1.json', '--protocol-sha256', PROTOCOL_SHA]
    code = f'''import hashlib,json,pathlib,os,signal,subprocess,time
rows={rows!r}
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path({(DEST + '/code-v1')!r}) and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command={command!r}
'''
    if args.action == 'upload':
        code += "command.append('--validate-only');os.execv(command[0],command)\n"
    else:
        code += f'''root=pathlib.Path({(protocol['output_root'] + '/run-v1')!r})
assert not root.exists(), 'probe output already exists'
root.parent.mkdir(parents=True,exist_ok=True)
log=root.with_suffix('.log');exit_path=root.with_suffix('.exit.json');launch_path=root.with_suffix('.launch.json')
assert not log.exists() and not exit_path.exists() and not launch_path.exists()
started=time.time()
child=None;timed_out=False;error=None;interruption={{'signum':None,'launch_persisted':False}}
def interrupted(signum,frame):
 interruption['signum']=signum
 if interruption['launch_persisted']:raise RuntimeError('diagnostic monitor interrupted: '+str(signum))
for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
try:
 with log.open('x') as stream:
  child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  launch={{'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':{PROTOCOL_SHA!r},'command':command}}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=1820)
except BaseException as exception:
 timed_out=isinstance(exception,subprocess.TimeoutExpired)
 error={{'type':type(exception).__name__,'message':str(exception)}}
finally:
 for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,signal.SIG_IGN)
 if child is not None and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:child.wait(timeout=20)
  except subprocess.TimeoutExpired:
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   child.wait(timeout=20)
 record={{'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':{PROTOCOL_SHA!r},'command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
'''
    with (HERE / f'entrypoint-{args.action}-v1.py').open('x') as stream:
        stream.write(code)
    observed = json.loads(ssh(code))
    receipt = {'unix': time.time(), 'host': REMOTE, 'action': args.action,
               'protocol_sha256': PROTOCOL_SHA, 'archive_sha256': ARCHIVE_SHA,
               'full_payload_preimport_verified': True, 'files': COUNT,
               'no_tensors_uploaded': True, 'response': observed}
    with (HERE / f'{args.action}-receipt-v1.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
