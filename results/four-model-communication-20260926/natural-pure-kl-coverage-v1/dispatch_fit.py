"""Dispatch one hash-bound, time-bounded generalization study on the authorized GH200."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent
REMOTE = 'ubuntu@192.222.58.253'
DEST = '/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2'
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
PROTOCOL_SHA = '32f8cdc3ef3f35867e98c0d1e60ae4cec005beeb5410ac676371b8ed03a6f491'
MANIFEST_SHA = 'fdfee941efb5992eb46c93aa2e4d6207e215a14fc8cffe31fef1e34171e28da4'
ARCHIVE_SHA = '31fa1bb7c1fdee37bfe13d54c14a24a7938bd879e46895273dd8a6a8a5090872'
COUNT = 28
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ssh(code):
    try:
        return subprocess.run(['ssh', *OPTS, REMOTE, 'python3 -c ' + shlex.quote(code)],
                              check=True, capture_output=True, text=True, timeout=15750).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        def decoded(value):
            return value.decode(errors='replace') if isinstance(value, bytes) else value
        record = {'unix': time.time(), 'exception': type(error).__name__,
                  'returncode': getattr(error, 'returncode', None),
                  'stdout': decoded(error.stdout), 'stderr': decoded(error.stderr),
                  'entrypoint_sha256': hashlib.sha256(code.encode()).hexdigest(),
                  'remote_completion_not_inferred_from_transport': True}
        with (HERE / f'ssh-transport-error-{time.time_ns()}.json').open('x') as stream:
            json.dump(record, stream, indent=2)
        raise


def detached_monitor_entrypoint(monitor_code, output_root):
    """Launch the bounded supervisor in its own session and return promptly."""
    return f'''import hashlib,json,pathlib,subprocess,time
root=pathlib.Path({output_root!r});root.mkdir(parents=True,exist_ok=True)
assert not (root/'run-v1').exists() and not (root/'run-v1.launch.json').exists()
script=root/'run-v1.monitor.py';body={monitor_code!r}
with script.open('x') as stream:stream.write(body)
assert hashlib.sha256(script.read_bytes()).hexdigest()=={hashlib.sha256(monitor_code.encode()).hexdigest()!r}
with (root/'run-v1.monitor.log').open('x') as log:
 child=subprocess.Popen(['python3',str(script)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
record={{'monitor_dispatched':True,'monitor_pid':child.pid,'monitor_script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'unix':time.time(),'experiment_completion_inferred':False}}
with (root/'run-v1.dispatch.json').open('x') as stream:json.dump(record,stream,indent=2)
print(json.dumps(record))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload', 'run'])
    args = parser.parse_args()
    protocol_path = HERE / 'protocol-gh200-v1.json'
    manifest_path = HERE / 'upload-manifest-v1.json'
    archive = HERE / 'code-config-data-v1.tar.gz'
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
root=pathlib.Path({DEST!r});archive=root/'code-config-data-v1.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={ARCHIVE_SHA!r}
code=root/'code-v1';code.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)=={COUNT} and len(set(m.name for m in members))=={COUNT}
 assert all(m.isfile() and '/' not in m.name and m.name not in ('.','..') for m in members)
 for member in members:
  with (code/member.name).open('xb') as stream:stream.write(tar.extractfile(member).read())
''')
    command = [PYTHON, '-u', DEST + '/code-v1/pilot_driver.py', '--protocol',
               DEST + '/code-v1/protocol-gh200-v1.json', '--protocol-sha256', PROTOCOL_SHA]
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
  child.wait(timeout=15660)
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
    observed = json.loads(ssh(code if args.action == 'upload' else detached_monitor_entrypoint(code, protocol['output_root'])))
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
