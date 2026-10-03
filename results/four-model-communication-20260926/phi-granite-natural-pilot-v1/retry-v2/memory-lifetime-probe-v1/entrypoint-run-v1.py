import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 2596, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/PLAN.md', 'sha256': '8b6987b221c0cc152c7829fa96e2e82e833d8918261fdcec244175391ed36e66'}, {'bytes': 3957, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory-protocol-v1.json', 'sha256': '0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d'}, {'bytes': 28737, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory_probe.py', 'sha256': 'f4aa0bc46a3544869e676eed080fbe33be3e3e1985f9fe02a76f3e63bc80f1c8'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory_probe.py', '--protocol', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/code-v1/memory-protocol-v1.json', '--protocol-sha256', '0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/attempt-v1/h100/run-v1')
assert not root.exists(), 'probe output already exists'
root.parent.mkdir(parents=True,exist_ok=True)
log=root.with_suffix('.log');exit_path=root.with_suffix('.exit.json');launch_path=root.with_suffix('.launch.json')
assert not log.exists() and not exit_path.exists() and not launch_path.exists()
started=time.time()
child=None;timed_out=False;error=None;interruption={'signum':None,'launch_persisted':False}
def interrupted(signum,frame):
 interruption['signum']=signum
 if interruption['launch_persisted']:raise RuntimeError('diagnostic monitor interrupted: '+str(signum))
for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
try:
 with log.open('x') as stream:
  child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=620)
except BaseException as exception:
 timed_out=isinstance(exception,subprocess.TimeoutExpired)
 error={'type':type(exception).__name__,'message':str(exception)}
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'0dc6fff4942ac7f6db94a2c860a27b65f06ae83e03264f00712bcf0a7fdeae2d','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
