import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 11403, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/compare_evaluation.py', 'sha256': 'ee5bac0aff2e099ede180288c7afa83044e0ba0c57a47e766c9ed23b88bc46aa'}, {'bytes': 7212, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/evaluation-protocol-v1.json', 'sha256': 'b37e60e2bf12ad6799929f9bb86f334ca22e38d93c9faefa8520db4a7ccf479e'}, {'bytes': 22207, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/evaluation_driver.py', 'sha256': '2feb2cdfd5fc243576a587e85dc1a8932210dd3621a949d06f2e1bb016f60ea1'}, {'bytes': 3866, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/failure-completion-observations-v1.json', 'sha256': '5c881825c813afd46cee23378b9f1557a625a8bc5e6cadfc449fe0f05488a5ee'}, {'bytes': 4353, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/superseded-evaluation-v1-launch-rejection.json', 'sha256': 'bac5d781f23e3becda9df2b6d726e00cbb3beb4814fe934fb12e035105e081cd'}, {'bytes': 7787, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/training-completion-independent-acceptance-v1.json', 'sha256': 'd6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/evaluation_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/code-v1/evaluation-protocol-v1.json', '--protocol-sha256', 'b37e60e2bf12ad6799929f9bb86f334ca22e38d93c9faefa8520db4a7ccf479e']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v3/evaluation-retry-v2/attempt-v1/h100/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'b37e60e2bf12ad6799929f9bb86f334ca22e38d93c9faefa8520db4a7ccf479e','command':command}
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'b37e60e2bf12ad6799929f9bb86f334ca22e38d93c9faefa8520db4a7ccf479e','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
