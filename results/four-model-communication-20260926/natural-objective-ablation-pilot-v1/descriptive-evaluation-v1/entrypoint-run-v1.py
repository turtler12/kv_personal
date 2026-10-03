import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 2552, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/PLAN.md', 'sha256': 'ba1e148cd0960cd68b7af2be5551ca5a9c7f3ec6519f4dc628a0d38decadc8ae'}, {'bytes': 24344, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/compare_descriptive.py', 'sha256': 'bdb39753b015c44e469e95e4bfbf0e2898e203498561a3d0e7c765d4ff727ac7'}, {'bytes': 5568, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/descriptive-protocol-v1.json', 'sha256': '94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a'}, {'bytes': 23407, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/descriptive_base.py', 'sha256': '42ff599c79c7681f2809564a922362c32f9e5e96600aa7f7bff42dd0fe641140'}, {'bytes': 18685, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/evaluation_driver.py', 'sha256': '31daedd089066c2d0703f75be1bdc0fcdecffec6584a72b25c374578588bb2b4'}, {'bytes': 6314, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/failure-independent-acceptance-v1.json', 'sha256': '5edce7d2d32dd958f3687fc8a7dfc07bc910cbd7212b35624dcec0ca88a51898'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/evaluation_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/code-v1/descriptive-protocol-v1.json', '--protocol-sha256', '94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/attempt-v1/gh200/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=1820)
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'94da619279e390183c88c1d2a8a52d65409f292f8be6ba3929b6758b0450c44a','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
