import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 2760, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/PLAN.md', 'sha256': '69b8090e94c95137e91ebedaa56ba3d0b408fec58ea88f80a34b6fe316a1a7bc'}, {'bytes': 23461, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/base_driver.py', 'sha256': 'fbfb0d53805a91db90fc2ec505b809ae3dd3677b9ca9871d37c24581ff86e41b'}, {'bytes': 75972820, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/cases-v1.json', 'sha256': 'f7a744de252e87a65faac3ef5b0cd6a22d3aa633b687eaf322e4b93d877aebc2'}, {'bytes': 10666, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/continuation_scoring.py', 'sha256': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb'}, {'bytes': 10357, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/mesh_architectures.py', 'sha256': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6'}, {'bytes': 34984, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/mesh_rendering.py', 'sha256': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded'}, {'bytes': 25281, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/parity_probe.py', 'sha256': '2cf1227e9df369d328e9c8961815be6cbd12d21e72cc8ed18810f14e6a031491'}, {'bytes': 5868, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/protocol-gh200-v1.json', 'sha256': '0e00eeeeb91697c72df69286609096a4724a9c797f4a8ba0e2445744a570a4ae'}, {'bytes': 17088, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/resource_guard.py', 'sha256': 'bfc170c98ccaec99f4d82ea94c9a3a351e116af5eb7145ee4a68431665683337'}, {'bytes': 11981, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/roster-manifest-v1.json', 'sha256': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3'}, {'bytes': 30766, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/roster_runtime.py', 'sha256': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b'}, {'bytes': 10847, 'path': '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/transfer_runtime.py', 'sha256': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/parity_probe.py', '--protocol', '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/code-v1/protocol-gh200-v1.json', '--protocol-sha256', '0e00eeeeb91697c72df69286609096a4724a9c797f4a8ba0e2445744a570a4ae']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/native-parity-diagnostic-v2/run-v1')
assert not root.exists(), 'probe output already exists'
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'0e00eeeeb91697c72df69286609096a4724a9c797f4a8ba0e2445744a570a4ae','command':command}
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'0e00eeeeb91697c72df69286609096a4724a9c797f4a8ba0e2445744a570a4ae','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
