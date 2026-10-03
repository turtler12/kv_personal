import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 3615, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/PLAN.md', 'sha256': '70dbdfa310388978589efb03445c699b49353cfec08d6bd5aaf79d6dea3097ed'}, {'bytes': 13073, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/base_driver.py', 'sha256': '27a82d3f05d421976521956e91b6f6f34f258eea778bc0dc3acdca953df66463'}, {'bytes': 225236, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/cases-v1.json', 'sha256': 'b9f69d52e0c9470c9784353324055524e132f53f089c6abb0345d5ca7485c316'}, {'bytes': 34242, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/compare_continuation.py', 'sha256': 'dac5c0e42d4abbabebf1e648470535d13ef1b2402c6223b53f05b950cace13a4'}, {'bytes': 10666, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/continuation_scoring.py', 'sha256': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb'}, {'bytes': 13518, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/mesh_adapter.py', 'sha256': '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840'}, {'bytes': 10357, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/mesh_architectures.py', 'sha256': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6'}, {'bytes': 34984, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/mesh_rendering.py', 'sha256': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded'}, {'bytes': 1271, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/objective_switch.py', 'sha256': '6fe7c2fbe36da0a3213b1441568715d1e1e894a6caf910891fa0384b7c989da1'}, {'bytes': 43920, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/pilot_driver.py', 'sha256': '529e6d664dc868c1fa6975c7c77c09da027a960bee80e134c33a97c5421c176e'}, {'bytes': 17797, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/prepare_data.py', 'sha256': '7a26bfc30a00a49d4f47f8283086e8eff430e7565b1dee4d26ed8ed7cc5b4c4f'}, {'bytes': 8905, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/protocol-h100-v1.json', 'sha256': '40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a'}, {'bytes': 17088, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/resource_guard.py', 'sha256': '87ecf028e85006b4462868a558b6a65fbaa4a7280e6fc6dd019c236afb8d2079'}, {'bytes': 11981, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/roster-manifest-v1.json', 'sha256': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3'}, {'bytes': 30766, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/roster_runtime.py', 'sha256': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b'}, {'bytes': 120912, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/source-captures.json', 'sha256': '80a7eac639ea21e3bd4482be74296b375a2dd79f7763097cea93d6bea269287f'}, {'bytes': 22981, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/source-comparison-v1.json', 'sha256': '85878d51053fa517722a1864a57d68e80f9ccc482fdb4e1b04c1a8273e83c147'}, {'bytes': 8776, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/source-completion-observations-v1.json', 'sha256': '264a2988954c31de0eca1fdad2c990168b6858a3c798b66a12c0f67711b5aa15'}, {'bytes': 11457, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/source-fit-protocol-v1.json', 'sha256': '1668e46d06ba36c2222eace73719704526675ed5f149423d2e13b48bfd64e217'}, {'bytes': 9466, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/source-independent-acceptance-v1.json', 'sha256': '1a89f3a170de32b9947b42baf7740f054d801d12a73be8bf381c15514246e509'}, {'bytes': 19098, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/train_core.py', 'sha256': '58249859776e387f47b4421a24d308ea9da8d0e343f303e102984c0a0e218858'}, {'bytes': 10385, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/transfer_controls.py', 'sha256': 'b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8'}, {'bytes': 10847, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/transfer_runtime.py', 'sha256': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/pilot_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/code-v1/protocol-h100-v1.json', '--protocol-sha256', '40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-training-fit-continuation-v1/attempt-v1/h100/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=4260)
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
