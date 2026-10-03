import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 7663, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/PLAN.md', 'sha256': '1212035d2a34c3bec552e2dec6ccd11e6a90ee53d95bf5dc1508345c0619c314'}, {'bytes': 13073, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/base_driver.py', 'sha256': '27a82d3f05d421976521956e91b6f6f34f258eea778bc0dc3acdca953df66463'}, {'bytes': 1945385, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/cases-v1.json', 'sha256': 'f82fad02ce58498a4a105e687ef346de18a71c48cd2c0d681fd4afa4bd48868b'}, {'bytes': 38693, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/compare_generalization.py', 'sha256': '2368fad04eec4de225d8e7f45b6f043fc8e8ccafab12dccddb5dde85d12b1386'}, {'bytes': 10666, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/continuation_scoring.py', 'sha256': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb'}, {'bytes': 6058, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/fit-independent-acceptance-v1.json', 'sha256': '6207cbd1df215984ed88a2fe2e4902a9284c59604dc8befafe9d76fd37280cd2'}, {'bytes': 13518, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/mesh_adapter.py', 'sha256': '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840'}, {'bytes': 10357, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/mesh_architectures.py', 'sha256': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6'}, {'bytes': 34984, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/mesh_rendering.py', 'sha256': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded'}, {'bytes': 680, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/objective_switch.py', 'sha256': '2186403f96ec8d912ae9ac1ef96b3fe00fa1018b86f541c9f977d48d99a36c92'}, {'bytes': 47506, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/pilot_driver.py', 'sha256': '383908b9110d115c23886a98cb90c9977271f970ddf8f56016a6c57f7c7f421b'}, {'bytes': 3865, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/plan-data-readiness-v1.json', 'sha256': 'e28acf0a472f5649b1dd5044482a0bb24aec9e76c2cfd48b75becf1619833733'}, {'bytes': 11475, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/prepare_data.py', 'sha256': '2f9639d12db64072951e0a6ac4b5f0f2bf4b07794c4e9208c3c8c0f62ded44ce'}, {'bytes': 9116, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/protocol-h100-v1.json', 'sha256': '91aa2fd3f4b7ac94970529022e1dd375c2b6cb9db0904130ec343c20a54507c9'}, {'bytes': 17088, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/resource_guard.py', 'sha256': '87ecf028e85006b4462868a558b6a65fbaa4a7280e6fc6dd019c236afb8d2079'}, {'bytes': 91475, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/reuse-inventory-v1.json', 'sha256': '19bf5a60571398e3dd43bf44174f979723c62c5363a98cf5e7bc6c27e2f9eefc'}, {'bytes': 11981, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/roster-manifest-v1.json', 'sha256': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3'}, {'bytes': 30766, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/roster_runtime.py', 'sha256': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b'}, {'bytes': 19071, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/train_core.py', 'sha256': 'a28e432ab177485cbed00e1e62995f332020e43d575c4f563a9775135299e32e'}, {'bytes': 7787, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/training-acceptance-v1.json', 'sha256': 'd6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50'}, {'bytes': 955287, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/training-captures.json', 'sha256': '025c914c1295a5ec26b30126979199b32309a656695d8d99de659cab9e30846a'}, {'bytes': 10385, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/transfer_controls.py', 'sha256': 'b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8'}, {'bytes': 10847, 'path': '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/transfer_runtime.py', 'sha256': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/pilot_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/code-v1/protocol-h100-v1.json', '--protocol-sha256', '91aa2fd3f4b7ac94970529022e1dd375c2b6cb9db0904130ec343c20a54507c9']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-generalization-v1/attempt-v1/h100/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'91aa2fd3f4b7ac94970529022e1dd375c2b6cb9db0904130ec343c20a54507c9','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=5760)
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'91aa2fd3f4b7ac94970529022e1dd375c2b6cb9db0904130ec343c20a54507c9','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
