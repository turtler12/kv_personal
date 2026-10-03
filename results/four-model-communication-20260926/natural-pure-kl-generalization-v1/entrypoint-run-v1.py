import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 3010, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/PLAN.md', 'sha256': 'f23fbf3f20748699926b2ee485d5554f7ee29a539376899ded4536264946e3fd'}, {'bytes': 23407, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/base_driver.py', 'sha256': '42ff599c79c7681f2809564a922362c32f9e5e96600aa7f7bff42dd0fe641140'}, {'bytes': 19052666, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/cases-v1.json', 'sha256': 'f4362d6fae962d90e4f0f4ed355989cf1673ee9fcb4eb2cefa60f1d77d5edb64'}, {'bytes': 31249, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/compare_generalization.py', 'sha256': 'bdd2ee9b1404f010cb20b0bd5dca9b849ecd61afaaf9b2998393fc78745aa00c'}, {'bytes': 10666, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/continuation_scoring.py', 'sha256': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb'}, {'bytes': 6440, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/gradient-audit-comparison-v2.json', 'sha256': '8774739b924c09d9529f8d80931b0a3e26031f7af75371080cc731e55f402477'}, {'bytes': 8861, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/gradient-audit-independent-acceptance-v1.json', 'sha256': '518be893ff696f32448dd898dc18db81de442a6855354ef5dc821daf75f7a31e'}, {'bytes': 13518, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/mesh_adapter.py', 'sha256': '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840'}, {'bytes': 10357, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/mesh_architectures.py', 'sha256': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6'}, {'bytes': 34984, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/mesh_rendering.py', 'sha256': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded'}, {'bytes': 1271, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/objective_switch.py', 'sha256': '6fe7c2fbe36da0a3213b1441568715d1e1e894a6caf910891fa0384b7c989da1'}, {'bytes': 43543, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/pilot_driver.py', 'sha256': '61e982ee85ce70610deba63c7a3e58c322c14e0d4689ff44951eca76dd0fa39a'}, {'bytes': 20705, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/prepare_base.py', 'sha256': '383623d9e6cd613cddcaf87624cf93ab2b39ba14830d8162474535739148c547'}, {'bytes': 7934, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/prepare_data.py', 'sha256': 'c95e48da522e4d720d8ee6fea9d30cc7c99dd777c8cab3eaf7a25b6da0086877'}, {'bytes': 9315, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/protocol-gh200-v1.json', 'sha256': '729ed6757ebba800e5c857896d81751f8191e0f3d05da64fad4e06eb3291e11b'}, {'bytes': 17088, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/resource_guard.py', 'sha256': 'bfc170c98ccaec99f4d82ea94c9a3a351e116af5eb7145ee4a68431665683337'}, {'bytes': 11981, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/roster-manifest-v1.json', 'sha256': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3'}, {'bytes': 30766, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/roster_runtime.py', 'sha256': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b'}, {'bytes': 12443, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/scale-independent-acceptance-v1.json', 'sha256': 'cb0381acedde36886199e8dd7278449cd1d0ae819330fa1efafe1e2e6febd9dc'}, {'bytes': 19326, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/train_core.py', 'sha256': 'aa93403c81406b158b37cf912b84767b679f5f3070d89ac82230d255172b49f7'}, {'bytes': 14040636, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/training-captures.json', 'sha256': '69f511e12c7bb3f50fa3f867516bc07eba701873f9df0e598aa19bbcc73604ff'}, {'bytes': 10385, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/transfer_controls.py', 'sha256': 'b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8'}, {'bytes': 11982, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/transfer_launch.py', 'sha256': 'f68a2b74ae673884f7ef9f20274aa8d6f7348bb47972481e91f2d29ec14cbf3e'}, {'bytes': 10847, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/transfer_runtime.py', 'sha256': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/pilot_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/code-v1/protocol-gh200-v1.json', '--protocol-sha256', '729ed6757ebba800e5c857896d81751f8191e0f3d05da64fad4e06eb3291e11b']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-pure-kl-generalization-v1/attempt-v1/gh200/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'729ed6757ebba800e5c857896d81751f8191e0f3d05da64fad4e06eb3291e11b','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=4860)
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'729ed6757ebba800e5c857896d81751f8191e0f3d05da64fad4e06eb3291e11b','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
