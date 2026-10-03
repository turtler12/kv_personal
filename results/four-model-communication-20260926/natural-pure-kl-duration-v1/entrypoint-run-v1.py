import hashlib,json,pathlib,os,signal,subprocess,time
rows=[{'bytes': 1514, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/PLAN.md', 'sha256': '26235454edece3e6dede178844e9cba83359bd08233e2471e284211459ac27bb'}, {'bytes': 23407, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/base_driver.py', 'sha256': '42ff599c79c7681f2809564a922362c32f9e5e96600aa7f7bff42dd0fe641140'}, {'bytes': 19953119, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/cases-v1.json', 'sha256': '9dafce7884ab428b259b1869e7dee3ed9fd2821115735f3ce39fda242bfb45c0'}, {'bytes': 34930, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/compare_generalization.py', 'sha256': '8d5b611a696517a358d03a4df65aea98fd05f23464da3755fcf243dff2b3b973'}, {'bytes': 10666, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/continuation_scoring.py', 'sha256': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb'}, {'bytes': 1036, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/data-readiness-v1.json', 'sha256': '03d39fef95f4435fcb46aaf53d5dc5ef8d002d78178ff1cb17c1affb1f00ca3b'}, {'bytes': 6440, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/gradient-audit-comparison-v2.json', 'sha256': '8774739b924c09d9529f8d80931b0a3e26031f7af75371080cc731e55f402477'}, {'bytes': 8861, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/gradient-audit-independent-acceptance-v1.json', 'sha256': '518be893ff696f32448dd898dc18db81de442a6855354ef5dc821daf75f7a31e'}, {'bytes': 13518, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_adapter.py', 'sha256': '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840'}, {'bytes': 10357, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_architectures.py', 'sha256': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6'}, {'bytes': 34984, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_rendering.py', 'sha256': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded'}, {'bytes': 1271, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/objective_switch.py', 'sha256': '6fe7c2fbe36da0a3213b1441568715d1e1e894a6caf910891fa0384b7c989da1'}, {'bytes': 47677, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/pilot_driver.py', 'sha256': 'f1c65b3d7c8a1d97205cc556d9c89a7a0f5ed48fe684f1c1f86ae297aa120049'}, {'bytes': 20705, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prepare_base.py', 'sha256': '383623d9e6cd613cddcaf87624cf93ab2b39ba14830d8162474535739148c547'}, {'bytes': 8558, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prepare_data.py', 'sha256': 'e0e79ca9e619811c5441153b269e8dbe0b3511648efaa25981c10489d3b93edd'}, {'bytes': 7146, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prior-generalization-acceptance-v1.json', 'sha256': 'e1352cf2c337aa6c3ba6124043df7c5abfeeeec06498f39a600ad3118a39c6eb'}, {'bytes': 9670, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/protocol-gh200-v1.json', 'sha256': '71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618'}, {'bytes': 17088, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/resource_guard.py', 'sha256': 'bfc170c98ccaec99f4d82ea94c9a3a351e116af5eb7145ee4a68431665683337'}, {'bytes': 11981, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/roster-manifest-v1.json', 'sha256': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3'}, {'bytes': 30766, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/roster_runtime.py', 'sha256': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b'}, {'bytes': 12443, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/scale-independent-acceptance-v1.json', 'sha256': 'cb0381acedde36886199e8dd7278449cd1d0ae819330fa1efafe1e2e6febd9dc'}, {'bytes': 20567, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/train_core.py', 'sha256': '94dfae44009fe2db3591f6f1972688606e75ac36bb91021ebf3e2f316f026df5'}, {'bytes': 14040636, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/training-captures.json', 'sha256': '69f511e12c7bb3f50fa3f867516bc07eba701873f9df0e598aa19bbcc73604ff'}, {'bytes': 10385, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_controls.py', 'sha256': 'b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8'}, {'bytes': 11982, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_launch.py', 'sha256': 'f68a2b74ae673884f7ef9f20274aa8d6f7348bb47972481e91f2d29ec14cbf3e'}, {'bytes': 10847, 'path': '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_runtime.py', 'sha256': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e'}]
for row in rows:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1') and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
command=['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/pilot_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/protocol-gh200-v1.json', '--protocol-sha256', '71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618']
root=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/attempt-v1/gh200/run-v1')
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
  launch={'pid':child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618','command':command}
  with launch_path.open('x') as out:json.dump(launch,out,indent=2)
  interruption['launch_persisted']=True
  if interruption['signum'] is not None:raise RuntimeError('diagnostic monitor interrupted: '+str(interruption['signum']))
  child.wait(timeout=10860)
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
 record={'pid':None if child is None else child.pid,'monitor_pid':os.getpid(),'started_unix':started,'protocol_sha256':'71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618','command':command,'finished_unix':time.time(),'returncode':None if child is None else child.returncode,'timed_out':timed_out,'error':error,'driver_running':child is not None and child.poll() is None,'quality_certified':False}
 with exit_path.open('x') as out:json.dump(record,out,indent=2)
print(json.dumps(record))
