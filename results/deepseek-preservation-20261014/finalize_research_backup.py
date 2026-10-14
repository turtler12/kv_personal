import os,json,pathlib,subprocess,datetime,time,fnmatch,hashlib,types
os.umask(0o077)
B=pathlib.Path('/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014')
ROOTS=['/home/ubuntu/dense-latent-replication-20261008', '/home/ubuntu/onetriangle-model-images-20261010', '/home/ubuntu/batch-token-experiment-20260823T204217Z', '/home/ubuntu/deepseek_fullkv_image', '/home/ubuntu/deepseek_latency_campaign', '/home/ubuntu/onetriangle-qwen-generalization-20261004', '/home/ubuntu/onetriangle-inference-endpoint-20261007', '/home/ubuntu/deepseek-gateway-65321b3', '/home/ubuntu/qwen-ministral-long-context-20261007', '/home/ubuntu/musique-structured-calibration-v1', '/home/ubuntu/onetriangle-recovery', '/home/ubuntu/dense-kv-ablation-20261009', '/home/ubuntu/deepseek_fullkv_patch', '/home/ubuntu/deepseek_kv_transfer_campaign', '/home/ubuntu/deepseek_ssm_campaign', '/home/ubuntu/batch-token-32768-experiment-20260823T210551Z', '/home/ubuntu/dense-ladder-20261008', '/home/ubuntu/cross-family-scale72-20261003']
EX=['test_proxy_mode.py', '.ssh/', '.cloudflared/', '.env', '.env.*', '*.env', '*.pem', '*.key', 'credentials', 'credentials.json', 'token', 'stored_tokens', '.git/', '*.tar.gz', '*.tgz', '*.zip', '*.tar', '*.db', '*.db-wal', '*.db-shm']
VERIFY=pathlib.Path('/tmp/verify-preserved-root-20261014.py')
EXPECTED_VERIFY_SHA='ca7a30051b13431075e5b6549251e7d1c4781f5cfead90f43044219255b8a2a0'
assert os.geteuid()==0, 'Privileged process inspection is required'
VERIFIER_CODE=VERIFY.read_bytes()
assert hashlib.sha256(VERIFIER_CODE).hexdigest()==EXPECTED_VERIFY_SHA
verified=types.ModuleType('verified_boundary')
exec(compile(VERIFIER_CODE,str(VERIFY),'exec'),verified.__dict__)
assert os.stat(B).st_dev!=os.stat('/home/ubuntu').st_dev
assert json.loads(subprocess.check_output(['findmnt','-J','-T',str(B)]))['filesystems'][0]['source']=='8bda2cef-42ed-4795-95a0-2521e0ed8885'
C=B/'control'
verified.no_symlink_ancestors(B,include_leaf=True)
verified.no_symlink_ancestors(C,include_leaf=True)
assert json.loads(subprocess.check_output(['findmnt','-J','-T',str(B)]))['filesystems'][0]['target']==str(B.parent)
s={'phase':'waiting_for_copy','completed_roots':[],'failed_roots':[],'apps_and_opt_untouched':True,'verified_deletion_authorized':True}
def save():
 s['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();p=C/'finalize-research-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
def check_no_writers():
 for proc in pathlib.Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   cwd=os.readlink(proc/'cwd');name=(proc/'comm').read_text().strip()
   if any(cwd==r or cwd.startswith(r+'/') for r in ROOTS) and name!='rsync':raise RuntimeError('Unexpected process cwd in research root: '+proc.name)
   for f in (proc/'fd').iterdir():
    try:
     target=os.readlink(f)
     if not any(target==r or target.startswith(r+'/') for r in ROOTS):continue
     flag=next(x.split()[1] for x in (proc/'fdinfo'/f.name).read_text().splitlines() if x.startswith('flags:'))
     if int(flag,8)&3:raise RuntimeError('Open writable research file: '+target)
    except (FileNotFoundError,StopIteration):pass
  except (FileNotFoundError,ProcessLookupError):pass
try:
 save()
 while True:
  d=json.loads((C/'parallel-status.json').read_text())
  if d['phase']=='copy_failed_originals_untouched':raise RuntimeError('Initial backup failed')
  if d['phase']=='parallel_copy_complete_final_verification_pending':break
  if subprocess.run(['systemctl','is-active','--quiet','codex-preserve-deepseek-parallel-20261014.service']).returncode:raise RuntimeError('Copy service stopped before completion')
  time.sleep(30)
 assert json.loads((C/'supplement-status.json').read_text())['phase']=='selected_files_verified'
 check_no_writers()
 marker=C/'writers-quiesced.json'
 if os.path.lexists(marker):verified.no_symlink_ancestors(marker,include_leaf=True)
 marker.write_text(json.dumps({'writers_quiesced':True,'hostname':'209-20-157-40','roots':ROOTS,'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'basis':'Known campaign and GPU servers stopped; fresh /proc scan found no writable research descriptors or unexpected research working directories.'},indent=2));marker.chmod(0o600)
 # Small roots first; an error retains that root and stops all further deletion.
 order=sorted(ROOTS,key=lambda r:r.endswith(('cross-family-scale72-20261003','dense-ladder-20261008','qwen-ministral-long-context-20261007','onetriangle-model-images-20261010')))
 for root in order:
  check_no_writers();s.update(phase='final_sync',current_root=root);save()
  dest=B/'files'/root.lstrip('/');assert dest.is_dir() and not dest.is_symlink()
  verified.validate_cli_boundaries(pathlib.Path(root),dest,marker)
  cmd=['rsync','-aH','--one-file-system','--numeric-ids']
  for ex in EX:cmd+=['--exclude',ex]
  tag=hashlib.sha256(root.encode()).hexdigest()[:16]
  with (C/('final-sync-'+tag+'.log')).open('w') as log:subprocess.run(cmd+[root+'/',str(dest)+'/'],stdout=log,stderr=subprocess.STDOUT,check=True)
  exclusions=[]
  for parent,dirs,files in os.walk(root,followlinks=False):
   for n in list(dirs)+files:
    p=pathlib.Path(parent)/n;rel=p.relative_to(root)
    matched=any(any(fnmatch.fnmatchcase(part,ex.rstrip('/')) for part in rel.parts) for ex in EX)
    # Only named intentional copy omissions are retained; never waive arbitrary missing files.
    if (n in ('test_proxy_mode.py','onetriangle-platform-e861dee-recovery.tar.gz','onetriangle-prod-e861dee.tar.gz','deepseek-gateway-65321b3.tar.gz') or (matched and not os.path.lexists(dest/rel))):
     exclusions.append(str(p))
     if n in dirs:dirs.remove(n)
  ep=C/('retained-exclusions-'+tag+'.json');ep.write_text(json.dumps(exclusions,indent=2))
  s.update(phase='verifying_then_removing_verified_files');save()
  with (C/('finalize-'+tag+'.log')).open('w') as log:
   assert hashlib.sha256(VERIFIER_CODE).hexdigest()==EXPECTED_VERIFY_SHA
   check_no_writers()
   rc=subprocess.call(['/usr/bin/python3','-c',VERIFIER_CODE.decode(),root,'--exclusions',str(ep),'--delete-verified'],stdout=log,stderr=subprocess.STDOUT)
  if rc:
   s['failed_roots'].append(root);raise RuntimeError('Verification/cleanup stopped for '+root)
  s['completed_roots'].append(root);save()
 s.update(phase='research_verified_files_removed_retained_exclusions_remain',current_root=None);save()
except BaseException as e:
 s.update(phase='stopped_no_further_deletion',error=str(e));save();raise
