import os,json,pathlib,subprocess,datetime,concurrent.futures,threading
os.umask(0o077)
B=pathlib.Path('/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014')
ROOTS=['/home/ubuntu/dense-latent-replication-20261008', '/home/ubuntu/onetriangle-model-images-20261010', '/home/ubuntu/batch-token-experiment-20260823T204217Z', '/home/ubuntu/deepseek_fullkv_image', '/home/ubuntu/deepseek_latency_campaign', '/home/ubuntu/onetriangle-qwen-generalization-20261004', '/home/ubuntu/onetriangle-inference-endpoint-20261007', '/home/ubuntu/deepseek-gateway-65321b3', '/home/ubuntu/qwen-ministral-long-context-20261007', '/home/ubuntu/musique-structured-calibration-v1', '/home/ubuntu/onetriangle-recovery', '/home/ubuntu/dense-kv-ablation-20261009', '/home/ubuntu/deepseek_fullkv_patch', '/home/ubuntu/deepseek_kv_transfer_campaign', '/home/ubuntu/deepseek_ssm_campaign', '/home/ubuntu/batch-token-32768-experiment-20260823T210551Z', '/home/ubuntu/dense-ladder-20261008', '/home/ubuntu/cross-family-scale72-20261003']
EX=['test_proxy_mode.py', '.ssh/', '.cloudflared/', '.env', '.env.*', '*.env', '*.pem', '*.key', 'credentials', 'credentials.json', 'token', 'stored_tokens', '.git/', '*.tar.gz', '*.tgz', '*.zip', '*.tar', '*.db', '*.db-wal', '*.db-shm']
assert os.stat(B).st_dev!=os.stat('/home/ubuntu').st_dev
assert json.loads(subprocess.check_output(['findmnt','-J','-T',str(B)]))['filesystems'][0]['source']=='8bda2cef-42ed-4795-95a0-2521e0ed8885'
control=B/'control';lock=threading.Lock()
s={'phase':'parallel_initial_copy','completed':[],'running':{},'errors':[],'workers':8,'no_cleanup_performed':True}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save():
 s['updated_utc']=now();p=control/'parallel-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
tasks=[]
for root in ROOTS:
 p=pathlib.Path(root);assert p.is_dir() and not p.is_symlink()
 # Split only the very large static trees. Symlinks are never traversed.
 if p.name in ['cross-family-scale72-20261003','dense-ladder-20261008','onetriangle-model-images-20261010']:
  (B/'files'/root.lstrip('/')).mkdir(parents=True,exist_ok=True)
  for child in sorted(p.iterdir()):
   if child.name not in ['.git','.ssh','.cloudflared']:tasks.append(str(child))
 else:tasks.append(root)
s['task_count']=len(tasks);save()
def copy(item):
 i,root=item;p=pathlib.Path(root);d=B/'files'/root.lstrip('/');directory=p.is_dir() and not p.is_symlink()
 d.parent.mkdir(parents=True,exist_ok=True)
 if directory:d.mkdir(exist_ok=True)
 cmd=['rsync','-aH','--one-file-system','--numeric-ids','--info=stats2']
 for ex in EX:cmd+=['--exclude',ex]
 # Apply exclusions even when a split task names an individual archive/file.
 import fnmatch
 if not directory and any('/' not in ex and fnmatch.fnmatch(p.name,ex) for ex in EX):return
 cmd += [root+'/' if directory else root,str(d)+'/' if directory else str(d.parent)+'/']
 with lock:s['running'][str(i)]=root;save()
 with (control/('parallel-%03d.log'%i)).open('w') as log:rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT)
 with lock:
  s['running'].pop(str(i),None)
  if rc:s['errors'].append({'path':root,'exit':rc})
  else:s['completed'].append(root)
  save()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(copy,enumerate(tasks)))
s['phase']='copy_failed_originals_untouched' if s['errors'] else 'parallel_copy_complete_final_verification_pending';save()
if s['errors']:raise SystemExit(1)
