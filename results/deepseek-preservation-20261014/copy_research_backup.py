import os,json,pathlib,subprocess,hashlib,sqlite3,datetime,traceback
os.umask(0o077)
BASE=pathlib.Path('/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014')
ROOTS=['/home/ubuntu/dense-latent-replication-20261008', '/home/ubuntu/onetriangle-model-images-20261010', '/home/ubuntu/batch-token-experiment-20260823T204217Z', '/home/ubuntu/deepseek_fullkv_image', '/home/ubuntu/deepseek_latency_campaign', '/home/ubuntu/onetriangle-qwen-generalization-20261004', '/home/ubuntu/onetriangle-inference-endpoint-20261007', '/home/ubuntu/deepseek-gateway-65321b3', '/home/ubuntu/qwen-ministral-long-context-20261007', '/home/ubuntu/musique-structured-calibration-v1', '/home/ubuntu/onetriangle-recovery', '/home/ubuntu/dense-kv-ablation-20261009', '/home/ubuntu/deepseek_fullkv_patch', '/home/ubuntu/deepseek_kv_transfer_campaign', '/home/ubuntu/deepseek_ssm_campaign', '/home/ubuntu/batch-token-32768-experiment-20260823T210551Z', '/home/ubuntu/dense-ladder-20261008', '/home/ubuntu/cross-family-scale72-20261003']
EXCLUDES=['tests/test_proxy_mode.py','.ssh/','.cloudflared/','.env','.env.*','*.env','*.pem','*.key','credentials','credentials.json','token','stored_tokens','.git/','*.tar.gz','*.tgz','*.zip','*.tar','*.db','*.db-wal','*.db-shm']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,obj):
 p=BASE/'control'/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
mount=json.loads(subprocess.check_output(['findmnt','-J','-T',str(BASE)]))['filesystems'][0]
assert mount['source']=='8bda2cef-42ed-4795-95a0-2521e0ed8885',mount
assert os.stat(BASE).st_dev!=os.stat('/home/ubuntu').st_dev
BASE.chmod(0o700);(BASE/'control').mkdir(exist_ok=True,mode=0o700)
s={'phase':'copying_initial_live_snapshot','started_utc':now(),'completed':[],'exclusions':EXCLUDES,'no_cleanup_performed':True,'verification_pending':True}
try:
 probe=os.urandom(1024*1024);p=BASE/'control'/'sha256-probe.bin'
 with p.open('wb') as f:f.write(probe);f.flush();os.fsync(f.fileno())
 assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(probe).digest()
 save('write-read-verification.json',{'sha256':hashlib.sha256(probe).hexdigest(),'bytes':len(probe),'verified_utc':now()})
 dbdest=BASE/'private-database';dbdest.mkdir(exist_ok=True,mode=0o700)
 src=sqlite3.connect('file:/home/ubuntu/apps/onetriangle/shared/data/onetriangle.db?mode=ro',uri=True)
 dst=sqlite3.connect(dbdest/'onetriangle-initial.db');src.backup(dst)
 integrity=dst.execute('PRAGMA integrity_check').fetchall();assert integrity==[('ok',)],integrity
 dst.close();src.close()
 save('database-initial.json',{'integrity_check':'ok','created_utc':now(),'sha256':hashlib.sha256((dbdest/'onetriangle-initial.db').read_bytes()).hexdigest(),'consistent_online_backup':True,'final_snapshot_pending':True})
 for i,root in enumerate(ROOTS):
  dest=BASE/'files'/root.lstrip('/');dest.mkdir(parents=True,exist_ok=True)
  s.update(current_root=root,updated_utc=now());save('status.json',s)
  cmd=['rsync','-aH','--one-file-system','--numeric-ids','--info=progress2,stats2','--no-inc-recursive']
  for ex in EXCLUDES:cmd+=['--exclude',ex]
  with (BASE/'control'/('copy-%02d.log'%i)).open('w') as log:
   rc=subprocess.call(cmd+[root+'/',str(dest)+'/'],stdout=log,stderr=subprocess.STDOUT)
  if rc:raise RuntimeError('rsync exit %s for %s'%(rc,root))
  s['completed'].append(root);save('status.json',s)
 s.update(phase='initial_copy_complete_verification_pending',updated_utc=now(),current_root=None);save('status.json',s)
except BaseException as e:
 s.update(phase='failed_originals_untouched',updated_utc=now(),error=str(e));save('status.json',s);raise
