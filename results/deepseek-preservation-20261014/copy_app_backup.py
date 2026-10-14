import os, json, pathlib, subprocess, datetime
os.umask(0o077)
B=pathlib.Path('/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014')
EX=['.ssh/','.cloudflared/','.env','.env.*','*.env','*.pem','*.key','credentials','credentials.json','token','stored_tokens','.git/','*.tar.gz','*.tgz','*.zip','*.tar','*.db','*.db-wal','*.db-shm','tests/test_proxy_mode.py']
assert os.stat(B).st_dev!=os.stat('/home/ubuntu').st_dev
assert json.loads(subprocess.check_output(['findmnt','-J','-T',str(B)]))['filesystems'][0]['source']=='8bda2cef-42ed-4795-95a0-2521e0ed8885'
s={'phase':'copying_approved_apps','completed':[],'credential_exclusions':EX,'no_cleanup_performed':True}
def save():
 p=B/'control'/'apps-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
try:
 for root in ['/home/ubuntu/apps','/opt/deepseek-gateway']:
  d=B/'files'/root.lstrip('/');d.mkdir(parents=True,exist_ok=True);s['current']=root;save()
  cmd=['rsync','-aH','--one-file-system','--numeric-ids','--info=stats2']
  for x in EX:cmd+=['--exclude',x]
  with (B/'control'/'apps-copy.log').open('a') as log:subprocess.run(cmd+[root+'/',str(d)+'/'],stdout=log,stderr=subprocess.STDOUT,check=True)
  s['completed'].append(root);save()
 s.update(phase='app_copy_complete_final_sync_and_verification_pending',current=None,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
except BaseException as e:
 s.update(phase='failed_originals_untouched',error=str(e));save();raise
