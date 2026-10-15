import json,subprocess
from pathlib import Path
expected = '10.48.110.164:922ab5ca-3b3f-49ea-a603-43767aef20a2\t/lambda/nfs/lily\tnfs\trw,vers=4,proto=tcp,nconnect=8,comment=cloudconfig\t0\t0'
mounts=json.loads(subprocess.check_output(['findmnt','--json'],text=True))['filesystems']
def allmount(ms): return [m for x in ms for m in [x]+allmount(x.get('children',[]))]
assert not any(x['target']=='/lambda/nfs/lily' for x in allmount(mounts)), 'Shared volume remains mounted'
p=Path('/etc/fstab');original=p.read_text();assert original.splitlines().count(expected)==1,'fstab entry changed'
updated=''.join(('# Disabled by authorized experiment cleanup 2026-10-14: '+line if line.rstrip('\n')==expected else line) for line in original.splitlines(keepends=True))
p.write_text(updated)
r=subprocess.run(['systemctl','daemon-reload'],capture_output=True,text=True)
print(json.dumps({'fstab_original_line':expected,'disabled':True,'daemon_reload_exit':r.returncode,'external_data_deleted':False}))
