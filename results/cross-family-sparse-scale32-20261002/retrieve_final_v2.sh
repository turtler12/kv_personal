#!/bin/sh
set -eu
study_dir=/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes ubuntu@192.222.52.111 /home/ubuntu/model-mesh-20260926/runtime/bin/python - > "$study_dir/completed-metadata-v2.tar.gz" <<'PY'
from pathlib import Path
import hashlib,json,sys,tarfile,io
root=Path('/home/ubuntu/cross-family-sparse-scale32-20261002')
run=root/'comparison-v2'
assert (run/'DONE.json').is_file() and not (run/'FAILED.json').exists()
exit_record=json.loads((root/'comparison-v2.exit.json').read_text());assert exit_record['exit_code']==0
paths=sorted(p for p in run.rglob('*') if p.is_file() and p.suffix in {'.json','.jsonl'})
paths += [root/'comparison-v2.exit.json',root/'supervisor-v2-status.json']
receipt={'finished':exit_record['finished'],'files':{str(p.relative_to(root)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in paths}}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 for p in paths:
  assert not p.is_symlink()
  archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
 data=(json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode()
 info=tarfile.TarInfo('remote-final-receipt.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
PY
python3 - "$study_dir" <<'PY'
from pathlib import Path
import hashlib,json,sys,tarfile
root=Path(sys.argv[1]);dest=root/'remote-evidence'
with tarfile.open(root/'completed-metadata-v2.tar.gz') as archive:
 for member in archive.getmembers():
  assert member.isfile()
  path=(dest/member.name).resolve()
  assert path.is_relative_to(dest.resolve())
  content=archive.extractfile(member).read()
  if path.exists():
   if path.name=='supervisor-v2-status.json':path=path.with_name('supervisor-v2-completed-status.json')
   else:assert path.read_bytes()==content,member.name
  path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
receipt=json.loads((dest/'remote-final-receipt.json').read_text())
for name,expected in receipt['files'].items():
 p=dest/name
 if name=='supervisor-v2-status.json':p=dest/'supervisor-v2-completed-status.json'
 assert p.stat().st_size==expected['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==expected['sha256'],name
print(json.dumps({'remote_local_hashes_match':True,'files':len(receipt['files']),'finished':receipt['finished']}))
PY
