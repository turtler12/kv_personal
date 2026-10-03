import json,subprocess,time
from pathlib import Path
root=Path('/home/ubuntu/cross-family-scale-20261001')
import tarfile
(root/'src-v4').mkdir()
with tarfile.open(root/'deploy-v4.tar.gz') as archive: archive.extractall(root/'src-v4')
argv=['python3',str(root/'supervise.py'),'--version','src-v4','--pilot','14b-pilot-v3','--campaign','campaign-v2']
assert (root/'14b-pilot-v3/DONE.json').exists()
assert not (root/'14b-pilot-v3/FAILED.json').exists()
assert not (root/'campaign-v2').exists()
with (root/'campaign-v2.log').open('x') as log:
    process=subprocess.Popen(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record={'time':time.time(),'pid':process.pid,'argv':argv}
(root/'campaign-v2-launch.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
