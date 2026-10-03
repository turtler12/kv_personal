import json,subprocess,time
from pathlib import Path
root=Path('/home/ubuntu/cross-family-scale-20261001')
argv=['python3',str(root/'supervise.py'),'--version','src-v3','--pilot','14b-pilot-v3','--campaign','campaign-v1']
assert (root/'14b-pilot-v3/DONE.json').exists()
assert not (root/'14b-pilot-v3/FAILED.json').exists()
assert not (root/'campaign-v1').exists()
with (root/'campaign-v1.log').open('x') as log:
    process=subprocess.Popen(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record={'time':time.time(),'pid':process.pid,'argv':argv}
(root/'campaign-v1-launch.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
