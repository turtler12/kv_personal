"""Read only completed-domain counts and live resource-monitor observations."""
import json
from pathlib import Path
import operate

ROOT=Path(__file__).resolve().parent
script=r'''
import json,pathlib,sys,time
run=pathlib.Path(sys.argv[1]);answer={'unix':time.time(),'completed_domains':[],'memory_monitors':[]}
for p in sorted(run.glob('repeat-*.json')):
 x=json.loads(p.read_text())
 if 'rows' in x and 'domain' in x:answer['completed_domains'].append({'file':p.name,'domain':x['domain'],'repeat':x['repeat'],'cases':len(x['rows'])})
for p in sorted(run.glob('repeat-*-memory.jsonl')):
 lines=p.read_text().splitlines();last=None
 for line in reversed(lines):
  try:last=json.loads(line);break
  except json.JSONDecodeError:continue
 answer['memory_monitors'].append({'file':p.name,'observations':len(lines),'last':last})
for name in ['admission.json','DONE.json','FAILED.json']:
 p=run/name;answer[name]=json.loads(p.read_text()) if p.is_file() else None
print(json.dumps(answer,sort_keys=True))
'''
r=operate._remote_python('h100',script,[str(operate.REMOTE_ROOT/'attempt-v1'/'h100'/'run-v1')])
x=json.loads(r.stdout)
with (ROOT/'progress-observations.jsonl').open('a') as f:f.write(json.dumps(x,sort_keys=True)+'\n')
print(json.dumps(x,indent=2))
