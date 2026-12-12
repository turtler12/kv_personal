"""Resume the frozen queue with the existing canonical LoCoMo dependencies."""
import json
from pathlib import Path
import subprocess
import time

root=Path('/home/ubuntu/inkling-scaling-20261211')
assert all(row['scoring']['score_status']=='scored' for row in json.loads((root/'scorer-preflight.json').read_text()))
cmd=json.loads((root/'decode-command.json').read_text())
cmd[cmd.index('PYTHONPATH=/code')]='PYTHONPATH=/code:/home/ubuntu/fixed-tail-chart-20261209-preflight/scorer-packages'
cmd[cmd.index('--deadline')+1]=str(time.time()+10800)
(root/'decode-retry-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
(root/'status.json').write_text(json.dumps(dict(stage='decode',retry_reason='Existing nltk scorer dependencies added to Python path',time=time.time()))+'\n')
with (root/'decode-retry.log').open('w') as f:
    result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
(root/'status.json').write_text(json.dumps(dict(stage='complete' if result.returncode==0 else 'decode_failed',exit_code=result.returncode,time=time.time()))+'\n')
raise SystemExit(result.returncode)
