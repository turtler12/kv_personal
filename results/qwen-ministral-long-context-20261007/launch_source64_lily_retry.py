"""Retry the approved source diagnostic using lily's durable public model cache."""
import json
from pathlib import Path
import shlex
import subprocess

REMOTE = r"""
import datetime,json,os,pathlib,subprocess,time
root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007')
bundle=root/'source64-v001'
previous=json.loads((root/'source64-v001-launch.json').read_text())
previous_status=json.loads((root/'runs'/previous['attempt']/'status.json').read_text())
assert previous_status['stage']=='failed'
for pid in (previous['pid'], previous_status.get('child_pid')):
    if pid:
        proc=pathlib.Path('/proc')/str(pid)
        assert not proc.exists(), 'previous worker is still present'
assert json.loads((root/'source64-v001-remote-cpu-tests.json').read_text())['returncode']==0
model='/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
assert (pathlib.Path(model)/'config.json').is_file()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
check=subprocess.check_output([str(root/'runtime/bin/python'),'-c',
    'from transformers import AutoTokenizer; import json; p='+repr(model)+'; t=AutoTokenizer.from_pretrained(p,local_files_only=True); print(json.dumps(dict(tokenizer=type(t).__name__,size=len(t))))'],env=env,text=True)
attempt='source64-v001-lily-cachepath-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
shared=root/'source64-resource.lock'
assert shared.is_file()
# Invoke the approved module with a host-specific public-model path. The model
# revision, inputs, scoring, queue admission and uploaded source stay unchanged.
program='''
import json,subprocess
from pathlib import Path
from source64_queue import run_queue
ROOT=Path(ROOT_VALUE)
ATTEMPT=ATTEMPT_VALUE
MODEL=MODEL_VALUE
def launch_worker(command, **kwargs):
    assert Path(command[2]).name=='source64_feasibility.py'
    bootstrap="import sys; import source64_feasibility as run; run.SOURCE_PATH="+repr(MODEL)+"; sys.argv=['source64_feasibility.py']+sys.argv[1:]; raise SystemExit(run.main())"
    actual=[command[0],'-u','-c',bootstrap]+command[3:]
    budget=command[command.index('--budgets')+1]
    receipt=dict(requested_command=command,actual_command=actual,source_path_override=MODEL,reason='Use durable existing public cache; shared-memory alias disappeared after deployment session')
    with (ROOT/'runs'/ATTEMPT/('worker-command-'+budget+'.json')).open('x') as f: json.dump(receipt,f,indent=2)
    return subprocess.Popen(actual, **kwargs)
run_queue(ROOT,'source64-v001',ATTEMPT,shared_lock=ROOT/'source64-resource.lock',popen_factory=launch_worker)
'''.replace('ROOT_VALUE',repr(str(root))).replace('ATTEMPT_VALUE',repr(attempt)).replace('MODEL_VALUE',repr(model))
command=['/usr/bin/python3','-u','-c',program]
receipt=dict(host='ubuntu@68.209.73.165',time=time.time(),attempt=attempt,bundle='source64-v001',command=command,shared_lock=str(shared),status='launching',pid=None,development_only=True,transfer_validated=False,source_path_override=model,tokenizer_check=json.loads(check),previous_attempt=previous['attempt'])
with (root/('launch-'+attempt+'.json')).open('x') as f: json.dump(receipt,f,indent=2)
with (root/(attempt+'-supervisor.log')).open('x') as log:
    child=subprocess.Popen(command,cwd=bundle,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
receipt.update(pid=child.pid,status='started')
(root/('launch-'+attempt+'.json')).write_text(json.dumps(receipt,indent=2))
archive=root/('launch-'+previous['attempt']+'.json')
with archive.open('x') as f: json.dump(previous,f,indent=2)
tmp=root/'source64-v001-launch.tmp'
tmp.write_text(json.dumps(receipt,indent=2))
tmp.replace(root/'source64-v001-launch.json')
print(json.dumps(receipt))
"""


def main():
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
         'ubuntu@68.209.73.165', shlex.join(['/usr/bin/python3', '-c', REMOTE])],
        capture_output=True, text=True, timeout=50, check=True)
    receipt = json.loads(result.stdout)
    path = Path(__file__).resolve().parent / ('launch-' + receipt['attempt'] + '.json')
    with path.open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
