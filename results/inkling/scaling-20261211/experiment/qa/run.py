"""Detached supervisor for one shared decoder, original-ridge scalar pilot."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/home/ubuntu/inkling-scaling-20261211')
CODE=Path('/home/ubuntu/inkling-full-answer-20261210/code')
IMAGE='sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34'
RIDGE='/home/ubuntu/inkling-day1/logs/inkling-day1-train-20261207T2140Z/ridge'

def invoke(label,args,gpus=None):
    (ROOT/'status.json').write_text(json.dumps(dict(stage=label,time=time.time()))+'\n')
    cmd=['sudo','-n','docker','run','--rm','--ipc=host','--network=none','--name','inkling-scaling-'+label,
        '-e','PYTHONPATH=/code:/home/ubuntu/fixed-tail-chart-20261209-preflight/scorer-packages','-e','OMP_NUM_THREADS=4','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1',
        '-v',str(CODE)+':/code:ro','-v','/home/ubuntu:/home/ubuntu:ro','-v',str(ROOT)+':/experiment',
        '-v','/home/ubuntu/inkling-day1/models:/models:ro','-v',RIDGE+':/ridge:ro',
        '-v','/home/ubuntu/inkling-day1/inputs/gate-engine.json:/engine.json:ro',
        '-v','/home/ubuntu/inkling-day2/kernel-cache:/root/.cache','-w','/code']
    if gpus:cmd+=['--gpus',gpus]
    else:cmd+=['--runtime','runc','-e','CUDA_VISIBLE_DEVICES=']
    cmd+=['--entrypoint','python3',IMAGE]+args
    (ROOT/(label+'-command.json')).write_text(json.dumps(cmd,indent=2)+'\n')
    with (ROOT/(label+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)

try:
    invoke('prepare',['/experiment/prepare.py','prepare'])
    invoke('map',['-um','kvt_vllm.inkling_pilot','map','--plan','/experiment/baseline/plan.json','--directory','/experiment/baseline','--checkpoint','/ridge','--device','cuda:0','--resident'],'device=0')
    invoke('scale',['/experiment/prepare.py','scale'])
    invoke('decode',['-um','scripts.inkling_dev_decoder_queue','run','--output','/experiment/queue','--model','/models/Small','--engine-config','/engine.json','--revision','885d78bfca61a7e9a498e33cfa7ad35850533b8c','--deadline',str(time.time()+10800),'--quality-batch','4'],'all')
    (ROOT/'status.json').write_text(json.dumps(dict(stage='complete',time=time.time()))+'\n')
except Exception as e:
    old=json.loads((ROOT/'status.json').read_text())
    old.update(error=str(e),failed=True)
    (ROOT/'status.json').write_text(json.dumps(old)+'\n')
    raise
