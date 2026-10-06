from pathlib import Path
import json,os,subprocess,time
r=Path('/home/ubuntu/cross-family-scale72-20261003')
s=r/'completed-lower-lr-adaptation-audit-src-v2'
o=r/'completed-lower-lr-adaptation-cpu-audit-run-v1'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research')}
for task,name in [('tokenizer-checkpoints','run_completed_lower_lr_adaptation_audits_v2.py'),('decode','run_completed_lower_lr_adaptation_decode_audit_v2.py')]:
    cmd=[str(r/'runtime-v2/bin/python'),'-u',str(s/name)]
    started=time.time()
    with (o/(task+'.log')).open('x') as log:
        child=subprocess.Popen(cmd,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        with (o/(task+'-launch.json')).open('x') as f:json.dump({'pid':child.pid,'started':started,'command':cmd},f,indent=2,sort_keys=True)
        code=child.wait()
    with (o/(task+'-exit.json')).open('x') as f:json.dump({'pid':child.pid,'started':started,'finished':time.time(),'exit_code':code},f,indent=2,sort_keys=True)
    if code:raise SystemExit(code)
with (o/'DONE.json').open('x') as f:json.dump({'finished':time.time(),'exit_code':0,'tasks':['tokenizer-checkpoints','decode']},f,indent=2,sort_keys=True)
