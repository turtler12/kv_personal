from pathlib import Path
import subprocess,json,time,os
root=Path('/home/ubuntu/cross-family-scale72-20261003')
command=[str(root/'runtime-v2/bin/python'),'-u',str(root/'reproducibility-diagnostic-src-v1/diagnose_two_pass_repro_v1.py'),'--root',str(root),'--output',str(root/'reproducibility-diagnostic-v1/result.json')]
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
started=time.time()
code=subprocess.run(command,check=False).returncode
with (root/'reproducibility-diagnostic-v1-exit.json').open('x') as f:
 json.dump({'command':command,'exit_code':code,'started':started,'finished':time.time(),'cpu_only':True},f,indent=2,sort_keys=True)
 f.write(chr(10))
raise SystemExit(code)
