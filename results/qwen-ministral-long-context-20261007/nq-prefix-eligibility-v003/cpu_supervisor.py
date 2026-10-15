
import json,os,pathlib,subprocess,sys,time,traceback
p=pathlib.Path(sys.argv[1])
c=json.loads((p/'config.json').read_text())
def save(value):
 value.update(time=time.time(),supervisor_pid=os.getpid(),cpu_only=True)
 temp=p/'supervisor-status.json.tmp'
 temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p/'supervisor-status.json')
try:
 save(dict(stage='starting'))
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
 with (p/'worker.log').open('xb') as out:
  worker=subprocess.Popen(c['command'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env)
  save(dict(stage='running',worker_pid=worker.pid,command=c['command']))
  rc=worker.wait()
 save(dict(stage='completed' if rc==0 else 'failed',returncode=rc,worker_pid=worker.pid,command=c['command']))
except BaseException:
 save(dict(stage='supervisor-failed',error=traceback.format_exc()))
 raise
