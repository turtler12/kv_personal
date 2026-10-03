import pathlib,subprocess,json,time,os
root=pathlib.Path(__file__).resolve().parent
started=time.time()
with (root/'verification.stdout.json').open('x') as out, (root/'verification.stderr.log').open('x') as err:
 try:
  child=subprocess.run(['python3',str(root/'verify.py')],stdout=out,stderr=err,timeout=1800)
  result={'returncode':child.returncode,'timed_out':False}
 except subprocess.TimeoutExpired:
  result={'returncode':None,'timed_out':True}
 result.update(started_unix=started,finished_unix=time.time(),supervisor_pid=os.getpid(),gpu_job_launched=False)
 (root/'exit.json').write_text(json.dumps(result,indent=2)+'\n')
