
import fcntl,hashlib,importlib.util,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('accepted_endpoint_01536','repeat_pass_endpoint_02496');SCOPES=('dev','train')
def timeout(_s,_f):raise TimeoutError('evaluation physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
def raw(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  a=os.fstat(fd)
  if not __import__('stat').S_ISREG(a.st_mode):raise RuntimeError('nonregular file: '+str(path))
  chunks=[]
  while True:
   block=os.read(fd,8<<20)
   if not block:break
   chunks.append(block)
  data=b''.join(chunks);b=os.fstat(fd);c=path.lstat()
  ident=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns)
  if ident(a)!=ident(b) or ident(b)!=ident(c) or len(data)!=b.st_size:raise RuntimeError('file changed: '+str(path))
  return data
 finally:os.close(fd)
def sha(path):return hashlib.sha256(raw(path)).hexdigest()
def bind(path):
 data=raw(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def statid(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 value=json.loads(raw(path))
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in raw(path).splitlines() if x.strip()]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def same(value,path):return isinstance(value,dict) and value.get('bytes')==path.stat().st_size and value.get('sha256')==sha(path)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
config=read(config_path);config_sha=sha(config_path);producer=module('repeat_eval_producer',code/'evaluate_phase.py');recovery=root/'collector-recovery-v1/collect_evaluation.py'
if sha(recovery)!=sys.argv[3]:raise RuntimeError('reviewed recovery collector changed')
collector=module('repeat_eval_collector',recovery);inputs=producer.validate_config(config,config_path,config_sha)
if installed.get('evaluate_phase.py')!=sha(code/'evaluate_phase.py') or installed.get('collect_evaluation.py')!=sha(code/'collect_evaluation.py'):raise RuntimeError('installed evaluation code changed')
for name,digest in installed.items():
 path=code/name
 if not path.is_file() or path.is_symlink() or sha(path)!=digest:raise RuntimeError('installed file changed: '+name)
exitv=read(attempt/'exit.json');launch=read(attempt/'launch.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json');dispatch=read(attempt/'dispatch.json')
monitor=read(attempt/'monitor-launch.json');runrow=read(run/'RUN.json')
for label,value in [('exit',exitv),('launch',launch),('dispatch',dispatch),('monitor',monitor),('result',result)]:flags(value,label)
if set(dispatch)!={'schema','monitor_pid','unix','config_sha256','output',*FLAGS} or set(monitor)!={*dispatch,'arguments'} or set(launch)!={'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS} or set(exitv)!={*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'} or set(runrow)!={'schema','pid','started_unix','config_sha256','worker_id'} or set(work)!={'schema','pid','completed_unix','config_sha256','result','flags'}:raise RuntimeError('lifecycle fields changed')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','rows_by_scope','frozen_cases','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed','train_evaluation_performed',*FLAGS}
if set(result)!=result_keys:raise RuntimeError('result fields changed')
if dispatch.get('schema')!='qwen-granite-repeat-pass-evaluation-dispatch/v1' or monitor.get('schema')!='qwen-granite-repeat-pass-evaluation-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-repeat-pass-evaluation-run/v1' or runrow.get('worker_id')!='gh200' or work.get('schema')!='qwen-granite-repeat-pass-evaluation-work-complete/v1' or work.get('flags')!=FLAGS or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==exitv.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==exitv.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=2400 or launch.get('cublas_workspace_config')!=':4096:8' or any(exitv.get(k)!=launch.get(k) for k in launch) or exitv.get('returncode')!=0 or exitv.get('timed_out') is not False or exitv.get('child_reaped') is not True or exitv.get('signals_received')!=[] or exitv.get('signals_sent')!=[]:raise RuntimeError('launch lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],exitv['finished_unix']]
if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>exitv['finished_unix']:raise RuntimeError('lifecycle chronology changed')
if result.get('schema')!='qwen-granite-repeat-pass-evaluation-result/v1' or result.get('config_sha256')!=config_sha or result.get('evaluation_rows')!=256 or result.get('strict_zero') is not True or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('train_evaluation_performed') is not True or result.get('seeded_untrained_frozen') is not True:raise RuntimeError('result contract changed')
if not same(work.get('result'),run/'result.json') or work.get('config_sha256')!=config_sha:raise RuntimeError('work receipt changed')
if not same(result.get('cleanup'),run/'cleanup.json') or not same(result.get('model_before'),run/'model-before.json') or not same(result.get('model_after'),run/'model-after.json') or not same(result.get('resources'),run/'resources.jsonl') or not same(result.get('checkpoint_identities'),run/'checkpoint-identities.json') or not same(result.get('tensor_inventory'),run/'tensor-inventory.json') or not same(result.get('native_references_frozen'),run/'native/NATIVE-REFERENCES-FROZEN.json') or not same(result.get('seeded_untrained_before'),run/'evaluation/seeded-untrained-before.json') or not same(result.get('seeded_untrained_after'),run/'evaluation/seeded-untrained-after.json'):raise RuntimeError('result metadata binding changed')
if read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict-zero cleanup changed')
if raw(run/'model-before.json')!=raw(run/'model-after.json'):raise RuntimeError('Granite model changed')
checkpoint_identity=read(run/'checkpoint-identities.json')
if checkpoint_identity.get('unchanged') is not True or checkpoint_identity.get('before')!=checkpoint_identity.get('after') or checkpoint_identity.get('before')!=inputs['checkpoint_stats']:raise RuntimeError('checkpoint identities changed')
source_stats=[]
for scope in SCOPES:
 scope_inputs=inputs['scopes'][scope]
 for case in scope_inputs['cases']:
  record=scope_inputs['source_by_id'][case['id']];observed=statid(pathlib.Path(record['file']['path']))
  if observed!=record.get('stat_identity'):raise RuntimeError('source stat identity changed')
  source_stats.append(observed)
if len(source_stats)!=128 or len({(row['device'],row['inode']) for row in source_stats})!=128:raise RuntimeError('source inventory changed')
train_native_stats=[]
for record,accepted in zip(inputs['train_native_manifest']['records'],inputs['train_native_stats'],strict=True):
 observed=statid(pathlib.Path(record['file']['path']))
 if observed!=accepted:raise RuntimeError('historical native stat identity changed')
 train_native_stats.append(observed)
if len({(row['device'],row['inode']) for row in train_native_stats})!=64:raise RuntimeError('historical native inventory changed')
refs_path=pathlib.Path(result['native_references']['dev']['path']);refs=read(refs_path);dev_records=refs.get('records')
if not same(result['native_references']['dev'],refs_path) or result['native_references']['train']!=config['train_native_references']:raise RuntimeError('native manifest binding changed')
if refs.get('schema')!='qwen-granite-repeat-pass-native-reference-manifest/v1' or not isinstance(dev_records,list) or len(dev_records)!=64:raise RuntimeError('DEV native manifest changed')
dev_by_id={row['case_id']:row for row in dev_records};declared=[pathlib.Path(row['file']['path']) for row in dev_records];collector.validate_native_inventory(attempt,declared);dev_stats=[statid(path) for path in declared]
rows_by_scope=result.get('rows_by_scope')
if not isinstance(rows_by_scope,dict) or set(rows_by_scope)!=set(SCOPES):raise RuntimeError('scope result changed')
for scope in SCOPES:
 cases=inputs['scopes'][scope]['cases'];native_by_id=dev_by_id if scope=='dev' else {row['case_id']:row for row in inputs['train_native_manifest']['records']}
 if result.get('frozen_cases',{}).get(scope)!=cases:raise RuntimeError('frozen cases changed')
 if set(rows_by_scope[scope])!=set(LABELS):raise RuntimeError('candidate order inventory changed')
 for label in LABELS:
  meta=rows_by_scope[scope][label];flags(meta,scope+' '+label)
  if meta.get('scope')!=scope or meta.get('label')!=label or meta.get('rows')!=64 or meta.get('case_ids')!=[case['id'] for case in cases] or meta.get('adapter_frozen') is not True:raise RuntimeError('candidate metadata changed')
  before=pathlib.Path(meta['adapter_before']['path']);after=pathlib.Path(meta['adapter_after']['path']);measure_path=pathlib.Path(meta['measurements']['path'])
  if not same(meta['adapter_before'],before) or not same(meta['adapter_after'],after) or not same(meta['measurements'],measure_path):raise RuntimeError('candidate metadata binding changed')
  if raw(before)!=raw(after):raise RuntimeError('adapter changed')
  measured=lines(measure_path)
  if len(measured)!=64:raise RuntimeError('measurement count changed')
  for case,row in zip(cases,measured,strict=True):
   selection=inputs['scopes'][scope]['selection'];selection=None if selection is None else selection[case['id']]
   collector.validate_measurement_row(row,case,inputs['scopes'][scope]['donor'][case['id']],scope=scope,selection=selection,native_reference=native_by_id[case['id']]['file'])
   collector.validate_token_proofs(native_by_id[case['id']],row,case,launch_pid=launch['pid'],target_artifact=producer.TARGET_ARTIFACT,native_launch_pid=None if scope=='dev' else native_by_id[case['id']]['trace'][0]['process_id'])
admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');resources=lines(run/'resources.jsonl');freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');inventory=read(run/'tensor-inventory.json');seeded_before=read(run/'evaluation/seeded-untrained-before.json');seeded_after=read(run/'evaluation/seeded-untrained-after.json');cuda=config['cuda']
collector.validate_runtime_evidence(admission=admission,controls=controls,resources=resources,launch_pid=launch['pid'],config=config,result=result,native_manifest=refs,native_freeze=freeze,tensor_inventory=inventory,seeded_before=seeded_before,seeded_after=seeded_after)
if not same(freeze.get('manifest'),run/'native/references.json'):raise RuntimeError('native freeze manifest binding changed')
metadata={}
for path in sorted(attempt.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in attempt')
 if path.is_file() and path.suffix!='.pt':metadata[str(path.relative_to(attempt))]=raw(path).decode('utf8')
metadata_bindings={name:bind(attempt/name) for name in metadata}
collector.validate_metadata_inventory(set(metadata))
pids={launch['pid'],launch['monitor_pid']}
for pid in pids:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise RuntimeError('task pid remains')
with pathlib.Path(config['lock']['path']).open('a+b') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(parts[1].strip()) for line in raw_gpu.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!=set(cuda['external_owner_baseline']):raise RuntimeError('GPU owner closure changed')
signal.alarm(0);print(json.dumps({'schema':'qwen-granite-repeat-pass-evaluation-prehash-metadata-check/v1','config_sha256':config_sha,'verdict':'PASS_PREHASH_METADATA','measurements':256,'metadata_files':len(metadata),'source_files_statted':128,'historical_native_files_statted':64,'checkpoint_files_statted':3,'new_native_files_hashed':0,'historical_tensor_files_hashed':0,'contains_tensors':False,**FLAGS},sort_keys=True))
