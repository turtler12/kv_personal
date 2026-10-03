import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads('{"absolute_references": {"maximum_mean_mapped_nll_delta": 0.02, "maximum_mean_native_kl": 0.02}, "attention": "eager", "audit_comparison": {"bytes": 6440, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/gradient-audit-comparison-v2.json", "sha256": "8774739b924c09d9529f8d80931b0a3e26031f7af75371080cc731e55f402477"}, "audit_independent_acceptance": {"bytes": 8861, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/gradient-audit-independent-acceptance-v1.json", "sha256": "518be893ff696f32448dd898dc18db81de442a6855354ef5dc821daf75f7a31e"}, "case_count": 2112, "checkpoint_steps": [0, 8192], "code": {"base_driver": {"bytes": 23407, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/base_driver.py", "sha256": "42ff599c79c7681f2809564a922362c32f9e5e96600aa7f7bff42dd0fe641140"}, "comparator": {"bytes": 34930, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/compare_generalization.py", "sha256": "8d5b611a696517a358d03a4df65aea98fd05f23464da3755fcf243dff2b3b973"}, "controls": {"bytes": 10385, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_controls.py", "sha256": "b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8"}, "driver": {"bytes": 47677, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/pilot_driver.py", "sha256": "f1c65b3d7c8a1d97205cc556d9c89a7a0f5ed48fe684f1c1f86ae297aa120049"}, "launch": {"bytes": 11982, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_launch.py", "sha256": "f68a2b74ae673884f7ef9f20274aa8d6f7348bb47972481e91f2d29ec14cbf3e"}, "mesh_adapter": {"bytes": 13518, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_adapter.py", "sha256": "9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840"}, "mesh_architectures": {"bytes": 10357, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_architectures.py", "sha256": "21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6"}, "mesh_rendering": {"bytes": 34984, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/mesh_rendering.py", "sha256": "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded"}, "objective_switch": {"bytes": 1271, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/objective_switch.py", "sha256": "6fe7c2fbe36da0a3213b1441568715d1e1e894a6caf910891fa0384b7c989da1"}, "prepare": {"bytes": 8558, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prepare_data.py", "sha256": "e0e79ca9e619811c5441153b269e8dbe0b3511648efaa25981c10489d3b93edd"}, "prepare_base": {"bytes": 20705, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prepare_base.py", "sha256": "383623d9e6cd613cddcaf87624cf93ab2b39ba14830d8162474535739148c547"}, "resource_guard": {"bytes": 17088, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/resource_guard.py", "sha256": "bfc170c98ccaec99f4d82ea94c9a3a351e116af5eb7145ee4a68431665683337"}, "roster_runtime": {"bytes": 30766, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/roster_runtime.py", "sha256": "37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b"}, "runtime": {"bytes": 10847, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/transfer_runtime.py", "sha256": "050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e"}, "scoring": {"bytes": 10666, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/continuation_scoring.py", "sha256": "f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb"}, "training": {"bytes": 20567, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/train_core.py", "sha256": "94dfae44009fe2db3591f6f1972688606e75ac36bb91021ebf3e2f316f026df5"}}, "comparison_baselines": ["starting_checkpoint"], "cuda": {"allocator_limit_bytes": 47244640256, "device": "cuda:0", "disk_reserve_bytes": 32212254720, "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109", "minimum_free_bytes": 53687091200, "minimum_host_available_bytes": 68719476736, "process_ceiling_bytes": 51539607552, "process_rss_ceiling_bytes": 68719476736, "protected_pid": 25085}, "data": {"bytes": 19953119, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/cases-v1.json", "sha256": "9dafce7884ab428b259b1869e7dee3ed9fd2821115735f3ce39fda242bfb45c0"}, "data_readiness": {"bytes": 1036, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/data-readiness-v1.json", "sha256": "03d39fef95f4435fcb46aaf53d5dc5ef8d002d78178ff1cb17c1affb1f00ca3b"}, "dev_cases": 64, "dimensions": {"rank": 256, "residual_rank": 64, "source_layers": 36, "source_width": 2048, "target_layers": 32, "target_width": 6144}, "endpoint_step": 8192, "evaluation_before_endpoints_frozen": false, "evaluation_candidates": ["starting_checkpoint", "duration_endpoint"], "evaluation_case_ids_sha256": "f8a9abfd3a2b8c7f382b38888ad7b73265e927fb8f26311a02addbc7680d35a4", "generalization_gates": {"large_nll_degradation_threshold": 0.1, "maximum_large_nll_degradations": 8, "maximum_mean_nll_degradation": 0.05, "minimum_cases_beating_all_controls": 20, "minimum_mean_kl_gain": 0.1, "minimum_paired_kl_improvements": 20, "required_native_parity_passes": 32}, "generalization_only": true, "interpretation": {"controls_required": true, "heldout_generalization": true, "winner_selected": false}, "lock": {"device": 64769, "inode": 19190451, "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"}, "manifest": {"bytes": 11981, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/roster-manifest-v1.json", "sha256": "a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3"}, "measurement_arms": ["native_cached", "mapped_correct_source", "physical_source_zero", "shuffled_source", "frozen_untrained_mapper"], "objectives": {"pure_kl": {"ce_coefficient": 0.0, "kl_native_to_mapped_coefficient": 1.0, "label": "pure_kl", "normalized_prefix_cache_mse_coefficient": 0.0, "weight_sweep": false}}, "operator_timeout_seconds": 10860, "optimizer": {"clip_norm": 1.0, "eps": 1e-06, "foreach": false, "lr": 1e-05, "name": "AdamW", "weight_decay": 0.01}, "output_root": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/attempt-v1/gh200", "parity": {"exact_argmax": true, "kl_tolerance": 1e-05, "nll_tolerance": 0.0001}, "plan": {"bytes": 1514, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/PLAN.md", "sha256": "26235454edece3e6dede178844e9cba83359bd08233e2471e284211459ac27bb"}, "prior_generalization_acceptance": {"bytes": 7146, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/prior-generalization-acceptance-v1.json", "sha256": "e1352cf2c337aa6c3ba6124043df7c5abfeeeec06498f39a600ad3118a39c6eb"}, "promotion_allowed": false, "qualification_allowed": false, "quality_certified": false, "route_qualified": false, "runtime_versions": {"MarkupSafe": "2.0.1", "jinja2": "3.1.6", "tokenizers": "0.22.2", "torch": "2.7.0", "transformers": "4.57.3"}, "scale_independent_acceptance": {"bytes": 12443, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/scale-independent-acceptance-v1.json", "sha256": "cb0381acedde36886199e8dd7278449cd1d0ae819330fa1efafe1e2e6febd9dc"}, "schema": "natural-pure-kl-duration-protocol/v1", "scored_tokens": 64, "seed": 2026100112, "source_alias": "qwen3", "source_load_dtype": "float16", "stage_timeout_seconds": {"evaluation": 1200, "source": 900, "training": 7800}, "starting_checkpoint": {"bytes": 392225017, "path": "/home/ubuntu/model-mesh-20260926/natural-scale-pilot-v1/attempt-v1/gh200/run-v1/recipient/training/step-02048.pt", "sha256": "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"}, "target_alias": "phi3", "target_execution_dtype": "float32", "target_load_dtype": "float16", "timeout_seconds": 10800, "train_cases": 2048, "training_arms": ["pure_kl"], "training_authorized": true, "training_capture_index": {"bytes": 14040636, "path": "/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/training-captures.json", "sha256": "69f511e12c7bb3f50fa3f867516bc07eba701873f9df0e598aa19bbcc73604ff"}, "training_only": false, "training_schedule_sha256": "09ac7ec9a674746eed71f6c6d01cea13f36b6aa7836cd3df6ee9d76bfb4b57e4", "updates_per_arm": 8192, "worker_id": "gh200"}');digest='71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618';archive_digest='dd8b7243f5a3cef73a61f895bc8369f15946c246ca1f685545ecc6dde52ea76c'
root=pathlib.Path(p['output_root']);run=root/'run-v1';strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path);value=json.loads(path.read_text());assert isinstance(value,dict);return value
def array(path):
 assert path.is_file() and not path.is_symlink(),str(path);value=json.loads(path.read_text());assert isinstance(value,list) and len(value)==2 and all(isinstance(x,dict) and x.get('finite') is True for x in value);return value
def lines(path):
 assert path.is_file() and not path.is_symlink(),str(path);return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def check(record,path=None):
 assert set(record)=={'path','bytes','sha256'},record
 actual=pathlib.Path(record['path']) if path is None else path
 assert record['path']==str(actual) and actual.is_file() and not actual.is_symlink(),str(actual)
 assert actual.stat().st_size==record['bytes'] and sha(actual)==record['sha256'],str(actual)
 return {'path':str(actual),'bytes':record['bytes'],'sha256':record['sha256']}
remote_protocol=pathlib.Path(p['code']['driver']['path']).parent/'protocol-gh200-v1.json'
assert sha(remote_protocol)==digest
for record in p['code'].values():check(record)
for key in ('manifest','data','plan','audit_comparison','audit_independent_acceptance',
            'training_capture_index','scale_independent_acceptance','data_readiness','prior_generalization_acceptance','starting_checkpoint'):check(p[key])
archive=pathlib.Path('/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1')/'code-config-data-v1.tar.gz'
assert archive.is_file() and not archive.is_symlink() and sha(archive)==archive_digest
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json')
assert launch['command']==ex['command']==['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/pilot_driver.py', '--protocol', '/home/ubuntu/model-mesh-20260926/natural-pure-kl-duration-v1/code-v1/protocol-gh200-v1.json', '--protocol-sha256', '71ae138b24d71388f4f65d66833288cbdb56494e1e12f5355698253ed8333618']
result=obj(run/'result.json');work=obj(run/'WORK-COMPLETE.json');run_record=obj(run/'RUN.json')
expected={'schema':'natural-pure-kl-duration-result/v1','training_captures_reused':2048,
 'dev_captures':64,'updates_per_arm':8192,'training_epochs':4,'training_arms':1,'dev_cases_per_candidate':64,
 'evaluation_rows':128,'evaluation_candidates':2,'protocol_sha256':digest,'training_only':False,
 'winner_selected':False,'generalization_only':True,'qualification_allowed':False,
 'quality_certified':False,'route_qualified':False,'promotion_allowed':False}
assert result==expected and work['result_sha256']==sha(run/'result.json')
assert work['protocol_sha256']==run_record['protocol_sha256']==launch['protocol_sha256']==ex['protocol_sha256']==digest
assert work['pid']==run_record['pid']==launch['pid']==ex['pid'] and launch['monitor_pid']==ex['monitor_pid']
assert launch['started_unix']<=run_record['unix']<=work['unix']<=ex['finished_unix']
assert ex['returncode']==0 and ex['error'] is None and ex['timed_out'] is False and ex['driver_running'] is False
assert ex['quality_certified'] is False and work['generalization_only'] is True
for key in ('training_only','qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):assert work[key] is False
for failure in ('FAILED.json','failure-final-cleanup.json','recipient/stage-error.json','source/stage-error.json'):
 assert not (run/failure).exists(),failure
payload=obj(pathlib.Path(p['data']['path']));train_ids=payload['training_ids'];dev_ids=payload['validation_ids']
assert len(train_ids)==2048 and len(dev_ids)==64 and len(set(train_ids+dev_ids))==2112
old=obj(pathlib.Path(p['training_capture_index']['path']));assert set(old)==set(train_ids)
new=obj(run/'source/captures.json');assert set(new)==set(dev_ids) and not set(old)&set(new)
old_files={case_id:check(old[case_id]['file']) for case_id in train_ids}
new_files={case_id:check(new[case_id]['file']) for case_id in dev_ids}
all_files={**old_files,**new_files}
before=obj(run/'source-files-before.json');after=obj(run/'recipient/source-files-after.json')
assert before=={'case_ids':train_ids,'files':old_files,'source_files_unchanged':True}
all_ids=[case['id'] for case in payload['cases']]
assert after=={'case_ids':all_ids,'files':{case_id:all_files[case_id] for case_id in all_ids},'source_files_unchanged':True}
assert obj(run/'source/cleanup.json')==strict and obj(run/'source/parameter-before.json')==obj(run/'source/parameter-after.json')
recipient=run/'recipient';training=recipient/'training/pure_kl'
assert obj(training/'cleanup.json')==strict and obj(recipient/'cleanup.json')==strict
assert obj(training/'model-before.json')==obj(training/'model-after.json')
assert obj(recipient/'parameter-before.json')==obj(recipient/'parameter-after.json')
start=check(p['starting_checkpoint']);endpoint=obj(training/'endpoint-08192.json');check(endpoint,training/'endpoint-08192.pt')
assert [path.name for path in training.glob('*.pt')]==['endpoint-08192.pt']
assert obj(training/'step-00000.json')==p['starting_checkpoint']
complete=obj(training/'ARM-COMPLETE.json');summary=obj(training/'training-summary.json')
assert complete['checkpoint']==summary['checkpoint']==endpoint and complete['updates']==summary['updates']==8192
assert complete['optimizer_deallocated'] is True and complete['epochs']==4 and summary['continuation_epochs']==4
assert complete['early_stopping_used'] is False and complete['winner_selected'] is False
assert summary['early_stopping_used'] is False and summary['winner_selected'] is False
before_adapter=obj(training/'adapter-before.json');after_adapter=obj(training/'adapter-after.json')
assert before_adapter['manifest_sha256']!=after_adapter['manifest_sha256'] and before_adapter['finite'] is True and after_adapter['finite'] is True
barrier=obj(recipient/'ENDPOINT-FROZEN.json')
assert barrier['starting_checkpoint']==p['starting_checkpoint'] and barrier['endpoints']=={'pure_kl':endpoint}
assert barrier['dev_evaluation_observed'] is False and barrier['quality_certified'] is False
recipient_result=obj(recipient/'result.json')
assert recipient_result['generalization_only'] is True
for key in ('training_only','qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'):assert recipient_result[key] is False
assert recipient_result['training_endpoints']=={'pure_kl':endpoint} and recipient_result['evaluation_rows']==128
assert recipient_result['source_files_after']=={'rows':2112,'sha256':sha(recipient/'source-files-after.json'),'bytes':(recipient/'source-files-after.json').stat().st_size}
checks={'starting_checkpoint':p['starting_checkpoint'],'duration_endpoint':endpoint}
for candidate,checkpoint in checks.items():
 evaluation=recipient/'evaluation'/candidate;rows=lines(evaluation/'measurements.jsonl');assert len(rows)==64
 assert array(evaluation/'adapter-before.json')==array(evaluation/'adapter-after.json')
 assert all(row['candidate']==candidate and row['checkpoint_sha256']==checkpoint['sha256'] and type(row['optimizer_updates']) is int and row['optimizer_updates']==0 and row['promotion_allowed'] is False for row in rows)
 receipt=recipient_result['results'][candidate];assert receipt['rows']==64 and receipt['checkpoint']==checkpoint
 check(receipt['measurements'],evaluation/'measurements.jsonl')
progress=lines(run/'resource-observations.jsonl');evaluation_progress=[row for row in progress if row['progress']['stage']=='evaluation']
assert len(evaluation_progress)==128 and all(row['unix']>=barrier['unix'] for row in evaluation_progress)
owned={key:{'pid':launch[key],'absent':not pathlib.Path('/proc/'+str(launch[key])).exists()} for key in ('pid','monitor_pid')}
assert all(row['absent'] for row in owned.values())
lock=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(lock.fileno());assert (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
protected=p['cuda']['protected_pid'];gpu_pids={int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
assert protected==25085 and pathlib.Path('/proc/'+str(protected)).exists() and protected in gpu_pids
print(json.dumps({'unix':time.time(),'protocol_sha256':digest,'archive_sha256':archive_digest,
 'exit':ex,'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},
 'physical_source_files':{'reused_train':len(old_files),'new_dev':len(new_files),'all_after':len(all_files)},
 'starting_checkpoint':start,'endpoint':endpoint,'strict_zero_cleanups':['source','training/pure_kl','recipient'],
 'frozen_manifests':['source','training_model','recipient','evaluation_start','evaluation_endpoint'],
 'endpoint_frozen_before_evaluation':True,'evaluation_rows':128,'protected_service_present_on_gpu':True,
 'gpu_processes':processes,'result_sha256':sha(run/'result.json'),'quality_certified':False,
 'qualification_allowed':False,'promotion_allowed':False},sort_keys=True))
