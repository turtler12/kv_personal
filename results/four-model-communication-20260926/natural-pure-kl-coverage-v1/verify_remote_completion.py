"""Verify physical and lifecycle closure for the GH200 generalization run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE = "ubuntu@192.222.58.253"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2")
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PROTOCOL_SHA = '32f8cdc3ef3f35867e98c0d1e60ae4cec005beeb5410ac676371b8ed03a6f491'
ARCHIVE_SHA = '31fa1bb7c1fdee37bfe13d54c14a24a7938bd879e46895273dd8a6a8a5090872'
STRICT_ZERO = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_terminal_records(
    result: dict[str, Any],
    work: dict[str, Any],
    run_record: dict[str, Any],
    launch: dict[str, Any],
    exit_record: dict[str, Any],
    *,
    protocol_sha256: str,
    result_sha256: str,
) -> None:
    expected = {
        "schema": "natural-pure-kl-coverage-result/v1",
        "training_captures_reused": 2048,
        "training_captures_new": 6144,
        "source_captures_new": 6208,
        "source_captures_total": 8256,
        "inherited_updates": 2048,
        "lineage_total_updates": 10240,
        "dev_captures": 64,
        "updates_per_arm": 8192,
        "training_arms": 1,
        "dev_cases_per_candidate": 64,
        "evaluation_rows": 192,
        "evaluation_candidates": 3,
        "protocol_sha256": protocol_sha256,
        "training_only": False,
        "winner_selected": False,
        "generalization_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    false_fields = (
        "training_only",
        "qualification_allowed",
        "winner_selected",
        "quality_certified",
        "route_qualified",
        "promotion_allowed",
    )
    if (
        result != expected
        or work.get("result_sha256") != result_sha256
        or work.get("protocol_sha256") != protocol_sha256
        or work.get("generalization_only") is not True
        or any(work.get(key) is not False for key in false_fields)
        or run_record.get("protocol_sha256") != protocol_sha256
        or work.get("pid") != run_record.get("pid")
        or launch.get("pid") != run_record.get("pid")
        or launch.get("protocol_sha256") != protocol_sha256
        or exit_record.get("protocol_sha256") != protocol_sha256
        or exit_record.get("pid") != launch.get("pid")
        or exit_record.get("monitor_pid") != launch.get("monitor_pid")
        or exit_record.get("returncode") != 0
        or exit_record.get("error") is not None
        or exit_record.get("timed_out") is not False
        or exit_record.get("driver_running") is not False
        or exit_record.get("quality_certified") is not False
    ):
        raise ValueError("terminal result or lifecycle envelope changed")


def _remote_code(protocol: dict[str, Any], expected_command: list[str]) -> str:
    code = r"""import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(__PROTOCOL__);digest=__PROTOCOL_SHA__;archive_digest=__ARCHIVE_SHA__
root=pathlib.Path(p['output_root']);run=root/'run-v1';strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
def obj(path):
 assert path.is_file() and not path.is_symlink(),str(path);value=json.loads(path.read_text());assert isinstance(value,dict);return value
def array(path):
 assert path.is_file() and not path.is_symlink(),str(path);value=json.loads(path.read_text());assert isinstance(value,list) and len(value)==2
 assert all(isinstance(row,dict) and row.get('finite') is True for row in value);return value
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
flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
for key in ('manifest','data','plan','training_capture_index','scale_independent_acceptance',
            'prior_duration_acceptance','reuse_inventory','plan_data_readiness','starting_checkpoint','duration_checkpoint','prior_generalization_acceptance','duration_adapter_manifest','duration_prefix_reference'):check(p[key])
readiness=obj(pathlib.Path(p['plan_data_readiness']['path']))
assert readiness['schema']=='natural-pure-kl-coverage-plan-data-readiness/v1'
assert readiness['verdict']=='APPROVE_PROSPECTIVE_PLAN_AND_DATA' and readiness['launch_approved'] is False
assert all(readiness.get(key) is False for key in flags)
archive=pathlib.Path(__REMOTE_ROOT__)/'code-config-data-v1.tar.gz'
assert archive.is_file() and not archive.is_symlink() and sha(archive)==archive_digest
launch=obj(root/'run-v1.launch.json');ex=obj(root/'run-v1.exit.json')
assert launch['command']==ex['command']==__EXPECTED_COMMAND__
result=obj(run/'result.json');work=obj(run/'WORK-COMPLETE.json');run_record=obj(run/'RUN.json')
expected={'schema':'natural-pure-kl-coverage-result/v1','training_captures_reused':2048,'training_captures_new':6144,'source_captures_new':6208,'source_captures_total':8256,'inherited_updates':2048,'lineage_total_updates':10240,
 'dev_captures':64,'updates_per_arm':8192,'training_arms':1,'dev_cases_per_candidate':64,
 'evaluation_rows':192,'evaluation_candidates':3,'protocol_sha256':digest,'training_only':False,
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
assert len(train_ids)==8192 and len(dev_ids)==64 and len(set(train_ids+dev_ids))==8256
old=obj(pathlib.Path(p['training_capture_index']['path']));assert len(old)==2048 and set(old)<=set(train_ids)
reused_ids=payload['capture_reuse_ids'];assert len(reused_ids)==2048 and set(reused_ids)==set(old)
new_ids=[case['id'] for case in payload['cases'] if case['id'] not in old]
new=obj(run/'source/captures.json');assert len(new)==6208 and set(new)==set(new_ids) and not set(old)&set(new)
old_files={case_id:check(old[case_id]['file']) for case_id in reused_ids}
new_files={case_id:check(new[case_id]['file']) for case_id in new_ids}
all_files={**old_files,**new_files}
before=obj(run/'source-files-before.json');after=obj(run/'recipient/source-files-after.json')
assert before=={'case_ids':reused_ids,'files':old_files,'source_files_unchanged':True}
all_ids=[case['id'] for case in payload['cases']]
assert after=={'case_ids':all_ids,'files':{case_id:all_files[case_id] for case_id in all_ids},'source_files_unchanged':True}
assert obj(run/'source/cleanup.json')==strict and obj(run/'source/parameter-before.json')==obj(run/'source/parameter-after.json')
recipient=run/'recipient';training=recipient/'training/pure_kl'
assert obj(training/'cleanup.json')==strict and obj(recipient/'cleanup.json')==strict
assert obj(training/'model-before.json')==obj(training/'model-after.json')
assert obj(recipient/'parameter-before.json')==obj(recipient/'parameter-after.json')
start=check(p['starting_checkpoint']);endpoint=obj(training/'endpoint-08192.json');check(endpoint,training/'endpoint-08192.pt')
assert [path.name for path in training.glob('*.pt')]==['endpoint-08192.pt']
assert obj(training/'starting-checkpoint.json')==p['starting_checkpoint']
complete=obj(training/'ARM-COMPLETE.json');summary=obj(training/'training-summary.json')
assert complete['checkpoint']==summary['checkpoint']==endpoint and complete['updates']==summary['updates']==8192
assert complete['arm']=='pure_kl' and complete['optimizer_deallocated'] is True and complete['inherited_updates']==2048 and complete['lineage_total_updates']==10240
assert all(complete.get(key) is False for key in flags) and all(summary.get(key) is False for key in flags)
assert summary['continuation_epochs']==1 and summary['starting_epoch']==0 and summary['cumulative_epochs']==1
assert summary['starting_cumulative_step']==2048 and summary['cumulative_endpoint_step']==10240
assert summary['cases_per_epoch']==summary['unique_cases']==8192 and summary['quality_certified'] is False and summary['promotion_allowed'] is False
before_adapter=obj(training/'adapter-before.json');after_adapter=obj(training/'adapter-after.json')
assert before_adapter['manifest_sha256']!=after_adapter['manifest_sha256'] and before_adapter['finite'] is True and after_adapter['finite'] is True
barrier=obj(recipient/'ENDPOINT-FROZEN.json')
assert barrier['starting_checkpoint']==p['starting_checkpoint'] and barrier['endpoints']=={'pure_kl':endpoint}
assert barrier['duration_checkpoint']==p['duration_checkpoint'] and barrier['duration_adapter_manifest']==p['duration_adapter_manifest']
assert barrier['candidates']=={'starting_checkpoint':p['starting_checkpoint'],'duration_endpoint':p['duration_checkpoint'],'coverage_endpoint':endpoint}
assert barrier['dev_evaluation_observed'] is False and all(barrier.get(key) is False for key in flags)
recipient_result=obj(recipient/'result.json')
assert recipient_result['training_endpoints']=={'pure_kl':endpoint} and recipient_result['evaluation_rows']==192 and recipient_result['inherited_updates']==2048 and recipient_result['lineage_total_updates']==10240
assert recipient_result['models_frozen'] is True and recipient_result['source_files_unchanged'] is True
assert recipient_result['generalization_only'] is True and all(recipient_result[key] is False for key in ('training_only','qualification_allowed','winner_selected','quality_certified','route_qualified','promotion_allowed'))
assert recipient_result['source_files_after']=={'rows':8256,'sha256':sha(recipient/'source-files-after.json'),'bytes':(recipient/'source-files-after.json').stat().st_size}
duration=check(p['duration_checkpoint'])
checks={'starting_checkpoint':p['starting_checkpoint'],'duration_endpoint':duration,'coverage_endpoint':endpoint}
for candidate,checkpoint in checks.items():
 evaluation=recipient/'evaluation'/candidate;rows=lines(evaluation/'measurements.jsonl');assert len(rows)==64
 assert array(evaluation/'adapter-before.json')==array(evaluation/'adapter-after.json')
 assert all(row['candidate']==candidate and row['checkpoint_sha256']==checkpoint['sha256'] and type(row['optimizer_updates']) is int and row['optimizer_updates']==0 and all(row.get(key) is False for key in flags) for row in rows)
 receipt=recipient_result['results'][candidate];assert receipt['rows']==64 and receipt['checkpoint']==checkpoint
 check(receipt['measurements'],evaluation/'measurements.jsonl')
progress=lines(run/'resource-observations.jsonl');source_progress=[row for row in progress if row['progress']['stage']=='source_capture'];training_progress=[row for row in progress if row['progress']['stage']=='training'];evaluation_progress=[row for row in progress if row['progress']['stage']=='evaluation']
assert len(source_progress)==6208 and [row['progress']['completed'] for row in source_progress]==list(range(1,6209))
assert len(training_progress)==8192 and [row['progress']['completed'] for row in training_progress]==list(range(1,8193))
assert all(row['progress']['arm']=='pure_kl' and isinstance(row['progress'].get('post_update_memory_barrier'),dict) for row in training_progress)
assert len(evaluation_progress)==192 and all(row['unix']>=barrier['unix'] and isinstance(row['progress'].get('post_case_memory_barrier'),dict) for row in evaluation_progress)
owned={key:{'pid':launch[key],'absent':not pathlib.Path('/proc/'+str(launch[key])).exists()} for key in ('pid','monitor_pid')}
assert all(row['absent'] for row in owned.values())
lock=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(lock.fileno());assert p['lock']['inode']==19190451 and (st.st_dev,st.st_ino)==(p['lock']['device'],p['lock']['inode'])
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
protected=p['cuda']['protected_pid'];gpu_pids={int(line.split(',')[0]) for line in processes.splitlines() if line.strip()}
assert protected==25085 and pathlib.Path('/proc/'+str(protected)).exists() and gpu_pids == {protected}
print(json.dumps({'unix':time.time(),'protocol_sha256':digest,'archive_sha256':archive_digest,
 'exit':ex,'owned_processes':owned,'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},
 'physical_source_files':{'reused_train':len(old_files),'new_train_and_dev':len(new_files),'all_after':len(all_files)},
 'starting_checkpoint':start,'duration_checkpoint':duration,'endpoint':endpoint,'strict_zero_cleanups':['source','training/pure_kl','recipient'],
 'frozen_manifests':['source','training_model','recipient','evaluation_start','evaluation_endpoint'],
 'endpoint_frozen_before_evaluation':True,'evaluation_rows':192,'protected_service_present_on_gpu':True,
 'gpu_processes':processes,'result_sha256':sha(run/'result.json'),'quality_certified':False,
 'qualification_allowed':False,'promotion_allowed':False},sort_keys=True))
"""
    replacements = {
        "__PROTOCOL__": repr(json.dumps(protocol, sort_keys=True)),
        "__PROTOCOL_SHA__": repr(PROTOCOL_SHA),
        "__ARCHIVE_SHA__": repr(ARCHIVE_SHA),
        "__REMOTE_ROOT__": repr(str(REMOTE_ROOT)),
        "__EXPECTED_COMMAND__": repr(expected_command),
    }
    for key, value in replacements.items():
        code = code.replace(key, value)
    return code


def main() -> None:
    protocol_path = ROOT / "protocol-gh200-v1.json"
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    if PROTOCOL_SHA == "NOT_FROZEN" or ARCHIVE_SHA == "NOT_FROZEN":
        raise ValueError("completion verifier pins are not frozen")
    if sha(protocol_path) != PROTOCOL_SHA or sha(archive_path) != ARCHIVE_SHA:
        raise ValueError("final protocol or archive changed")
    protocol = json.loads(protocol_path.read_text())
    expected_command = [
        PYTHON,
        "-u",
        protocol["code"]["driver"]["path"],
        "--protocol",
        str(Path(protocol["code"]["driver"]["path"]).parent / "protocol-gh200-v1.json"),
        "--protocol-sha256",
        PROTOCOL_SHA,
    ]
    result = subprocess.run(
        [
            "ssh",
            *OPTS,
            REMOTE,
            "python3 -c " + shlex.quote(_remote_code(protocol, expected_command)),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    observed = json.loads(result.stdout)
    with (ROOT / "completion-observations-v1.json").open("x") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(observed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
