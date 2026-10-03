"""Verify physical and lifecycle closure for GH200 layer-audit attempt-v2."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))

import operate as original_operator  # noqa: E402

import operate_retry as retry_operator  # noqa: E402


REMOTE_PARENT = original_operator.REMOTE_ROOT / "attempt-v2" / "gh200"
REMOTE_RUN = REMOTE_PARENT / "run-v1"


REMOTE_VERIFY = r'''
import fcntl,hashlib,json,os,pathlib,subprocess,sys,time
parent=pathlib.Path(sys.argv[1]);run=parent/'run-v1';protocol_path=pathlib.Path(sys.argv[2]);wanted=sys.argv[3]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def obj(path):
 if not path.is_file() or path.is_symlink(): raise RuntimeError('missing regular file: '+str(path))
 value=json.loads(path.read_text())
 if not isinstance(value,dict): raise RuntimeError('expected object: '+str(path))
 return value
def check(record,path=None):
 if set(record)!={'path','bytes','sha256'}: raise RuntimeError('binding keys changed')
 actual=pathlib.Path(record['path']) if path is None else path
 if record['path']!=str(actual) or not actual.is_file() or actual.is_symlink(): raise RuntimeError('binding path changed: '+str(actual))
 if actual.stat().st_size!=record['bytes'] or sha(actual)!=record['sha256']: raise RuntimeError('physical binding changed: '+str(actual))
 return record
if sha(protocol_path)!=wanted: raise RuntimeError('retry protocol hash changed')
p=obj(protocol_path);payload=obj(pathlib.Path(p['data']['path']));edge=payload['edges'][p['edge']]
if len(edge['cases'])!=128 or len({c['case_id'] for c in edge['cases']})!=128: raise RuntimeError('case inventory changed')
dispatch=obj(parent/'dispatch.json');monitor=obj(parent/'monitor-launch.json');launch=obj(parent/'launch.json');exit_record=obj(parent/'exit.json')
if dispatch['protocol_sha256']!=wanted or launch['pid']!=exit_record['pid'] or monitor['monitor_pid']!=launch['monitor_pid']: raise RuntimeError('lifecycle identity changed')
if exit_record['returncode']!=0 or exit_record['timed_out'] is not False or exit_record['signals_received']!=[]: raise RuntimeError('non-success terminal exit')
if any((run/name).exists() for name in ('FAILED.json','primary-error.json','cleanup-error.json')): raise RuntimeError('failure record coexists')
done=obj(run/'DONE.json');result=obj(run/'result.json');frozen=obj(run/'FROZEN-MAPPINGS.json')
if done['result_sha256']!=sha(run/'result.json') or done['result_sha256']!='cde5542838d1c0b7a0482fe459d2519f8830dfabfcc6f1fc4bb4f78ac945e82f': raise RuntimeError('result binding changed')
flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
if any(done.get(k) is not False or result.get(k) is not False or frozen.get(k) is not False for k in flags): raise RuntimeError('nonqualification flags changed')
if result['frozen_mappings_sha256']!=sha(run/'FROZEN-MAPPINGS.json') or result['primary']!='primary_monotone': raise RuntimeError('frozen mapping binding changed')
before=obj(run/'model-before.json');after=obj(run/'model-after.json')
if before!=after or before.get('finite') is not True: raise RuntimeError('model manifest changed')
strict={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}
if obj(run/'cleanup.json')!=strict or obj(run/'recipient-release.json')!=strict: raise RuntimeError('strict-zero cleanup changed')
source_files={};sample_files={};case_metadata={}
expected_ids=[]
for case in edge['cases']:
 case_id=case['case_id'];expected_ids.append(case_id);row=obj(run/(case_id+'.json'))
 if row['case_id']!=case_id or row['article_sha256']!=case['article_sha256'] or row['audit_split']!=case['audit_split']: raise RuntimeError('case metadata identity changed')
 if row['source_file']!=case['capture']['file']: raise RuntimeError('source binding differs from frozen data')
 check(row['source_file']);check(row['samples'])
 sample_path=pathlib.Path(row['samples']['path'])
 if sample_path.parent!=run/'samples' or sample_path.name!=case_id+'.pt': raise RuntimeError('sample path changed')
 source_files[case_id]=row['source_file'];sample_files[case_id]=row['samples'];case_metadata[case_id]={'bytes':(run/(case_id+'.json')).stat().st_size,'sha256':sha(run/(case_id+'.json'))}
if {x.name for x in (run/'samples').glob('*.pt')}!={x+'.pt' for x in expected_ids}: raise RuntimeError('sample file inventory changed')
if {x.name for x in run.glob('wikitext-*.json')}!={x+'.json' for x in expected_ids}: raise RuntimeError('case metadata inventory changed')
owned={'pid':{'pid':launch['pid'],'absent':not pathlib.Path('/proc/'+str(launch['pid'])).exists()},'monitor_pid':{'pid':launch['monitor_pid'],'absent':not pathlib.Path('/proc/'+str(launch['monitor_pid'])).exists()}}
if not all(x['absent'] for x in owned.values()): raise RuntimeError('owned process remains')
lock=pathlib.Path(p['lock']['path']).open('r+');st=os.fstat(lock.fileno())
if (st.st_dev,st.st_ino)!=(p['lock']['device'],p['lock']['inode']): raise RuntimeError('lock identity changed')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
owners=[]
for line in apps.splitlines():
 if line.strip():
  pid,used=[x.strip() for x in line.split(',')];owners.append({'pid':int(pid),'used_mib':int(used)})
if {x['pid'] for x in owners}!={p['protected_pid']} or not pathlib.Path('/proc/'+str(p['protected_pid'])).exists(): raise RuntimeError('GPU owner set changed')
print(json.dumps({'schema':'layer-audit-gh200-attempt-v2-completion/v1','unix':time.time(),'protocol_sha256':wanted,
 'result_sha256':done['result_sha256'],'frozen_mappings_sha256':result['frozen_mappings_sha256'],'edge':result['edge'],'primary':result['primary'],
 'physical_files':{'source_captures':len(source_files),'sample_tensors':len(sample_files),'case_metadata':len(case_metadata)},
 'source_files':source_files,'sample_files':sample_files,'case_metadata':case_metadata,'model_manifest_sha256':before['manifest_sha256'],
 'model_manifest_unchanged':True,'strict_zero_cleanup':True,'owned_processes':owned,
 'persistent_lock':{'device':st.st_dev,'inode':st.st_ino,'free':True,'unlinked':False},'gpu_owners':owners,
 'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False},sort_keys=True))
'''


def verify() -> dict[str, Any]:
    closure = retry_operator.local_closure()
    original_operator._verify_remote("gh200", closure["manifest_sha256"])
    retry_operator._verify_retry(closure)
    observed = retry_operator.remote_python(
        REMOTE_VERIFY,
        [
            str(REMOTE_PARENT),
            str(retry_operator.REMOTE_PROTOCOL),
            closure["protocol_sha256"],
        ],
        timeout=1800,
    )
    output = HERE / "completion-observations-v1.json"
    with output.open("x") as stream:
        json.dump(observed, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return observed


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
