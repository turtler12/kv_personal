"""Collect evaluation metadata and physically close exactly 64 new native tensors.

The remote checker validates all metadata before it hashes any new tensor. Historical
source-cache and checkpoint tensors are stat-only and never transported.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
ROOT = HERE / "evaluation-v1"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
LABELS = ("current_endpoint", "extended_endpoint")
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_dev_contract(data: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
    cases = data.get("validation_cases")
    ids = data.get("validation_ids")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if (
        not isinstance(cases, list)
        or not isinstance(ids, list)
        or not isinstance(donors, dict)
        or not isinstance(evidence, list)
        or len(cases) != 64
        or ids != [case.get("id") for case in cases]
        or len(set(ids)) != 64
        or set(donors) != set(ids)
        or set(donors.values()) != set(ids)
        or [row.get("case_id") for row in evidence] != ids
    ):
        raise ValueError("frozen DEV order or wrong-source inventory changed")
    indexed = {str(case["id"]): case for case in cases}
    for row in evidence:
        case_id = str(row["case_id"])
        donor_id = donors[case_id]
        case = indexed[case_id]
        donor = indexed.get(donor_id)
        if (
            donor is None
            or donor_id == case_id
            or row.get("donor_case_id") != donor_id
            or row.get("method") != "cyclic_next_within_bucket"
            or row.get("prefix_bucket") != case.get("prefix_bucket")
            or donor.get("prefix_bucket") != case.get("prefix_bucket")
            or row.get("case_article_sha256") != case.get("article_sha256")
            or row.get("donor_article_sha256") != donor.get("article_sha256")
            or case.get("article_sha256") == donor.get("article_sha256")
        ):
            raise ValueError("frozen wrong-source semantics changed")
    return cases, {str(key): str(value) for key, value in donors.items()}


def validate_measurement_row(
    row: Mapping[str, Any], case: Mapping[str, Any], donor_id: str
) -> None:
    import math

    if set(row) != {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}:
        raise ValueError("measurement row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("measurement flags changed")
    if (
        row.get("case_id") != case.get("id")
        or row.get("article_sha256") != case.get("article_sha256")
        or row.get("bucket") != case.get("prefix_bucket")
        or set(row.get("arms", {})) != ARMS
    ):
        raise ValueError("measurement identity changed")
    parity = row.get("parity", {})
    if (
        set(parity) != {"passed", "kl", "nll_delta", "argmax_matches"}
        or parity.get("passed") is not True
        or any(
            isinstance(parity.get(key), bool)
            or not isinstance(parity.get(key), (int, float))
            or not math.isfinite(parity[key])
            for key in ("kl", "nll_delta")
        )
        or abs(parity["kl"]) > 1e-5
        or abs(parity["nll_delta"]) > 1e-4
        or type(parity.get("argmax_matches")) is not int
        or parity["argmax_matches"] != 64
    ):
        raise ValueError("measurement parity changed")
    for name, arm in row["arms"].items():
        if set(arm) != {"kl", "nll_delta", "evidence"}:
            raise ValueError("measurement arm fields changed")
        if any(
            isinstance(arm.get(key), bool)
            or not isinstance(arm.get(key), (int, float))
            or not math.isfinite(arm[key])
            for key in ("kl", "nll_delta")
        ) or arm["kl"] < -1e-5:
            raise ValueError("measurement score changed")
        proof = arm["evidence"].get("suffix_proof")
        trace = arm["evidence"].get("suffix_trace")
        if (
            not isinstance(proof, Mapping)
            or proof.get("execution_kind") != "cached_suffix"
            or proof.get("scored_tokens") != 64
            or not isinstance(trace, list)
            or len(trace) != 1
            or trace[0].get("cache_present") is not True
            or trace[0].get("prefix_tokens_forwarded") != 0
        ):
            raise ValueError("cached-suffix proof changed")
        evidence = arm["evidence"]
        if name == "native_cached":
            prefix_trace = evidence.get("prefix_trace")
            if (
                not isinstance(evidence.get("frozen_native_reference"), Mapping)
                or not isinstance(prefix_trace, list)
                or len(prefix_trace) != 1
                or prefix_trace[0].get("purpose") != "native_prefix"
                or prefix_trace[0].get("cache_present") is not False
                or prefix_trace[0].get("used_native_prefix") is not True
            ):
                raise ValueError("native reference proof changed")
        elif name == "mapped_correct_source":
            control = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != case["id"]
                or control.get("control") != "correct_source"
                or control.get("source_case_id") != case["id"]
                or control.get("recipient_case_id") != case["id"]
            ):
                raise ValueError("correct source changed")
        elif name == "physical_source_zero":
            zero = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != case["id"]
                or zero.get("control") != "physical_pre_adapter_source_zero"
                or zero.get("source_case_id") != case["id"]
                or zero.get("recipient_case_id") != case["id"]
                or zero.get("nonzero_values") != 0
                or zero.get("applied_before_adapter") is not True
            ):
                raise ValueError("physical pre-adapter source-zero proof changed")
        elif name == "within_bucket_wrong_source":
            control = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != donor_id
                or control.get("control") != "mismatched_shuffled_source"
                or control.get("wrong_source_case_id") != donor_id
                or control.get("recipient_case_id") != case["id"]
            ):
                raise ValueError("wrong source changed")
        elif name == "seeded_untrained":
            control = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != case["id"]
                or control.get("control") != "correct_source"
                or control.get("source_case_id") != case["id"]
                or control.get("recipient_case_id") != case["id"]
            ):
                raise ValueError("seeded source changed")


def validate_native_inventory(attempt: Path, declared: list[Path]) -> None:
    """Reject an extra/omitted/symlinked .pt before any tensor hashing."""
    declared_resolved: set[Path] = set()
    native_root = (attempt / "run-v1/native").resolve()
    for path in declared:
        if path.is_symlink() or not path.is_file():
            raise ValueError("declared native tensor is not a regular file")
        resolved = path.resolve()
        if not resolved.is_relative_to(native_root):
            raise ValueError("native tensor escaped native subtree")
        declared_resolved.add(resolved)
    observed: set[Path] = set()
    for path in attempt.rglob("*.pt"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("symlink or nonregular tensor in attempt")
        observed.add(path.resolve())
    if len(declared_resolved) != 64 or observed != declared_resolved:
        raise ValueError("physical .pt inventory differs from exactly 64 declared natives")


# This checker is sent to the already-authorized H100. It deliberately performs
# metadata, lifecycle, stat-identity, and exact .pt inventory checks before sha256.
REMOTE_CHECK = r'''
import fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('current_endpoint','extended_endpoint');ARMS={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
def timeout(_s,_f):raise TimeoutError('evaluation physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def bind(path):return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular metadata: '+str(path))
 value=json.loads(path.read_bytes())
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def same(value,path):return value.get('bytes')==path.stat().st_size and value.get('sha256')==sha(path)
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
def verify_metadata_bindings(value):
 if isinstance(value,dict):
  if set(value)=={'path','bytes','sha256'}:
   path=pathlib.Path(value['path'])
   if path.suffix!='.pt' and (path.is_symlink() or not path.is_file() or not same(value,path)):raise RuntimeError('bound prerequisite changed: '+str(path))
  else:
   for nested in value.values():verify_metadata_bindings(nested)
 elif isinstance(value,list):
  for nested in value:verify_metadata_bindings(nested)
verify_metadata_bindings(config)
TOP={'schema','worker_id','seed','helpers','data','data_readiness','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_acceptance','training_result','training_physical_closure','fit_acceptance','fit_result','fit_physical_closure','current_endpoint_checkpoint','current_endpoint_metadata','initialization_report','extended_endpoint_checkpoint','extended_endpoint_metadata','seeded_untrained_checkpoint','seeded_untrained_metadata','seeded_control_proof','baseline_training_acceptance','baseline_training_result','baseline_training_physical_closure','baseline_evaluation_acceptance','baseline_evaluation_physical_closure','endpoint_frozen','accepted_target_model_manifest','checkpoint_stat_identities','wrong_source_plan','manifest','plan','plan_approval','comparator','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','parity','tensor_budget','flags'}
if set(config)!=TOP or config.get('schema')!='olmo-granite-coverage-extension-evaluation-config/v1' or config.get('worker_id')!='h100' or config.get('seed')!=2026100222 or config.get('timeout_seconds')!=1800 or config.get('inner_timeout_seconds')!=1680 or config.get('flags')!=FLAGS:raise RuntimeError('config changed')
if config.get('comparator',{}).get('sha256')!=installed.get('compare_extension.py') or pathlib.Path(config['comparator']['path']).name!='compare_extension.py':raise RuntimeError('frozen comparator binding changed')
if config.get('output_root')!=str(attempt) or config.get('tensor_budget')!={'native_reference_bytes_maximum':1<<30,'disk_reserve_bytes':30<<30}:raise RuntimeError('evaluation bounds changed')
data=read(pathlib.Path(config['data']['path']));cases=data.get('validation_cases');ids=data.get('validation_ids');donors=data.get('wrong_source_ids');wrong=data.get('wrong_source_evidence')
if not isinstance(cases,list) or len(cases)!=64 or ids!=[x.get('id') for x in cases] or len(set(ids))!=64 or set(donors)!=set(ids) or set(donors.values())!=set(ids) or [x.get('case_id') for x in wrong]!=ids:raise RuntimeError('DEV contract changed')
indexed={x['id']:x for x in cases}
for row in wrong:
 cid=row['case_id'];did=donors[cid];case=indexed[cid];donor=indexed.get(did)
 if donor is None or did==cid or row.get('donor_case_id')!=did or row.get('method')!='cyclic_next_within_bucket' or donor.get('prefix_bucket')!=case.get('prefix_bucket') or row.get('prefix_bucket')!=case.get('prefix_bucket') or row.get('case_article_sha256')!=case.get('article_sha256') or row.get('donor_article_sha256')!=donor.get('article_sha256'):raise RuntimeError('wrong-source evidence changed')
training_accept=read(pathlib.Path(config['training_acceptance']['path']));training_result=read(pathlib.Path(config['training_result']['path']));training_physical=read(pathlib.Path(config['training_physical_closure']['path']));endpoint_frozen=read(pathlib.Path(config['endpoint_frozen']['path']))
for label,value in (('training acceptance',training_accept),('training result',training_result),('training physical',training_physical),('endpoint freeze',endpoint_frozen)):flags(value,label)
if training_accept.get('schema')!='olmo-granite-coverage-extension-training-independent-acceptance/v1' or training_accept.get('approved') is not True or training_accept.get('verdict')!='ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE' or training_result.get('schema')!='olmo-granite-coverage-extension-training-result/v1' or training_result.get('evaluation_performed') is not False or training_result.get('cumulative_updates')!=4096 or training_result.get('endpoint_frozen',{}).get('sha256')!=config['endpoint_frozen']['sha256'] or training_physical.get('schema')!='olmo-granite-coverage-extension-training-physical-closure/v1' or training_physical.get('verdict')!='PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE' or training_accept.get('result',{}).get('sha256')!=config['training_result']['sha256'] or training_accept.get('physical_closure',{}).get('sha256')!=config['training_physical_closure']['sha256'] or endpoint_frozen.get('schema')!='olmo-granite-coverage-extension-training-endpoint-frozen/v1' or endpoint_frozen.get('evaluation_observed') is not False or endpoint_frozen.get('cumulative_updates')!=4096:raise RuntimeError('extended endpoint not accepted before DEV execution')
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');end=read(attempt/'exit.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('result',result)):flags(row,label)
if dispatch.get('schema')!='olmo-granite-coverage-extension-evaluation-dispatch/v1' or monitor.get('schema')!='olmo-granite-coverage-extension-evaluation-monitor-launch/v1' or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==end.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==end.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=1800 or launch.get('cublas_workspace_config')!=':4096:8' or end.get('returncode')!=0 or end.get('timed_out') is not False or end.get('child_reaped') is not True or end.get('signals_received')!=[] or end.get('signals_sent')!=[] or work.get('schema')!='olmo-granite-coverage-extension-evaluation-work-complete/v1' or not same(work.get('result',{}),run/'result.json') or result.get('schema')!='olmo-granite-coverage-extension-evaluation-result/v1' or result.get('evaluation_rows')!=128 or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('strict_zero') is not True or set(result.get('evaluations',{}))!=set(LABELS):raise RuntimeError('execution lifecycle/result changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present')
refs=read(run/'native/references.json');flags(refs,'native manifest');records=refs.get('records')
if refs.get('schema')!='olmo-granite-coverage-extension-native-reference-manifest/v1' or not isinstance(records,list) or len(records)!=64 or refs.get('files')!=64 or [x.get('case_id') for x in records]!=ids or refs.get('bytes')!=sum(x['file']['bytes'] for x in records):raise RuntimeError('native manifest changed')
for index,(row,case) in enumerate(zip(records,cases)):
 if set(row)!={'case_id','file','target_ids_sha256','trace','execution_proof','shape','dtype'} or row['file']['path']!=str(run/f'native/{index:02d}.pt') or row.get('target_ids_sha256')!=case['render_checks']['granite']['target_ids']['sha256'] or row.get('shape')!=[1,64,49159] or row.get('dtype')!='torch.float32':raise RuntimeError('native reference row changed')
 trace=row.get('trace');proof=row.get('execution_proof')
 if not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict) or proof.get('execution_kind')!='native_full' or trace[0].get('purpose')!='frozen_native_full' or trace[0].get('cache_present') is not False or trace[0].get('used_native_prefix') is not True:raise RuntimeError('native full-reference proof changed')
freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');flags(freeze,'native freeze')
if freeze.get('schema')!='olmo-granite-coverage-extension-native-references-frozen/v1' or freeze.get('cases')!=64 or freeze.get('candidate_evaluation_observed') is not False or not same(freeze.get('manifest',{}),run/'native/references.json'):raise RuntimeError('native freeze changed')
for label in LABELS:
 evidence=result['evaluations'][label];path=run/f'evaluation/{label}-measurements.jsonl';rows=lines(path)
 if evidence.get('label')!=label or evidence.get('rows')!=64 or evidence.get('case_ids')!=ids or evidence.get('adapter_frozen') is not True or not same(evidence.get('measurements',{}),path) or [x.get('case_id') for x in rows]!=ids:raise RuntimeError(label+' evidence changed')
 before=read(run/f'evaluation/{label}-adapter-before.json');after=read(run/f'evaluation/{label}-adapter-after.json')
 if before!=after or not same(evidence.get('adapter_before',{}),run/f'evaluation/{label}-adapter-before.json') or not same(evidence.get('adapter_after',{}),run/f'evaluation/{label}-adapter-after.json'):raise RuntimeError(label+' adapter changed')
 for row,case in zip(rows,cases):
  flags(row,'measurement');parity=row.get('parity',{})
  if row.get('article_sha256')!=case.get('article_sha256') or row.get('bucket')!=case.get('prefix_bucket') or set(row.get('arms',{}))!=ARMS or parity.get('passed') is not True or abs(parity.get('kl',99))>1e-5 or abs(parity.get('nll_delta',99))>1e-4 or parity.get('argmax_matches')!=64:raise RuntimeError('measurement identity/parity changed')
  for name,arm in row['arms'].items():
   if not isinstance(arm.get('kl'),(int,float)) or not math.isfinite(arm['kl']) or arm['kl'] < -1e-5 or not isinstance(arm.get('nll_delta'),(int,float)) or not math.isfinite(arm['nll_delta']):raise RuntimeError('measurement score changed')
   ev=arm.get('evidence',{});proof=ev.get('suffix_proof',{});trace=ev.get('suffix_trace',[])
   if proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or len(trace)!=1 or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0:raise RuntimeError('source-only suffix proof changed')
   control=ev.get('control_proof',{});cid=row['case_id'];did=donors[cid]
   if name=='native_cached':
    prefix_trace=ev.get('prefix_trace',[])
    if not isinstance(ev.get('frozen_native_reference'),dict) or len(prefix_trace)!=1 or prefix_trace[0].get('purpose')!='native_prefix' or prefix_trace[0].get('cache_present') is not False or prefix_trace[0].get('used_native_prefix') is not True:raise RuntimeError('native cached proof changed')
   if name=='mapped_correct_source' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('correct source changed')
   if name=='physical_source_zero' and (ev.get('source_case_id')!=cid or control.get('control')!='physical_pre_adapter_source_zero' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid or control.get('nonzero_values')!=0 or control.get('applied_before_adapter') is not True):raise RuntimeError('physical source-zero changed')
   if name=='within_bucket_wrong_source' and (ev.get('source_case_id')!=did or control.get('control')!='mismatched_shuffled_source' or control.get('wrong_source_case_id')!=did or control.get('recipient_case_id')!=cid):raise RuntimeError('wrong source changed')
   if name=='seeded_untrained' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('seeded source changed')
seeded_before=read(run/'evaluation/seeded-untrained-before.json');seeded_after=read(run/'evaluation/seeded-untrained-after.json')
if seeded_before!=seeded_after or result.get('seeded_untrained_frozen') is not True:raise RuntimeError('seeded control changed')
model_before=read(run/'model-before.json');model_after=read(run/'model-after.json')
if model_before!=model_after or model_before!=read(pathlib.Path(config['accepted_target_model_manifest']['path'])):raise RuntimeError('recipient model changed')
cleanup=read(run/'cleanup.json')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict-zero cleanup changed')
source_manifest=read(pathlib.Path(config['source_manifest']['path']));source_by={x['case_id']:x for x in source_manifest.get('records',[])}
if len(source_by)!=2112 or any(cid not in source_by for cid in ids):raise RuntimeError('source capture manifest changed')
checkpoint=read(run/'checkpoint-identities.json');flags(checkpoint,'checkpoint identities');names={'current_endpoint_checkpoint','extended_endpoint_checkpoint','seeded_untrained_checkpoint'}
if checkpoint.get('schema')!='olmo-granite-coverage-extension-evaluation-checkpoint-identities/v1' or checkpoint.get('before')!=checkpoint.get('after') or checkpoint.get('unchanged') is not True or set(checkpoint.get('before',{}))!=names:raise RuntimeError('checkpoint identities changed')
checkpoint_anchor=read(pathlib.Path(config['checkpoint_stat_identities']['path']));anchor_rows=checkpoint_anchor.get('files')
if checkpoint_anchor.get('schema')!='olmo-granite-coverage-extension-evaluation-checkpoint-stat-anchors/v1' or checkpoint_anchor.get('training_physical_closure_sha256')!=config['training_physical_closure']['sha256'] or checkpoint_anchor.get('historical_files_hashed')!=0 or not isinstance(anchor_rows,list) or len(anchor_rows)!=3 or [row.get('path') for row in anchor_rows]!=[config[name]['path'] for name in ('current_endpoint_checkpoint','extended_endpoint_checkpoint','seeded_untrained_checkpoint')]:raise RuntimeError('checkpoint stat anchor changed')
anchor_by={row['path']:row for row in anchor_rows}
for name in names:
 if checkpoint['before'][name]!=anchor_by[config[name]['path']]:raise RuntimeError('checkpoint stat differs from pre-evaluation anchor')
if checkpoint['before']['extended_endpoint_checkpoint']!=training_physical.get('endpoint_stat'):raise RuntimeError('extended endpoint stat differs from accepted training closure')
CUDA=config['cuda']
def exact(value,keys,label):
 if set(value)!=keys:raise RuntimeError(label+' fields changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','deterministic_algorithms','cuda_visible_devices','cublas_workspace_config','matmul_allow_tf32','cudnn_allow_tf32',*FLAGS},'runtime controls')
if controls['schema']!='olmo-granite-coverage-extension-evaluation-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
if admission.get('schema')!='olmo-granite-coverage-extension-evaluation-admission/v1' or admission.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or admission.get('gpu',{}).get('free_bytes',0)<CUDA['minimum_free_bytes'] or admission.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes'] or admission.get('host_memory',{}).get('process_rss_bytes',CUDA['process_rss_ceiling_bytes']+1)>CUDA['process_rss_ceiling_bytes'] or admission.get('free_disk_bytes',0)<CUDA['disk_reserve_bytes']:raise RuntimeError('admission changed')
admission_processes=admission.get('processes',[])
if not isinstance(admission_processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in admission_processes):raise RuntimeError('admission process row changed')
admission_owners={item['pid'] for item in admission_processes}
if CUDA['protected_pid'] not in admission_owners or not admission_owners.issubset({CUDA['protected_pid'],launch['pid']}) or admission.get('own_bytes')!=sum(item['used_bytes'] for item in admission_processes if item['pid']==launch['pid']) or admission.get('own_bytes',CUDA['process_ceiling_bytes']+1)>CUDA['process_ceiling_bytes']:raise RuntimeError('admission owners changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'native-reference-{i}' for i in range(1,65)],'native-references-frozen','candidate-current_endpoint-loaded',*[f'case-current_endpoint-{i}' for i in range(1,65)],'candidate-current_endpoint-complete','candidate-extended_endpoint-loaded',*[f'case-extended_endpoint-{i}' for i in range(1,65)],'candidate-extended_endpoint-complete','completed']
if [r.get('stage') for r in resources]!=stages:raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 processes=row['processes']
 if not isinstance(processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in processes):raise RuntimeError('resource process row changed')
 if {item['pid'] for item in processes}!={CUDA['protected_pid'],launch['pid']} or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid']):raise RuntimeError('resource owner isolation changed')
 if row.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or row['own_bytes']>CUDA['process_ceiling_bytes'] or row.get('host_memory',{}).get('available_bytes',0)<CUDA['minimum_host_available_bytes'] or row.get('host_memory',{}).get('process_rss_bytes',CUDA['process_rss_ceiling_bytes']+1)>CUDA['process_rss_ceiling_bytes'] or row.get('free_disk_bytes',0)<CUDA['disk_reserve_bytes'] or any(row.get(k,CUDA['allocator_limit_bytes']+1)>CUDA['allocator_limit_bytes'] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')):raise RuntimeError('resource evidence changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}
if owners!={CUDA['protected_pid']}:raise RuntimeError('GPU owner closure changed')
# Prehash physical inventory: no tensor hash has occurred above.
declared=[];native_root=(run/'native').resolve()
for row in records:
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(native_root):raise RuntimeError('declared native path changed')
 declared.append(path.resolve())
observed=[]
for path in attempt.rglob('*.pt'):
 if path.is_symlink() or not path.is_file():raise RuntimeError('symlink/nonregular tensor in attempt')
 observed.append(path.resolve())
if len(set(declared))!=64 or set(observed)!=set(declared):raise RuntimeError('exact native .pt inventory changed')
verify_metadata_bindings(result)
inventory=read(run/'tensor-inventory.json')
if inventory.get('files')!=64 or inventory.get('records')!=[{'case_id':r['case_id'],'file':r['file']} for r in records] or inventory.get('bytes')!=refs['bytes']:raise RuntimeError('tensor inventory metadata changed')
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/native/references.json','run-v1/native/NATIVE-REFERENCES-FROZEN.json','run-v1/evaluation/seeded-untrained-before.json','run-v1/evaluation/seeded-untrained-after.json',*[f'run-v1/evaluation/{label}-{name}.json' for label in LABELS for name in ('adapter-before','adapter-after')],*[f'run-v1/evaluation/{label}-measurements.jsonl' for label in LABELS]}
observed_metadata=set()
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':observed_metadata.add(str(path.relative_to(attempt)))
if observed_metadata!=expected_metadata:raise RuntimeError('unexpected metadata inventory')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for cid in ids:
 observed_stat=stat(pathlib.Path(source_by[cid]['file']['path']))
 if observed_stat!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source stat changed')
 source_stats.append(observed_stat)
checkpoint_stats=[]
for name in sorted(names):
 observed_stat=stat(pathlib.Path(config[name]['path']))
 if observed_stat!=checkpoint['before'][name]:raise RuntimeError('checkpoint stat changed')
 checkpoint_stats.append(observed_stat)
native_bindings=[]
for row in records:
 observed_binding=bind(pathlib.Path(row['file']['path']))
 if observed_binding!=row['file']:raise RuntimeError('native tensor changed')
 native_bindings.append(observed_binding)
if sum(x['bytes'] for x in native_bindings)!=refs['bytes'] or refs['bytes']>1<<30:raise RuntimeError('native byte budget changed')
metadata={};metadata_bindings={}
for path in sorted(attempt.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  name=str(path.relative_to(attempt));raw=path.read_bytes();metadata[name]=raw.decode();metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
if sum(x['bytes'] for x in metadata_bindings.values())>256*1024*1024:raise RuntimeError('metadata transport budget changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}
if owners!={CUDA['protected_pid']}:raise RuntimeError('GPU owner closure changed after physical hash')
receipt={'schema':'olmo-granite-coverage-extension-evaluation-physical-closure/v1','verdict':'PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(attempt/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':3,'checkpoint_stat_identities':checkpoint_stats,'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':refs['bytes'],'native_reference_bindings':native_bindings,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_present':config['cuda']['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


def main() -> None:
    import operate_evaluation as operate  # pyright: ignore[reportMissingImports]

    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    error_path = ROOT / "evaluation-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    try:
        response = operate.transport()._remote_python(
            "h100", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=600
        )
    except BaseException as failure:
        error = failure

        def bounded(name: str) -> str | None:
            value = getattr(error, name, None)
            if value is None:
                return None
            if isinstance(value, bytes):
                value = value.decode("utf8", errors="replace")
            return str(value)[-65536:]

        with error_path.open("x") as stream:
            json.dump(
                {
                    "schema": "olmo-granite-coverage-extension-evaluation-collector-error/v1",
                    "error_type": type(error).__name__,
                    "returncode": getattr(error, "returncode", None),
                    "stdout_tail": bounded("stdout"),
                    "stderr_tail": bounded("stderr"),
                    "collector_sha256": sha256(Path(__file__)),
                    **FLAGS,
                },
                stream,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        raise RuntimeError(f"remote closure failed; see {error_path}") from None
    payload = json.loads(response.stdout)
    if set(payload.get("files", {})) != set(payload.get("closure", {}).get("files", {})):
        raise ValueError("metadata transport inventory changed")
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf8")
        expected = payload["closure"]["files"][name]
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(raw)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
