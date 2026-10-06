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
ROOT = HERE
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
LABELS = ("normalized_depth", "primary_monotone")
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


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def validate_native_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    declared: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one new native hash to an unchanged regular-file identity."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or before != after
        or not same_content(declared, observed)
        or before.get("path") != observed.get("path")
        or before.get("bytes") != observed.get("bytes")
    ):
        raise ValueError("native tensor identity changed during closure")
    return dict(after)


def validate_historical_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    accepted: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one historical tensor by stat identity without hashing bytes."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or set(accepted) != stat_keys
        or before != accepted
        or after != accepted
    ):
        raise ValueError("historical tensor identity changed")
    return dict(after)


def validate_dev_contract(data: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
    cases = data.get("cases")
    ids = data.get("case_ids")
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
            or row.get("method") != "cyclic_next_within_bucket_in_frozen_dev_order"
            or row.get("prefix_bucket") != case.get("prefix_bucket")
            or donor.get("prefix_bucket") != case.get("prefix_bucket")
            or row.get("case_article_sha256") != case.get("article_sha256")
            or row.get("donor_article_sha256") != donor.get("article_sha256")
            or case.get("article_sha256") == donor.get("article_sha256")
        ):
            raise ValueError("frozen wrong-source semantics changed")
    return cases, {str(key): str(value) for key, value in donors.items()}


def validate_measurement_row(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    donor_id: str,
    *,
    candidate_label: str,
    seeded_checkpoint: Mapping[str, Any],
) -> None:
    import math

    if set(row) != {
        "case_id",
        "article_sha256",
        "bucket",
        "candidate_mapping",
        "seeded_control_mapping",
        "seeded_control_checkpoint",
        "parity",
        "arms",
        *FLAGS,
    }:
        raise ValueError("measurement row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("measurement flags changed")
    if (
        row.get("case_id") != case.get("id")
        or row.get("article_sha256") != case.get("article_sha256")
        or row.get("bucket") != case.get("prefix_bucket")
        or candidate_label not in LABELS
        or row.get("candidate_mapping") != candidate_label
        or row.get("seeded_control_mapping") != candidate_label
        or row.get("seeded_control_checkpoint") != seeded_checkpoint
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


def validate_token_proofs(
    native: Mapping[str, Any], measurement: Mapping[str, Any], case: Mapping[str, Any],
    *, launch_pid: int, target_artifact: str,
) -> None:
    """Replay native-full, cached-suffix, and native-prefix token domains."""
    target = case["render_checks"]["granite"]
    trace = native.get("trace")
    proof = native.get("execution_proof")
    if not isinstance(trace, list) or len(trace) != 1 or not isinstance(proof, Mapping):
        raise ValueError("native proof changed")
    event = trace[0]
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target["prefix_ids"]["count"]
    if (
        not isinstance(consumed, list) or not isinstance(targets, list)
        or len(consumed) != prefix_count + 64 or len(targets) != 64
        or consumed[prefix_count + 1 :] != targets[:-1]
        or canonical(consumed[:prefix_count]) != target["prefix_ids"]["sha256"]
        or canonical(consumed[prefix_count:] + [targets[-1]])
        != target["continuation_ids"]["sha256"]
        or proof.get("input_ids_sha256") != canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
        or proof.get("target_ids_sha256") != canonical([targets])
        or canonical(targets) != target["target_ids"]["sha256"]
        or native.get("target_ids_sha256") != target["target_ids"]["sha256"]
        or event.get("model_id") != "granite"
        or event.get("model_artifacts_sha256") != target_artifact
        or event.get("process_id") != launch_pid
        or event.get("purpose") != "frozen_native_full"
        or event.get("cache_present") is not False
        or event.get("used_native_prefix") is not True
        or proof.get("execution_kind") != "native_full"
    ):
        raise ValueError("native token proof changed")
    for arm_name, arm in measurement["arms"].items():
        evidence = arm["evidence"]
        suffix = evidence.get("suffix_proof")
        suffix_trace = evidence.get("suffix_trace")
        consumed = suffix.get("consumed_input_ids") if isinstance(suffix, Mapping) else None
        targets = suffix.get("target_ids") if isinstance(suffix, Mapping) else None
        if (
            not isinstance(consumed, list) or not isinstance(targets, list)
            or len(consumed) != 64 or len(targets) != 64
            or consumed[1:] != targets[:-1]
            or canonical(consumed + [targets[-1]]) != target["continuation_ids"]["sha256"]
            or suffix.get("input_ids_sha256") != canonical([consumed])
            or suffix.get("target_ids_sha256") != canonical([targets])
            or canonical(targets) != target["target_ids"]["sha256"]
            or not isinstance(suffix_trace, list) or len(suffix_trace) != 1
            or suffix_trace[0].get("input_ids_sha256") != suffix.get("input_ids_sha256")
            or suffix_trace[0].get("process_id") != launch_pid
            or suffix_trace[0].get("model_id") != "granite"
            or suffix_trace[0].get("model_artifacts_sha256") != target_artifact
            or suffix_trace[0].get("purpose") != arm_name
            or suffix_trace[0].get("cache_present") is not True
            or suffix_trace[0].get("prefix_tokens_forwarded") != 0
            or suffix_trace[0].get("used_native_prefix") is not False
        ):
            raise ValueError("cached suffix token proof changed")
    native_evidence = measurement["arms"]["native_cached"]["evidence"]
    prefix = native_evidence.get("prefix_proof")
    prefix_trace = native_evidence.get("prefix_trace")
    prefix_ids = prefix.get("consumed_input_ids") if isinstance(prefix, Mapping) else None
    if (
        native_evidence.get("frozen_native_reference") != native.get("file")
        or not isinstance(prefix_ids, list)
        or prefix.get("input_tokens") != prefix_count
        or prefix.get("resulting_cache_tokens") != prefix_count
        or canonical(prefix_ids) != target["prefix_ids"]["sha256"]
        or prefix.get("input_ids_sha256") != canonical([prefix_ids])
        or not isinstance(prefix_trace, list) or len(prefix_trace) != 1
        or prefix_trace[0].get("process_id") != launch_pid
        or prefix_trace[0].get("model_id") != "granite"
        or prefix_trace[0].get("model_artifacts_sha256") != target_artifact
        or prefix_trace[0].get("purpose") != "native_prefix"
        or prefix_trace[0].get("cache_present") is not False
        or prefix_trace[0].get("used_native_prefix") is not True
        or prefix_trace[0].get("generated_native_prefix") is not True
        or prefix_trace[0].get("input_ids_sha256") != prefix.get("input_ids_sha256")
    ):
        raise ValueError("native prefix token proof changed")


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
# Frozen remote checker: validate all metadata/stat identities before hashing natives.
REMOTE_CHECK = r'''
import fcntl,hashlib,importlib.util,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('normalized_depth','primary_monotone');ARMS={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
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
 if not isinstance(value,dict):raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def exact(value,keys,label):
 if set(value)!=set(keys):raise RuntimeError(label+' fields changed')
def finite(value):return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def same(value,path):return isinstance(value,dict) and value.get('bytes')==path.stat().st_size and value.get('sha256')==sha(path)
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def manifest_content(value,label,device):
 exact(value,{'finite','manifest_sha256','tensor_count','tensors'},label)
 if value['finite'] is not True or type(value['tensor_count']) is not int or value['tensor_count']<=0 or not isinstance(value['tensors'],list) or len(value['tensors'])!=value['tensor_count']:raise RuntimeError(label+' changed')
 rows=[]
 for row in value['tensors']:
  exact(row,{'name','shape','dtype','device','count','finite','native_sha256'},label+' tensor')
  if row['device']!=device or row['dtype']!='torch.float32' or row['finite'] is not True or type(row['count']) is not int or row['count']<=0 or not isinstance(row['native_sha256'],str) or len(row['native_sha256'])!=64:raise RuntimeError(label+' tensor changed')
  rows.append({key:row[key] for key in row if key!='device'})
 return rows
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want:raise RuntimeError('installed file changed: '+name)
config=read(config_path);config_sha=sha(config_path)
spec=importlib.util.spec_from_file_location('frozen_selected_eval',code/'eval_phase.py')
if spec is None or spec.loader is None:raise RuntimeError('frozen evaluation driver unavailable')
phase=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase);phase.validate_config(config,config_path,config_sha)
CUDA={'device':'cuda:0','gpu_uuid':'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e','protected_pid':68068,'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
if config['cuda']!=CUDA or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':30718008} or config['output_root']!=str(attempt):raise RuntimeError('fixed execution contract changed')
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');end=read(attempt/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('result',result)):flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
if (dispatch['schema']!='olmo-granite-selected-layer-comparison-evaluation-dispatch/v1' or monitor['schema']!='olmo-granite-selected-layer-comparison-evaluation-monitor-launch/v1' or runrow.get('schema')!='olmo-granite-selected-layer-comparison-evaluation-run/v1' or work.get('schema')!='olmo-granite-selected-layer-comparison-evaluation-work-complete/v1' or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=1800 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')):raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or not launch['started_unix']<=runrow['started_unix']<=work['completed_unix']<=end['finished_unix']:raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present: '+name)
if (attempt/'error.json').exists():raise RuntimeError('launcher failure marker present')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_controls','evaluations','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='olmo-granite-selected-layer-comparison-evaluation-result/v1' or result['config_sha256']!=config_sha or result['strict_zero'] is not True or result['evaluation_rows']!=128 or result['training_performed'] is not False or result['dev_evaluation_performed'] is not True or set(result['evaluations'])!=set(LABELS):raise RuntimeError('result changed')
data=read(pathlib.Path(config['fresh_dev_cases']['path']));cases=data.get('cases');ids=data.get('case_ids');donors=data.get('wrong_source_ids');indexed={x.get('id'):x for x in cases or []}
if data.get('schema')!='olmo-granite-selected-layer-fresh-dev-preparation/v1' or not isinstance(cases,list) or len(cases)!=64 or ids!=[x.get('id') for x in cases] or len(set(ids))!=64 or set(donors or {})!=set(ids) or set(donors.values())!=set(ids):raise RuntimeError('frozen DEV changed')
refs=read(run/'native/references.json');frozen=read(run/'native/NATIVE-REFERENCES-FROZEN.json');records=refs.get('records')
for label,row in (('native manifest',refs),('native freeze',frozen)):flags(row,label)
if refs.get('schema')!='olmo-granite-selected-layer-comparison-native-reference-manifest/v1' or refs.get('files')!=64 or not isinstance(records,list) or [x.get('case_id') for x in records]!=ids or refs.get('bytes')>config['tensor_budget']['native_reference_bytes_maximum'] or frozen.get('schema')!='olmo-granite-selected-layer-comparison-native-references-frozen/v1' or frozen.get('manifest')!=bind(run/'native/references.json') or frozen.get('cases')!=64 or frozen.get('bytes')!=refs.get('bytes') or frozen.get('candidate_evaluation_observed') is not False:raise RuntimeError('native reference metadata changed')
for index,(case,row) in enumerate(zip(cases,records)):
 exact(row,{'case_id','file','target_ids_sha256','trace','execution_proof','shape','dtype'},'native row')
 target=case['render_checks']['granite'];trace=row['trace'];proof=row['execution_proof']
 if row['case_id']!=case['id'] or row['shape']!=[1,64,49159] or row['dtype']!='torch.float32' or row['file']['path']!=str(run/f'native/{index:02d}.pt') or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict):raise RuntimeError('native row changed')
 event=trace[0];consumed=proof.get('consumed_input_ids');targets=proof.get('target_ids');prefix_count=target['prefix_ids']['count']
 if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=prefix_count+64 or len(targets)!=64 or consumed[prefix_count+1:]!=targets[:-1] or canonical(consumed[:prefix_count])!=target['prefix_ids']['sha256'] or canonical(consumed[prefix_count:]+[targets[-1]])!=target['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or event.get('input_ids_sha256')!=proof.get('input_ids_sha256') or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target['target_ids']['sha256'] or row['target_ids_sha256']!=target['target_ids']['sha256']:raise RuntimeError('native reference digest changed')
 if event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!='frozen_native_full' or event.get('cache_present') is not False or event.get('used_native_prefix') is not True or proof.get('execution_kind')!='native_full':raise RuntimeError('native reference trace changed')
for label in LABELS:
 evidence=result['evaluations'][label];path=run/f'evaluation/{label}-measurements.jsonl';rows=lines(path)
 exact(evidence,{'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS},label+' evidence');flags(evidence,label+' evidence')
 if evidence['label']!=label or evidence['rows']!=64 or evidence['case_ids']!=ids or evidence['adapter_frozen'] is not True or not finite(evidence['evaluation_seconds']) or evidence['evaluation_seconds']<=0 or not same(evidence['measurements'],path) or [x.get('case_id') for x in rows]!=ids:raise RuntimeError(label+' evidence changed')
 before=read(run/f'evaluation/{label}-adapter-before.json');after=read(run/f'evaluation/{label}-adapter-after.json');accepted=read(pathlib.Path(config[f'{label}_metadata']['path']))
 if before!=after or before!=accepted.get('adapter_manifest') or not same(evidence['adapter_before'],run/f'evaluation/{label}-adapter-before.json') or not same(evidence['adapter_after'],run/f'evaluation/{label}-adapter-after.json'):raise RuntimeError(label+' adapter changed')
 for row,case in zip(rows,cases):
  exact(row,{'case_id','article_sha256','bucket','candidate_mapping','seeded_control_mapping','seeded_control_checkpoint','parity','arms',*FLAGS},'measurement');flags(row,'measurement');parity=row.get('parity',{});seed_key=f'{label}_seeded_checkpoint'
  if row['case_id']!=case['id'] or row['article_sha256']!=case['article_sha256'] or row['bucket']!=case['prefix_bucket'] or row['candidate_mapping']!=label or row['seeded_control_mapping']!=label or row['seeded_control_checkpoint']!=config[seed_key] or set(row.get('arms',{}))!=ARMS or set(parity)!={'passed','kl','nll_delta','argmax_matches'} or parity['passed'] is not True or not finite(parity['kl']) or not finite(parity['nll_delta']) or abs(parity['kl'])>1e-5 or abs(parity['nll_delta'])>1e-4 or parity['argmax_matches']!=64:raise RuntimeError('measurement identity/parity changed')
  cid=case['id'];did=donors[cid]
  for name,arm in row['arms'].items():
   exact(arm,{'kl','nll_delta','evidence'},'measurement arm')
   if not finite(arm['kl']) or arm['kl'] < -1e-5 or not finite(arm['nll_delta']):raise RuntimeError('measurement score changed')
   ev=arm['evidence'];proof=ev.get('suffix_proof',{});trace=ev.get('suffix_trace',[]);control=ev.get('control_proof',{});target_check=case['render_checks']['granite'];consumed=proof.get('consumed_input_ids') if isinstance(proof,dict) else None;targets=proof.get('target_ids') if isinstance(proof,dict) else None
   if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=64 or len(targets)!=64 or consumed[1:]!=targets[:-1] or canonical(consumed+[targets[-1]])!=target_check['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target_check['target_ids']['sha256'] or proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('input_ids_sha256')!=proof.get('input_ids_sha256') or trace[0].get('process_id')!=launch['pid'] or trace[0].get('model_id')!='granite' or trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or trace[0].get('purpose')!=name or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0 or trace[0].get('used_native_prefix') is not False:raise RuntimeError('cached suffix proof changed')
   if name=='native_cached':
    prefix=ev.get('prefix_proof');prefix_trace=ev.get('prefix_trace');reference=next(x for x in refs['records'] if x['case_id']==row['case_id']);prefix_check=case['render_checks']['granite']['prefix_ids'];prefix_consumed=prefix.get('consumed_input_ids') if isinstance(prefix,dict) else None
    if ev.get('frozen_native_reference')!=reference['file'] or set(prefix or {})!={'input_tokens','consumed_input_ids','input_ids_sha256','resulting_cache_tokens'} or not isinstance(prefix_consumed,list) or prefix.get('input_tokens')!=prefix_check['count'] or prefix.get('resulting_cache_tokens')!=prefix_check['count'] or canonical(prefix_consumed)!=prefix_check['sha256'] or prefix.get('input_ids_sha256')!=canonical([prefix_consumed]) or not isinstance(prefix_trace,list) or len(prefix_trace)!=1 or prefix_trace[0].get('process_id')!=launch['pid'] or prefix_trace[0].get('model_id')!='granite' or prefix_trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or prefix_trace[0].get('purpose')!='native_prefix' or prefix_trace[0].get('cache_present') is not False or prefix_trace[0].get('used_native_prefix') is not True or prefix_trace[0].get('generated_native_prefix') is not True or prefix_trace[0].get('input_ids_sha256')!=prefix.get('input_ids_sha256'):raise RuntimeError('native cached proof changed')
   if name=='mapped_correct_source' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('correct source changed')
   if name=='physical_source_zero' and (ev.get('source_case_id')!=cid or control.get('control')!='physical_pre_adapter_source_zero' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid or control.get('nonzero_values')!=0 or control.get('applied_before_adapter') is not True):raise RuntimeError('physical source-zero changed')
   if name=='within_bucket_wrong_source' and (ev.get('source_case_id')!=did or control.get('control')!='mismatched_shuffled_source' or control.get('wrong_source_case_id')!=did or control.get('recipient_case_id')!=cid):raise RuntimeError('wrong source changed')
   if name=='seeded_untrained' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('seeded source changed')
if set(result['seeded_controls'])!=set(LABELS):raise RuntimeError('seeded control inventory changed')
for label in LABELS:
 control=result['seeded_controls'][label];before_path=run/f'evaluation/{label}-seeded-untrained-before.json';after_path=run/f'evaluation/{label}-seeded-untrained-after.json';seed_before=read(before_path);seed_after=read(after_path);accepted_seed=read(pathlib.Path(config[f'{label}_seeded_metadata']['path'])).get('adapter_manifest')
 exact(control,{'mapping','checkpoint','before','after','frozen',*FLAGS},label+' seeded control');flags(control,label+' seeded control')
 if control['mapping']!=label or control['checkpoint']!=config[f'{label}_seeded_checkpoint'] or seed_before!=seed_after or manifest_content(seed_before,label+' seeded before','cuda')!=manifest_content(accepted_seed,label+' accepted seeded','cpu') or control['frozen'] is not True or not same(control['before'],before_path) or not same(control['after'],after_path):raise RuntimeError(label+' seeded control changed')
model_before=read(run/'model-before.json');model_after=read(run/'model-after.json')
if model_before!=model_after or model_before!=read(pathlib.Path(config['accepted_target_model_manifest']['path'])) or not same(result['model_before'],run/'model-before.json') or not same(result['model_after'],run/'model-after.json'):raise RuntimeError('recipient model changed')
cleanup=read(run/'cleanup.json')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True} or not same(result['cleanup'],run/'cleanup.json') or not same(result['resources'],run/'resources.jsonl'):raise RuntimeError('strict-zero cleanup changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls');exact(controls,{'schema','seed','deterministic_algorithms','cuda_visible_devices','cublas_workspace_config','matmul_allow_tf32','cudnn_allow_tf32',*FLAGS},'runtime controls')
if controls['schema']!='olmo-granite-selected-layer-comparison-evaluation-runtime-controls/v1' or controls['seed']!=2026100222 or controls['deterministic_algorithms'] is not True or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json');exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
owners={x['pid'] for x in admission['processes']}
if admission['schema']!='olmo-granite-selected-layer-comparison-evaluation-admission/v1' or set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'} or any(set(x)!={'pid','used_bytes'} or type(x['pid']) is not int or type(x['used_bytes']) is not int or x['used_bytes']<0 for x in admission['processes']) or not owners<={CUDA['protected_pid'],launch['pid']} or CUDA['protected_pid'] not in owners or admission['own_bytes']!=sum(x['used_bytes'] for x in admission['processes'] if x['pid']==launch['pid']) or type(admission['own_bytes']) is not int or admission['own_bytes']>CUDA['process_ceiling_bytes'] or admission['gpu']['uuid']!=CUDA['gpu_uuid'] or type(admission['gpu']['free_bytes']) is not int or admission['gpu']['free_bytes']<CUDA['minimum_free_bytes'] or type(admission['host_memory']['available_bytes']) is not int or admission['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or type(admission['host_memory']['process_rss_bytes']) is not int or admission['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or type(admission['free_disk_bytes']) is not int or admission['free_disk_bytes']<sum(config['tensor_budget'].values()) or not finite(admission['unix']):raise RuntimeError('admission changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'native-reference-{i}' for i in range(1,65)],'native-references-frozen',*[stage for label in LABELS for stage in [f'candidate-{label}-loaded',*[f'case-{label}-{i}' for i in range(1,65)],f'candidate-{label}-complete']],'completed']
if [x.get('stage') for x in resources]!=stages:raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 if set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'} or any(set(x)!={'pid','used_bytes'} or type(x['pid']) is not int or type(x['used_bytes']) is not int or x['used_bytes']<0 for x in row['processes']) or {x['pid'] for x in row['processes']}!={CUDA['protected_pid'],launch['pid']} or row['own_bytes']!=sum(x['used_bytes'] for x in row['processes'] if x['pid']==launch['pid']) or type(row['own_bytes']) is not int or row['own_bytes']>CUDA['process_ceiling_bytes'] or row['gpu']['uuid']!=CUDA['gpu_uuid'] or type(row['host_memory']['available_bytes']) is not int or row['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or type(row['host_memory']['process_rss_bytes']) is not int or row['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or type(row['free_disk_bytes']) is not int or row['free_disk_bytes']<CUDA['disk_reserve_bytes'] or any(type(row[x]) is not int or row[x]>CUDA['allocator_limit_bytes'] for x in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')) or not finite(row['unix']):raise RuntimeError('resource cap changed')
checkpoint=read(run/'checkpoint-identities.json');flags(checkpoint,'checkpoint identities');names=('normalized_depth_checkpoint','primary_monotone_checkpoint','normalized_depth_seeded_checkpoint','primary_monotone_seeded_checkpoint')
if checkpoint['schema']!='olmo-granite-selected-layer-comparison-evaluation-checkpoint-identities/v1' or checkpoint['before']!=checkpoint['after'] or checkpoint['unchanged'] is not True or set(checkpoint['before'])!=set(names) or not same(result['checkpoint_identities'],run/'checkpoint-identities.json'):raise RuntimeError('checkpoint identities changed')
anchor=read(pathlib.Path(config['checkpoint_stat_identities']['path']));anchor_rows=anchor.get('files')
if anchor.get('schema')!='olmo-granite-selected-layer-comparison-evaluation-checkpoint-stat-anchors/v1' or anchor.get('historical_files_hashed')!=0 or not isinstance(anchor_rows,list) or len(anchor_rows)!=4 or [x.get('path') for x in anchor_rows]!=[config[x]['path'] for x in names]:raise RuntimeError('checkpoint anchors changed')
for name,row in zip(names,anchor_rows):
 if checkpoint['before'][name]!=row:raise RuntimeError('checkpoint stat differs from accepted anchor')
source_manifest=read(pathlib.Path(config['source_manifest']['path']));source_by={x['case_id']:x for x in source_manifest.get('records',[])}
if source_manifest.get('schema')!='olmo-granite-selected-layer-source-combined-manifest/v1' or len(source_by)!=64 or set(source_by)!=set(ids) or any(source_by[cid].get('stat_identity') is None for cid in ids):raise RuntimeError('source manifest changed')
inventory=read(run/'tensor-inventory.json');flags(inventory,'tensor inventory');exact(inventory,{'schema','records','files','bytes',*FLAGS},'tensor inventory')
if inventory['schema']!='olmo-granite-selected-layer-comparison-evaluation-tensor-inventory/v1' or inventory['files']!=64 or inventory['records']!=[{'case_id':x['case_id'],'file':x['file']} for x in records] or inventory['bytes']!=refs['bytes'] or not same(result['tensor_inventory'],run/'tensor-inventory.json'):raise RuntimeError('tensor inventory changed')
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/native/references.json','run-v1/native/NATIVE-REFERENCES-FROZEN.json',*[f'run-v1/evaluation/{label}-{name}.json' for label in LABELS for name in ('seeded-untrained-before','seeded-untrained-after','adapter-before','adapter-after')],*[f'run-v1/evaluation/{label}-measurements.jsonl' for label in LABELS]}
observed_metadata=set();declared=[]
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':observed_metadata.add(str(path.relative_to(attempt)))
for row in records:
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to((run/'native').resolve()):raise RuntimeError('declared native path changed')
 declared.append(path.resolve())
observed_tensors=[]
for path in attempt.rglob('*.pt'):
 if path.is_symlink() or not path.is_file():raise RuntimeError('symlink/nonregular tensor in attempt')
 observed_tensors.append(path.resolve())
if observed_metadata!=expected_metadata or len(set(declared))!=64 or set(observed_tensors)!=set(declared):raise RuntimeError('exact output inventory changed')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==CUDA['gpu_uuid']}
if gpu_owners!={CUDA['protected_pid']}:raise RuntimeError('GPU owner closure changed')
source_before=[]
for cid in ids:
 observed=stat(pathlib.Path(source_by[cid]['file']['path']))
 if observed!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source stat changed')
 source_before.append(observed)
checkpoint_before=[]
for name in names:
 observed=stat(pathlib.Path(config[name]['path']))
 if observed!=checkpoint['before'][name]:raise RuntimeError('checkpoint stat changed')
 checkpoint_before.append(observed)
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
native_bindings=[];native_stats=[]
for row in records:
 path=pathlib.Path(row['file']['path']);before=stat(path);observed=bind(path);after=stat(path)
 if before!=after or observed!=row['file']:raise RuntimeError('native tensor changed')
 native_bindings.append(observed);native_stats.append(after)
if sum(x['bytes'] for x in native_bindings)!=refs['bytes'] or refs['bytes']>config['tensor_budget']['native_reference_bytes_maximum']:raise RuntimeError('native bytes changed')
source_stats=[]
for cid,before in zip(ids,source_before):
 after=stat(pathlib.Path(source_by[cid]['file']['path']))
 if after!=before or after!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source changed during closure')
 source_stats.append(after)
checkpoint_stats=[]
for name,before,row in zip(names,checkpoint_before,anchor_rows):
 after=stat(pathlib.Path(config[name]['path']))
 if after!=before or after!=checkpoint['after'][name] or after!=row:raise RuntimeError('checkpoint changed during closure')
 checkpoint_stats.append(after)
metadata={};metadata_bindings={}
for path in sorted(attempt.rglob('*')):
 if path.is_file() and path.suffix!='.pt':
  name=str(path.relative_to(attempt));raw=path.read_bytes();metadata[name]=raw.decode();metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
if sum(x['bytes'] for x in metadata_bindings.values())>256*1024*1024:raise RuntimeError('metadata transport budget changed')
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task revived during physical closure')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed after native hash')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==CUDA['gpu_uuid']}
if gpu_owners!={CUDA['protected_pid']}:raise RuntimeError('GPU owner closure changed after native hash')
receipt={'schema':'olmo-granite-selected-layer-comparison-evaluation-physical-closure/v1','verdict':'PASS_SELECTED_LAYER_COMPARISON_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(attempt/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':4,'checkpoint_stat_identities':checkpoint_stats,'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':refs['bytes'],'native_reference_bindings':native_bindings,'native_reference_stat_identities':native_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_preserved':CUDA['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


def record_failure(error_path: Path, failure: BaseException) -> None:
    def bounded(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf8", errors="replace")
        return str(value)[-65536:]

    with error_path.open("x") as stream:
        json.dump(
            {
                "schema": "olmo-granite-selected-layer-comparison-evaluation-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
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


def recovery_lineage() -> dict[str, Any]:
    original = ROOT / "collect_evaluation.py"
    failure = ROOT / "evaluation-collector-error-v1.json"
    if original.is_symlink() or failure.is_symlink():
        raise ValueError("recovery evidence is not a regular file")
    if sha256(original) != "ba7ebf72097f543515ef5dd2773c08789aaaff8f67e8f83ca69577622fdd8c57" or sha256(failure) != "a80b56069756cb873c3cbb6d649a624727128b68264c4fc3bda9283508d163db":
        raise ValueError("original collector or prehash failure changed")
    error = json.loads(failure.read_bytes())
    if (
        error.get("collector_sha256") != sha256(original)
        or error.get("error_type") != "CalledProcessError"
        or error.get("returncode") != 1
        or error.get("stdout_tail") != ""
        or error.get("stderr_tail") != 'Traceback (most recent call last):\n  File "<string>", line 114, in <module>\nRuntimeError: checkpoint identities changed\n'
        or any(error.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("original failure was not the exact prehash object-order defect")
    return {
        "original_collector_sha256": sha256(original),
        "original_error_sha256": sha256(failure),
        "repair": "checkpoint_object_key_inventory_is_order_independent",
        "original_failure_preceded_new_tensor_hashing": True,
        "ordered_checkpoint_anchor_validation_unchanged": True,
    }


def main() -> None:
    lineage = recovery_lineage()
    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    error_path = ROOT / "evaluation-collector-recovery-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
    try:
        import operate_evaluation as operate  # pyright: ignore[reportMissingImports]

        manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
        files = manifest.get("files")
        if not isinstance(files, dict) or any(
            not isinstance(name, str)
            or not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or type(value["bytes"]) is not int
            or not isinstance(value["sha256"], str)
            or len(value["sha256"]) != 64
            for name, value in files.items()
        ):
            raise ValueError("upload manifest inventory changed")
        installed = {name: value["sha256"] for name, value in files.items()}
        response = operate.transport()._remote_python(
            "h100", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=600
        )
        payload = json.loads(response.stdout)
        receipt = payload.get("closure")
        transported = payload.get("files")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema")
            != "olmo-granite-selected-layer-comparison-evaluation-physical-closure/v1"
            or receipt.get("verdict")
            != "PASS_SELECTED_LAYER_COMPARISON_EVALUATION_PHYSICAL_CLOSURE"
            or receipt.get("contains_tensors") is not False
            or receipt.get("prehash_metadata_validated") is not True
            or receipt.get("source_files_statted") != 64
            or receipt.get("historical_source_files_rehashed") != 0
            or receipt.get("checkpoint_files_statted") != 4
            or receipt.get("historical_checkpoint_files_rehashed") != 0
            or receipt.get("new_native_reference_files_rehashed") != 64
            or receipt.get("strict_zero_cleanup") is not True
            or any(receipt.get(key) is not value for key, value in FLAGS.items())
            or not isinstance(transported, dict)
            or set(transported) != set(receipt.get("files", {}))
            or any(Path(name).suffix == ".pt" for name in transported)
        ):
            raise ValueError("metadata transport inventory changed")
        destination.mkdir()
        for name, content in transported.items():
            if not isinstance(content, str):
                raise ValueError("metadata transport content changed")
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("metadata path escaped")
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = content.encode("utf8")
            expected = receipt["files"][name]
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise ValueError("metadata transport changed")
            with path.open("xb") as stream:
                stream.write(raw)
        receipt["collector_sha256"] = sha256(Path(__file__))
        receipt["recovery_lineage"] = lineage
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except BaseException as failure:
        if not error_path.exists():
            record_failure(error_path, failure)
        raise RuntimeError(f"evaluation closure failed; see {error_path}") from None
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
