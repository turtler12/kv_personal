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
LABELS = ("current_endpoint_00576", "extended_endpoint_01536")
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
REMOTE_CHECK = r'''
import fcntl,hashlib,importlib.util,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('current_endpoint_00576','extended_endpoint_01536');ARMS={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}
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
def exact(value,keys,label):
 if set(value)!=set(keys):raise RuntimeError(label+' fields changed')
def finite(value):return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def same(value,path):return value.get('bytes')==path.stat().st_size and value.get('sha256')==sha(path)
def same_content(left,right):
 return isinstance(left,dict) and isinstance(right,dict) and type(left.get('bytes')) is int and left.get('bytes')==right.get('bytes') and isinstance(left.get('sha256'),str) and len(left['sha256'])==64 and left.get('sha256')==right.get('sha256')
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
spec=importlib.util.spec_from_file_location('frozen_coverage_960_eval',code/'eval_phase.py')
if spec is None or spec.loader is None:raise RuntimeError('frozen evaluation driver unavailable')
phase=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase);phase.validate_config(config,config_path,config_sha)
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
TOP={'schema','worker_id','seed','helpers','data','data_readiness','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_acceptance','training_result','training_physical_closure','prior_training_acceptance','prior_training_result','prior_training_physical_closure','prior_evaluation_acceptance','prior_evaluation_result','prior_evaluation_physical_closure','prior_evaluation_comparison','fit_acceptance','fit_result','fit_physical_closure','current_endpoint_00576_checkpoint','current_endpoint_00576_metadata','extended_endpoint_01536_checkpoint','extended_endpoint_01536_metadata','seeded_untrained_checkpoint','seeded_untrained_metadata','endpoint_frozen','accepted_target_model_manifest','checkpoint_stat_identities','manifest','plan','plan_approval','comparator','postprocessor','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','parity','tensor_budget','flags'}
if set(config)!=TOP or config.get('schema')!='qwen-granite-coverage-960-evaluation-config/v1' or config.get('worker_id')!='gh200' or config.get('seed')!=2026100222 or config.get('timeout_seconds')!=1800 or config.get('inner_timeout_seconds')!=1680 or config.get('flags')!=FLAGS:raise RuntimeError('config changed')
CUDA={'device':'cuda:0','gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
DIM={'source_layers':36,'source_width':2048,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
MODELS={'source':{'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'},'target':{'alias':'granite','identity':'ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b','artifact_manifest_sha256':'696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a','load_dtype':'bfloat16','execution_dtype':'float32'}}
if set(config['helpers'])!={'resource_guard','roster_runtime','mesh_architectures','mesh_rendering','continuation_scoring','mesh_adapter','transfer_controls','transfer_runtime','selected_layer_training','fit_probe'} or set(config['code'])!={'driver','launcher','collector'}:raise RuntimeError('code/helper inventory changed')
if config['cuda']!=CUDA or config['dimensions']!=DIM or config['models']!=MODELS or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}:raise RuntimeError('fixed execution contract changed')
if config.get('comparator',{}).get('sha256')!=installed.get('compare_extension.py') or pathlib.Path(config['comparator']['path']).name!='compare_extension.py':raise RuntimeError('frozen comparator binding changed')
if config.get('postprocessor',{}).get('sha256')!=installed.get('evaluate_extension.py') or pathlib.Path(config['postprocessor']['path']).name!='evaluate_extension.py':raise RuntimeError('frozen postprocessor binding changed')
if config.get('output_root')!=str(attempt) or config.get('tensor_budget')!={'native_reference_bytes_maximum':1<<30,'disk_reserve_bytes':30<<30} or config.get('parity')!={'kl_maximum':1e-5,'nll_delta_maximum':1e-4,'argmax_matches':64}:raise RuntimeError('evaluation bounds changed')
data=read(pathlib.Path(config['data']['path']));cases=data.get('validation_cases');ids=data.get('validation_ids');donors=data.get('wrong_source_ids');wrong=data.get('wrong_source_evidence')
readiness=read(pathlib.Path(config['data_readiness']['path']));approval=read(pathlib.Path(config['plan_approval']['path']))
for label,value in (('data',data),('readiness',readiness),('approval',approval)):flags(value,label)
if data.get('schema')!='qwen-granite-coverage-960-cases/v1' or readiness.get('schema')!='qwen-granite-coverage-960-data-readiness/v1' or readiness.get('verdict')!='PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA' or approval.get('schema')!='qwen-granite-coverage-960-prospective-plan-review/v1' or approval.get('verdict')!='APPROVE_FIXED_COVERAGE_960_PLAN' or approval.get('approved') is not True or approval.get('gpu_execution_approved') is not False:raise RuntimeError('frozen data approval changed')
if not isinstance(cases,list) or len(cases)!=64 or ids!=[x.get('id') for x in cases] or len(set(ids))!=64 or len({x.get('article_sha256') for x in cases})!=64 or set(data.get('training_ids',[]))&set(ids) or any(sum(x.get('prefix_bucket')==bucket for x in cases)!=32 for bucket in ('approximately-256','approximately-512')) or set(donors)!=set(ids) or set(donors.values())!=set(ids) or [x.get('case_id') for x in wrong]!=ids:raise RuntimeError('DEV contract changed')
indexed={x['id']:x for x in cases}
for row in wrong:
 cid=row['case_id'];did=donors[cid];case=indexed[cid];donor=indexed.get(did)
 if donor is None or did==cid or row.get('donor_case_id')!=did or row.get('method')!='cyclic_next_within_bucket' or donor.get('prefix_bucket')!=case.get('prefix_bucket') or row.get('prefix_bucket')!=case.get('prefix_bucket') or row.get('case_article_sha256')!=case.get('article_sha256') or row.get('donor_article_sha256')!=donor.get('article_sha256'):raise RuntimeError('wrong-source evidence changed')
capture_accept=read(pathlib.Path(config['capture_acceptance']['path']));capture_result=read(pathlib.Path(config['capture_result']['path']));capture_physical=read(pathlib.Path(config['capture_physical_closure']['path']));fit_accept=read(pathlib.Path(config['fit_acceptance']['path']));fit_result=read(pathlib.Path(config['fit_result']['path']));fit_physical=read(pathlib.Path(config['fit_physical_closure']['path']));prior_accept=read(pathlib.Path(config['prior_training_acceptance']['path']));prior_result=read(pathlib.Path(config['prior_training_result']['path']));prior_physical=read(pathlib.Path(config['prior_training_physical_closure']['path']));prior_eval_accept=read(pathlib.Path(config['prior_evaluation_acceptance']['path']));prior_eval_result=read(pathlib.Path(config['prior_evaluation_result']['path']));prior_eval_physical=read(pathlib.Path(config['prior_evaluation_physical_closure']['path']));prior_comparison=read(pathlib.Path(config['prior_evaluation_comparison']['path']));training_accept=read(pathlib.Path(config['training_acceptance']['path']));training_result=read(pathlib.Path(config['training_result']['path']));training_physical=read(pathlib.Path(config['training_physical_closure']['path']));endpoint_frozen=read(pathlib.Path(config['endpoint_frozen']['path']))
for label,value in (('capture acceptance',capture_accept),('capture result',capture_result),('capture physical',capture_physical),('fit acceptance',fit_accept),('fit result',fit_result),('fit physical',fit_physical),('prior training acceptance',prior_accept),('prior training result',prior_result),('prior training physical',prior_physical),('prior evaluation acceptance',prior_eval_accept),('prior evaluation result',prior_eval_result),('prior evaluation physical',prior_eval_physical),('prior evaluation comparison',prior_comparison),('training acceptance',training_accept),('training result',training_result),('training physical',training_physical),('endpoint freeze',endpoint_frozen)):flags(value,label)
if capture_accept.get('schema')!='qwen-granite-coverage-960-source-capture-independent-acceptance/v1' or capture_accept.get('approved') is not True or capture_accept.get('verdict')!='ACCEPT_VALID_SOURCE_CAPTURE_PHASE' or not same_content(capture_accept.get('result',{}),config['capture_result']) or not same_content(capture_accept.get('physical_closure',{}),config['capture_physical_closure']) or capture_result.get('schema')!='qwen-granite-coverage-960-source-capture-result/v1' or [capture_result.get(k) for k in ('total_cases','training_cases','dev_cases','new_cases','reused_cases')]!=[1024,960,64,1024,0] or capture_result.get('source_only') is not True or capture_result.get('recipient_forward_performed') is not False or capture_result.get('dev_continuation_or_target_forward_performed') is not False or capture_physical.get('schema')!='qwen-granite-coverage-960-source-capture-physical-closure/v1' or capture_physical.get('verdict')!='PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE' or capture_physical.get('new_tensor_files_rehashed')!=1024 or capture_physical.get('historical_files_rehashed')!=0:raise RuntimeError('accepted capture changed')
if fit_accept.get('schema')!='qwen-granite-adapter-fit-independent-acceptance/v1' or fit_accept.get('approved') is not True or fit_accept.get('verdict')!='ACCEPT_VALID_BOUNDED_TRAIN_FIT' or not same_content(fit_accept.get('result',{}),config['fit_result']) or not same_content(fit_accept.get('physical_closure',{}),config['fit_physical_closure']) or fit_result.get('schema')!='qwen-granite-adapter-fit-result/v1' or fit_result.get('fit_gate',{}).get('classification')!='FIT_IMPROVED' or fit_result.get('dev_evaluation_performed') is not False or fit_physical.get('schema')!='qwen-granite-adapter-fit-physical-closure/v1' or fit_physical.get('new_tensor_files_rehashed')!=43 or fit_physical.get('classification')!='FIT_IMPROVED' or fit_physical.get('tensor_bindings',{}).get(config['seeded_untrained_checkpoint']['path'])!=config['seeded_untrained_checkpoint']:raise RuntimeError('accepted seeded control changed')
if prior_accept.get('schema')!='qwen-granite-coverage-extension-training-independent-acceptance/v1' or prior_accept.get('approved') is not True or prior_accept.get('verdict')!='ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE' or not same_content(prior_accept.get('result',{}),config['prior_training_result']) or not same_content(prior_accept.get('physical_closure',{}),config['prior_training_physical_closure']) or prior_result.get('schema')!='qwen-granite-coverage-extension-training-result/v1' or prior_result.get('cumulative_updates')!=576 or prior_result.get('dev_evaluation_performed') is not False or prior_physical.get('schema')!='qwen-granite-coverage-extension-training-physical-closure/v1' or prior_physical.get('verdict')!='PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE' or prior_physical.get('endpoint')!=config['current_endpoint_00576_checkpoint'] or prior_physical.get('historical_checkpoint_files_rehashed')!=0:raise RuntimeError('accepted current endpoint changed')
if prior_eval_accept.get('schema')!='qwen-granite-coverage-extension-evaluation-independent-acceptance/v1' or prior_eval_accept.get('approved') is not True or prior_eval_accept.get('verdict')!='ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE' or not same_content(prior_eval_accept.get('result',{}),config['prior_evaluation_result']) or not same_content(prior_eval_accept.get('physical_closure',{}),config['prior_evaluation_physical_closure']) or prior_eval_result.get('schema')!='qwen-granite-coverage-extension-evaluation-result/v1' or prior_eval_result.get('evaluation_rows')!=128 or prior_eval_result.get('dev_evaluation_performed') is not True or prior_eval_result.get('training_performed') is not False or prior_eval_physical.get('schema')!='qwen-granite-coverage-extension-evaluation-physical-closure/v1' or prior_eval_physical.get('verdict')!='PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE' or prior_eval_physical.get('historical_source_files_rehashed')!=0 or prior_eval_physical.get('historical_checkpoint_files_rehashed')!=0 or prior_comparison.get('schema')!='qwen-granite-coverage-extension-gate-summary/v1' or prior_comparison.get('classification')!='QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED' or not same_content(prior_comparison.get('result',{}),config['prior_evaluation_result']) or not same_content(prior_comparison.get('physical_closure',{}),config['prior_evaluation_physical_closure']) or not same_content(prior_comparison.get('execution_acceptance',{}),config['prior_evaluation_acceptance']):raise RuntimeError('accepted prior held-out evaluation changed')
if training_accept.get('schema')!='qwen-granite-coverage-960-training-independent-acceptance/v1' or training_accept.get('approved') is not True or training_accept.get('verdict')!='ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE' or not same_content(training_accept.get('result',{}),config['training_result']) or not same_content(training_accept.get('physical_closure',{}),config['training_physical_closure']) or training_result.get('schema')!='qwen-granite-coverage-960-training-result/v1' or training_result.get('training_performed') is not True or training_result.get('evaluation_performed') is not False or training_result.get('dev_evaluation_performed') is not False or training_result.get('dev_source_values_loaded') is not False or training_result.get('operative_source_cases')!=960 or [training_result.get(k) for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[960,576,960,1536,960] or training_result.get('fresh_optimizer') is not True or training_result.get('optimizer_state_resumed') is not False or not same_content(training_result.get('endpoint_frozen',{}),config['endpoint_frozen']) or training_physical.get('schema')!='qwen-granite-coverage-960-training-physical-closure/v1' or training_physical.get('verdict')!='PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE' or training_physical.get('source_files_statted')!=960 or training_physical.get('dev_source_files_statted')!=0 or training_physical.get('source_files_rehashed')!=0 or training_physical.get('new_endpoint_files_rehashed')!=1 or training_physical.get('endpoint')!=config['extended_endpoint_01536_checkpoint'] or endpoint_frozen.get('schema')!='qwen-granite-coverage-960-training-endpoint-frozen/v1' or endpoint_frozen.get('evaluation_observed') is not False or [endpoint_frozen.get(k) for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[960,576,960,1536,960]:raise RuntimeError('extended endpoint not accepted before DEV execution')
source_manifest=read(pathlib.Path(config['source_manifest']['path']));source_records=source_manifest.get('records');source_by={x['case_id']:x for x in source_records or []};ordered=[x.get('case_id') for x in data.get('training_order',[])]+ids
flags(source_manifest,'source manifest')
if source_manifest.get('schema')!='qwen-granite-coverage-960-source-combined-manifest/v1' or not isinstance(source_records,list) or len(source_records)!=1024 or [x.get('case_id') for x in source_records]!=ordered or source_manifest.get('training_cases')!=960 or source_manifest.get('dev_cases')!=64 or len(source_by)!=1024 or set(source_by)!=set(ordered) or any(source_by[cid].get('study_split')!='candidate_validation' or source_by[cid].get('article_sha256')!=indexed[cid].get('article_sha256') for cid in ids):raise RuntimeError('source capture manifest changed')
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');end=read(attempt/'exit.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('result',result)):flags(row,label)
runrow=read(run/'RUN.json')
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit');exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','evaluations','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed',*FLAGS}
exact(result,result_keys,'result')
if dispatch.get('schema')!='qwen-granite-coverage-960-evaluation-dispatch/v1' or monitor.get('schema')!='qwen-granite-coverage-960-evaluation-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-coverage-960-evaluation-run/v1' or runrow.get('worker_id')!='gh200' or work.get('schema')!='qwen-granite-coverage-960-evaluation-work-complete/v1' or work.get('flags')!=FLAGS or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==end.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==end.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=1800 or launch.get('cublas_workspace_config')!=':4096:8' or any(end.get(k)!=launch.get(k) for k in launch) or end.get('returncode')!=0 or end.get('timed_out') is not False or end.get('child_reaped') is not True or end.get('signals_received')!=[] or end.get('signals_sent')!=[] or not same(work.get('result',{}),run/'result.json') or result.get('schema')!='qwen-granite-coverage-960-evaluation-result/v1' or result.get('evaluation_rows')!=128 or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('strict_zero') is not True or result.get('seeded_untrained_frozen') is not True or set(result.get('evaluations',{}))!=set(LABELS):raise RuntimeError('execution lifecycle/result changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']:raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists():raise RuntimeError('failure marker present')
if (attempt/'error.json').exists():raise RuntimeError('launcher failure marker present')
refs=read(run/'native/references.json');flags(refs,'native manifest');records=refs.get('records')
if refs.get('schema')!='qwen-granite-coverage-960-native-reference-manifest/v1' or not isinstance(records,list) or len(records)!=64 or refs.get('files')!=64 or [x.get('case_id') for x in records]!=ids or refs.get('bytes')!=sum(x['file']['bytes'] for x in records):raise RuntimeError('native manifest changed')
for index,(row,case) in enumerate(zip(records,cases)):
 if set(row)!={'case_id','file','target_ids_sha256','trace','execution_proof','shape','dtype'} or row['file']['path']!=str(run/f'native/{index:02d}.pt') or row.get('target_ids_sha256')!=case['render_checks']['granite']['target_ids']['sha256'] or row.get('shape')!=[1,64,49159] or row.get('dtype')!='torch.float32':raise RuntimeError('native reference row changed')
 target=case['render_checks']['granite'];trace=row.get('trace');proof=row.get('execution_proof')
 if not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict):raise RuntimeError('native full-reference proof changed')
 event=trace[0];consumed=proof.get('consumed_input_ids');targets=proof.get('target_ids');prefix_count=target['prefix_ids']['count']
 if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=prefix_count+64 or len(targets)!=64 or consumed[prefix_count+1:]!=targets[:-1] or canonical(consumed[:prefix_count])!=target['prefix_ids']['sha256'] or canonical(consumed[prefix_count:]+[targets[-1]])!=target['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or event.get('input_ids_sha256')!=proof.get('input_ids_sha256') or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target['target_ids']['sha256'] or row['target_ids_sha256']!=target['target_ids']['sha256'] or event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!='frozen_native_full' or event.get('cache_present') is not False or event.get('used_native_prefix') is not True or proof.get('execution_kind')!='native_full':raise RuntimeError('native full-reference proof changed')
freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');flags(freeze,'native freeze')
exact(freeze,{'schema','manifest','cases','bytes','candidate_evaluation_observed',*FLAGS},'native freeze')
if freeze.get('schema')!='qwen-granite-coverage-960-native-references-frozen/v1' or freeze.get('cases')!=64 or freeze.get('bytes')!=refs['bytes'] or freeze.get('candidate_evaluation_observed') is not False or not same(freeze.get('manifest',{}),run/'native/references.json'):raise RuntimeError('native freeze changed')
if not same(result.get('native_references',{}),run/'native/references.json') or not same(result.get('native_references_frozen',{}),run/'native/NATIVE-REFERENCES-FROZEN.json'):raise RuntimeError('native result bindings changed')
for label in LABELS:
 evidence=result['evaluations'][label];path=run/f'evaluation/{label}-measurements.jsonl';rows=lines(path)
 exact(evidence,{'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS},label+' evidence');flags(evidence,label+' evidence')
 if evidence.get('label')!=label or evidence.get('rows')!=64 or evidence.get('case_ids')!=ids or evidence.get('adapter_frozen') is not True or not finite(evidence.get('evaluation_seconds')) or evidence.get('evaluation_seconds')<=0 or not same(evidence.get('measurements',{}),path) or [x.get('case_id') for x in rows]!=ids:raise RuntimeError(label+' evidence changed')
 before=read(run/f'evaluation/{label}-adapter-before.json');after=read(run/f'evaluation/{label}-adapter-after.json');accepted=read(pathlib.Path(config[f'{label}_metadata']['path']))
 if before!=after or before!=accepted.get('adapter_manifest') or not same(evidence.get('adapter_before',{}),run/f'evaluation/{label}-adapter-before.json') or not same(evidence.get('adapter_after',{}),run/f'evaluation/{label}-adapter-after.json'):raise RuntimeError(label+' adapter changed')
 for row,case in zip(rows,cases):
  exact(row,{'case_id','article_sha256','bucket','parity','arms',*FLAGS},'measurement');flags(row,'measurement');parity=row.get('parity',{})
  if row.get('case_id')!=case.get('id') or row.get('article_sha256')!=case.get('article_sha256') or row.get('bucket')!=case.get('prefix_bucket') or set(row.get('arms',{}))!=ARMS or set(parity)!={'passed','kl','nll_delta','argmax_matches'} or parity.get('passed') is not True or not finite(parity.get('kl')) or not finite(parity.get('nll_delta')) or abs(parity['kl'])>1e-5 or abs(parity['nll_delta'])>1e-4 or type(parity.get('argmax_matches')) is not int or parity.get('argmax_matches')!=64:raise RuntimeError('measurement identity/parity changed')
  for name,arm in row['arms'].items():
   exact(arm,{'kl','nll_delta','evidence'},'measurement arm')
   if not finite(arm.get('kl')) or arm['kl'] < -1e-5 or not finite(arm.get('nll_delta')):raise RuntimeError('measurement score changed')
   ev=arm.get('evidence',{});proof=ev.get('suffix_proof',{});trace=ev.get('suffix_trace',[]);target_check=case['render_checks']['granite'];consumed=proof.get('consumed_input_ids') if isinstance(proof,dict) else None;targets=proof.get('target_ids') if isinstance(proof,dict) else None
   if not isinstance(consumed,list) or not isinstance(targets,list) or len(consumed)!=64 or len(targets)!=64 or consumed[1:]!=targets[:-1] or canonical(consumed+[targets[-1]])!=target_check['continuation_ids']['sha256'] or proof.get('input_ids_sha256')!=canonical([consumed]) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target_check['target_ids']['sha256'] or proof.get('execution_kind')!='cached_suffix' or proof.get('scored_tokens')!=64 or not isinstance(trace,list) or len(trace)!=1 or trace[0].get('input_ids_sha256')!=proof.get('input_ids_sha256') or trace[0].get('process_id')!=launch['pid'] or trace[0].get('model_id')!='granite' or trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or trace[0].get('purpose')!=name or trace[0].get('cache_present') is not True or trace[0].get('prefix_tokens_forwarded')!=0 or trace[0].get('used_native_prefix') is not False:raise RuntimeError('source-only suffix proof changed')
   control=ev.get('control_proof',{});cid=row['case_id'];did=donors[cid]
   if name=='native_cached':
    prefix=ev.get('prefix_proof');prefix_trace=ev.get('prefix_trace');reference=next(x for x in refs['records'] if x['case_id']==row['case_id']);prefix_check=case['render_checks']['granite']['prefix_ids'];prefix_consumed=prefix.get('consumed_input_ids') if isinstance(prefix,dict) else None
    if ev.get('frozen_native_reference')!=reference['file'] or set(prefix or {})!={'input_tokens','consumed_input_ids','input_ids_sha256','resulting_cache_tokens'} or not isinstance(prefix_consumed,list) or prefix.get('input_tokens')!=prefix_check['count'] or prefix.get('resulting_cache_tokens')!=prefix_check['count'] or canonical(prefix_consumed)!=prefix_check['sha256'] or prefix.get('input_ids_sha256')!=canonical([prefix_consumed]) or not isinstance(prefix_trace,list) or len(prefix_trace)!=1 or prefix_trace[0].get('process_id')!=launch['pid'] or prefix_trace[0].get('model_id')!='granite' or prefix_trace[0].get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or prefix_trace[0].get('purpose')!='native_prefix' or prefix_trace[0].get('cache_present') is not False or prefix_trace[0].get('used_native_prefix') is not True or prefix_trace[0].get('generated_native_prefix') is not True or prefix_trace[0].get('input_ids_sha256')!=prefix.get('input_ids_sha256'):raise RuntimeError('native cached proof changed')
   if name=='mapped_correct_source' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('correct source changed')
   if name=='physical_source_zero' and (ev.get('source_case_id')!=cid or control.get('control')!='physical_pre_adapter_source_zero' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid or control.get('nonzero_values')!=0 or control.get('applied_before_adapter') is not True):raise RuntimeError('physical source-zero changed')
   if name=='within_bucket_wrong_source':
    source=source_by[did];correct=source_by[cid];method='identity_clone' if source['shape'][1]==correct['shape'][1] else 'linear_interpolate_align_corners_false'
    if ev.get('source_case_id')!=did or control.get('control')!='mismatched_shuffled_source' or control.get('source_case_id')!=did or control.get('wrong_source_case_id')!=did or control.get('recipient_case_id')!=cid or control.get('alignment_geometry_case_id')!=cid or control.get('source_shape')!=source['shape'] or control.get('result_shape')!=[source['shape'][0],correct['shape'][1],source['shape'][2]] or control.get('source_tokens')!=source['shape'][1] or control.get('target_source_tokens')!=correct['shape'][1] or control.get('dtype')!='float32' or control.get('method')!=method or control.get('align_corners')!=(False if method.startswith('linear_') else None) or control.get('input_mutated') is not False:raise RuntimeError('wrong source changed')
   if name=='seeded_untrained' and (ev.get('source_case_id')!=cid or control.get('control')!='correct_source' or control.get('source_case_id')!=cid or control.get('recipient_case_id')!=cid):raise RuntimeError('seeded source changed')
seeded_before=read(run/'evaluation/seeded-untrained-before.json');seeded_after=read(run/'evaluation/seeded-untrained-after.json');accepted_seed=read(pathlib.Path(config['seeded_untrained_metadata']['path'])).get('adapter_manifest')
if seeded_before!=seeded_after or manifest_content(seeded_before,'seeded before','cuda')!=manifest_content(accepted_seed,'accepted seeded','cpu') or result.get('seeded_untrained_frozen') is not True or not same(result.get('seeded_untrained_before',{}),run/'evaluation/seeded-untrained-before.json') or not same(result.get('seeded_untrained_after',{}),run/'evaluation/seeded-untrained-after.json'):raise RuntimeError('seeded control changed')
model_before=read(run/'model-before.json');model_after=read(run/'model-after.json')
if model_before!=model_after or model_before!=read(pathlib.Path(config['accepted_target_model_manifest']['path'])) or not same(result.get('model_before',{}),run/'model-before.json') or not same(result.get('model_after',{}),run/'model-after.json'):raise RuntimeError('recipient model changed')
cleanup=read(run/'cleanup.json')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True} or not same(result.get('cleanup',{}),run/'cleanup.json') or not same(result.get('resources',{}),run/'resources.jsonl'):raise RuntimeError('strict-zero cleanup changed')
checkpoint=read(run/'checkpoint-identities.json');flags(checkpoint,'checkpoint identities');names={'current_endpoint_00576_checkpoint','extended_endpoint_01536_checkpoint','seeded_untrained_checkpoint'}
if checkpoint.get('schema')!='qwen-granite-coverage-960-evaluation-checkpoint-identities/v1' or checkpoint.get('before')!=checkpoint.get('after') or checkpoint.get('unchanged') is not True or set(checkpoint.get('before',{}))!=names:raise RuntimeError('checkpoint identities changed')
for metadata_key,checkpoint_key,schema,label,step in (('current_endpoint_00576_metadata','current_endpoint_00576_checkpoint','qwen-granite-coverage-extension-training-checkpoint/v1','endpoint-00576',576),('extended_endpoint_01536_metadata','extended_endpoint_01536_checkpoint','qwen-granite-coverage-960-training-checkpoint/v1','endpoint-01536',1536),('seeded_untrained_metadata','seeded_untrained_checkpoint','qwen-granite-adapter-fit-checkpoint/v1','seeded-untrained',0)):
 metadata=read(pathlib.Path(config[metadata_key]['path']));flags(metadata,metadata_key)
 if metadata.get('schema')!=schema or metadata.get('label')!=label or metadata.get('step')!=step or metadata.get('checkpoint')!=config[checkpoint_key] or metadata.get('dimensions')!=DIM or metadata.get('mapping')!='normalized_depth' or metadata.get('seed')!=2026100222 or metadata.get('objective')!='pure_kl':raise RuntimeError(metadata_key+' changed')
 expected={576:[64,512,576,512],1536:[576,960,1536,960]}.get(step)
 if expected is not None and ([metadata.get(k) for k in ('prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=expected or metadata.get('fresh_optimizer') is not True or metadata.get('optimizer_state_resumed') is not False):raise RuntimeError('endpoint optimizer lineage changed')
checkpoint_anchor=read(pathlib.Path(config['checkpoint_stat_identities']['path']));anchor_rows=checkpoint_anchor.get('files')
if checkpoint_anchor.get('schema')!='qwen-granite-coverage-960-evaluation-checkpoint-stat-anchors/v1' or checkpoint_anchor.get('training_physical_closure_sha256')!=config['training_physical_closure']['sha256'] or checkpoint_anchor.get('fit_physical_closure_sha256')!=config['fit_physical_closure']['sha256'] or checkpoint_anchor.get('historical_files_hashed')!=0 or not isinstance(anchor_rows,list) or len(anchor_rows)!=3 or [row.get('path') for row in anchor_rows]!=[config[name]['path'] for name in ('current_endpoint_00576_checkpoint','extended_endpoint_01536_checkpoint','seeded_untrained_checkpoint')]:raise RuntimeError('checkpoint stat anchor changed')
anchor_by={row['path']:row for row in anchor_rows}
for name in names:
 if checkpoint['before'][name]!=anchor_by[config[name]['path']]:raise RuntimeError('checkpoint stat differs from pre-evaluation anchor')
if checkpoint['before']['current_endpoint_00576_checkpoint']!=prior_physical.get('endpoint_stat') or checkpoint['before']['extended_endpoint_01536_checkpoint']!=training_physical.get('endpoint_stat') or checkpoint['before']['seeded_untrained_checkpoint']!=training_physical.get('seeded_control_stat'):raise RuntimeError('checkpoint stat differs from accepted training closure')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','deterministic_algorithms','cuda_visible_devices','cublas_workspace_config','matmul_allow_tf32','cudnn_allow_tf32',*FLAGS},'runtime controls')
if controls['schema']!='qwen-granite-coverage-960-evaluation-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False:raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
if admission.get('schema')!='qwen-granite-coverage-960-evaluation-admission/v1' or set(admission.get('gpu',{}))!={'uuid','free_bytes','total_bytes'} or admission.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or any(type(admission['gpu'].get(k)) is not int for k in ('free_bytes','total_bytes')) or admission['gpu']['free_bytes']<CUDA['minimum_free_bytes'] or set(admission.get('host_memory',{}))!={'available_bytes','process_rss_bytes'} or any(type(admission['host_memory'].get(k)) is not int for k in ('available_bytes','process_rss_bytes')) or admission['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or admission['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or type(admission.get('free_disk_bytes')) is not int or admission['free_disk_bytes']<sum(config['tensor_budget'].values()) or not finite(admission.get('unix')):raise RuntimeError('admission changed')
admission_processes=admission.get('processes',[])
if not isinstance(admission_processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in admission_processes):raise RuntimeError('admission process row changed')
admission_owners={item['pid'] for item in admission_processes}
if admission_owners or admission_processes!=CUDA['external_owner_baseline'] or admission.get('own_bytes')!=0 or admission.get('own_bytes',CUDA['process_ceiling_bytes']+1)>CUDA['process_ceiling_bytes']:raise RuntimeError('admission owners changed')
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'native-reference-{i}' for i in range(1,65)],'native-references-frozen','candidate-current_endpoint_00576-loaded',*[f'case-current_endpoint_00576-{i}' for i in range(1,65)],'candidate-current_endpoint_00576-complete','candidate-extended_endpoint_01536-loaded',*[f'case-extended_endpoint_01536-{i}' for i in range(1,65)],'candidate-extended_endpoint_01536-complete','completed']
if [r.get('stage') for r in resources]!=stages:raise RuntimeError('resource stages changed')
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 processes=row['processes']
 if not isinstance(processes,list) or any(not isinstance(item,dict) or set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or type(item['used_bytes']) is not int or item['used_bytes']<0 for item in processes):raise RuntimeError('resource process row changed')
 if {item['pid'] for item in processes}!={launch['pid']} or len(processes)!=1 or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid']):raise RuntimeError('resource owner isolation changed')
 if set(row.get('gpu',{}))!={'uuid','free_bytes','total_bytes'} or row.get('gpu',{}).get('uuid')!=CUDA['gpu_uuid'] or any(type(row['gpu'].get(k)) is not int for k in ('free_bytes','total_bytes')) or set(row.get('host_memory',{}))!={'available_bytes','process_rss_bytes'} or any(type(row['host_memory'].get(k)) is not int for k in ('available_bytes','process_rss_bytes')) or row['host_memory']['available_bytes']<CUDA['minimum_host_available_bytes'] or row['host_memory']['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or type(row.get('free_disk_bytes')) is not int or row['free_disk_bytes']<CUDA['disk_reserve_bytes'] or type(row.get('own_bytes')) is not int or row['own_bytes']>CUDA['process_ceiling_bytes'] or any(type(row.get(k)) is not int or row[k]>CUDA['allocator_limit_bytes'] for k in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')) or not finite(row.get('unix')):raise RuntimeError('resource evidence changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}
if owners!=set(CUDA['external_owner_baseline']):raise RuntimeError('GPU owner closure changed')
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
flags(inventory,'tensor inventory');exact(inventory,{'schema','records','files','bytes',*FLAGS},'tensor inventory')
if inventory.get('schema')!='qwen-granite-coverage-960-evaluation-tensor-inventory/v1' or inventory.get('files')!=64 or inventory.get('records')!=[{'case_id':r['case_id'],'file':r['file']} for r in records] or inventory.get('bytes')!=refs['bytes'] or not same(result.get('tensor_inventory',{}),run/'tensor-inventory.json') or not same(result.get('checkpoint_identities',{}),run/'checkpoint-identities.json'):raise RuntimeError('tensor inventory metadata changed')
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/native/references.json','run-v1/native/NATIVE-REFERENCES-FROZEN.json','run-v1/evaluation/seeded-untrained-before.json','run-v1/evaluation/seeded-untrained-after.json',*[f'run-v1/evaluation/{label}-{name}.json' for label in LABELS for name in ('adapter-before','adapter-after')],*[f'run-v1/evaluation/{label}-measurements.jsonl' for label in LABELS]}
observed_metadata=set()
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':observed_metadata.add(str(path.relative_to(attempt)))
if observed_metadata!=expected_metadata:raise RuntimeError('unexpected metadata inventory')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats_before=[]
for cid in ids:
 observed_stat=stat(pathlib.Path(source_by[cid]['file']['path']))
 if observed_stat!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source stat changed')
 source_stats_before.append(observed_stat)
checkpoint_stats_before=[]
for name in ('current_endpoint_00576_checkpoint','extended_endpoint_01536_checkpoint','seeded_untrained_checkpoint'):
 observed_stat=stat(pathlib.Path(config[name]['path']))
 if observed_stat!=checkpoint['before'][name]:raise RuntimeError('checkpoint stat changed')
 checkpoint_stats_before.append(observed_stat)
native_bindings=[];native_stats=[]
for row in records:
 native_path=pathlib.Path(row['file']['path']);before=stat(native_path);observed_binding=bind(native_path);after=stat(native_path)
 if before!=after or observed_binding!=row['file'] or before['path']!=observed_binding['path'] or before['bytes']!=observed_binding['bytes']:raise RuntimeError('native tensor changed')
 native_bindings.append(observed_binding)
 native_stats.append(after)
if sum(x['bytes'] for x in native_bindings)!=refs['bytes'] or refs['bytes']>config['tensor_budget']['native_reference_bytes_maximum']:raise RuntimeError('native byte budget changed')
source_stats=[]
for cid,before in zip(ids,source_stats_before):
 after=stat(pathlib.Path(source_by[cid]['file']['path']))
 if before!=after or after!=source_by[cid]['stat_identity']:raise RuntimeError('DEV source changed during closure')
 source_stats.append(after)
checkpoint_stats=[]
for name,before in zip(('current_endpoint_00576_checkpoint','extended_endpoint_01536_checkpoint','seeded_untrained_checkpoint'),checkpoint_stats_before):
 after=stat(pathlib.Path(config[name]['path']))
 if before!=after or after!=checkpoint['after'][name] or after!=anchor_by[config[name]['path']]:raise RuntimeError('checkpoint changed during closure')
 checkpoint_stats.append(after)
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
if owners!=set(CUDA['external_owner_baseline']):raise RuntimeError('GPU owner closure changed after physical hash')
receipt={'schema':'qwen-granite-coverage-960-evaluation-physical-closure/v1','verdict':'PASS_COVERAGE_960_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(attempt/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':3,'checkpoint_stat_identities':checkpoint_stats,'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':refs['bytes'],'native_reference_bindings':native_bindings,'native_reference_stat_identities':native_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':CUDA['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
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
                "schema": "qwen-granite-coverage-960-evaluation-collector-error/v1",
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


def main() -> None:
    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    original_error_path = ROOT / "evaluation-collector-error-v1.json"
    error_path = ROOT / "evaluation-collector-recovery-v1-error.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation recovery output already exists")
    if original_error_path.is_symlink() or not original_error_path.is_file():
        raise ValueError("original collector failure evidence is missing")
    original_error = json.loads(original_error_path.read_bytes())
    if (
        sha256(original_error_path)
        != "402ec193c88ddb4ac874b73a5e8cfb4f41894ea49290a3a582caaa8e3f9b6d33"
        or original_error.get("schema")
        != "qwen-granite-coverage-960-evaluation-collector-error/v1"
        or original_error.get("collector_sha256")
        != "ed9bd33401487eca087c8fbbadb6320fe2fc1329f96d15cf0dd009d63e0a182b"
        or original_error.get("stderr_tail")
        != "Traceback (most recent call last):\n  File \"<string>\", line 77, in <module>\nNameError: name 'same_content' is not defined\n"
        or original_error.get("stdout_tail") != ""
        or original_error.get("returncode") != 1
        or any(original_error.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("original prehash collector failure changed")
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
            "gh200", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=600
        )
        payload = json.loads(response.stdout)
        receipt = payload.get("closure")
        transported = payload.get("files")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema")
            != "qwen-granite-coverage-960-evaluation-physical-closure/v1"
            or receipt.get("verdict")
            != "PASS_COVERAGE_960_EVALUATION_PHYSICAL_CLOSURE"
            or receipt.get("contains_tensors") is not False
            or receipt.get("prehash_metadata_validated") is not True
            or receipt.get("source_files_statted") != 64
            or receipt.get("historical_source_files_rehashed") != 0
            or receipt.get("checkpoint_files_statted") != 3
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
        receipt["recovery_of_prehashed_failure"] = {
            "path": str(original_error_path),
            "bytes": original_error_path.stat().st_size,
            "sha256": sha256(original_error_path),
        }
        receipt["original_collector_sha256"] = original_error["collector_sha256"]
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
