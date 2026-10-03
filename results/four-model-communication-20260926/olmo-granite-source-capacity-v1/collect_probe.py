"""Collect metadata once and independently close the source-capacity probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import operate  # noqa: E402


REMOTE_CHECK = r'''
import fcntl,hashlib,json,math,os,pathlib,stat,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/"code-v1"
parent=root/"attempt-v1"; run=parent/"run-v1"; config_path=code/"protocol-h100-v1.json"
FLAGS={"quality_certified":False,"qualification_allowed":False,"route_qualified":False,
       "promotion_allowed":False,"winner_selected":False}
def sha(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""): value.update(block)
    return value.hexdigest()
def bind(path): return {"path":str(path),"bytes":path.stat().st_size,"sha256":sha(path)}
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("not regular metadata: "+str(path))
    value=json.loads(path.read_bytes().decode("utf8"))
    if not isinstance(value,dict): raise RuntimeError("metadata is not an object: "+str(path))
    return value
def lines(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("not regular JSONL: "+str(path))
    return [json.loads(row) for row in path.read_bytes().decode("utf8").splitlines()]
def exact(value,keys,label):
    if set(value)!=set(keys): raise RuntimeError(label+" keys changed")
def false_flags(value,label):
    if any(value.get(key) is not expected for key,expected in FLAGS.items()):
        raise RuntimeError(label+" flags changed")
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
for name,want in installed.items():
    path=code/name
    if path.is_symlink() or not path.is_file() or sha(path)!=want: raise RuntimeError("installed file changed: "+name)
config=read(config_path)
if config.get("schema")!="olmo-granite-source-capacity-config/v1" or config.get("worker_id")!="h100":
    raise RuntimeError("config identity changed")
if config.get("flags")!=FLAGS or config.get("timeout_seconds")!=600: raise RuntimeError("config flags changed")
for value in (config.get("data"),config.get("manifest"),config.get("plan")):
    path=pathlib.Path(value["path"])
    if bind(path)!=value: raise RuntimeError("bound config input changed")
dispatch=read(parent/"dispatch.json"); monitor=read(parent/"monitor-launch.json")
launch=read(parent/"launch.json"); end=read(parent/"exit.json")
run_record=read(run/"RUN.json"); work=read(run/"WORK-COMPLETE.json"); result=read(run/"result.json")
for label,value in (("dispatch",dispatch),("monitor",monitor),("launch",launch),("exit",end),
                    ("RUN",run_record),("WORK",work),("result",result)):
    false_flags(value,label)
exact(dispatch,{"schema","monitor_pid","unix","config_sha256","output",*FLAGS},"dispatch")
exact(monitor,{*dispatch,"arguments"},"monitor")
exact(launch,{"pid","monitor_pid","started_unix","timeout_seconds","config_sha256",
              "cublas_workspace_config",*FLAGS},"launch")
exact(end,{*launch,"finished_unix","returncode","timed_out","signals_received","signals_sent",
           "child_reaped"},"exit")
exact(run_record,{"schema","pid","unix","config","runtime_versions",*FLAGS},"RUN")
exact(work,{"schema","pid","unix","config","result","strict_zero_cleanup",*FLAGS},"WORK")
config_sha=sha(config_path); remote_run=str(parent/"run-v1")
if (dispatch["schema"]!="olmo-granite-source-capacity-dispatch/v1"
    or monitor["schema"]!="olmo-granite-source-capacity-monitor-launch/v1"
    or not (dispatch["monitor_pid"]==monitor["monitor_pid"]==launch["monitor_pid"])
    or not (dispatch["config_sha256"]==monitor["config_sha256"]==launch["config_sha256"])
    or launch["config_sha256"]!=config_sha or dispatch["output"]!=remote_run
    or monitor["output"]!=remote_run or launch["timeout_seconds"]!=600
    or launch["cublas_workspace_config"]!=":4096:8" or end["returncode"]!=0
    or end["timed_out"] is not False or end["signals_received"]!=[] or end["signals_sent"]!=[]
    or end["child_reaped"] is not True or end["pid"]!=launch["pid"]
    or end["monitor_pid"]!=launch["monitor_pid"] or run_record["pid"]!=launch["pid"]
    or work["pid"]!=launch["pid"] or run_record["config"]!=bind(config_path)
    or work["config"]!=bind(config_path) or work["result"]!=bind(run/"result.json")
    or work["strict_zero_cleanup"] is not True
    or run_record["schema"]!="olmo-granite-source-capacity-run/v1"
    or work["schema"]!="olmo-granite-source-capacity-work-complete/v1"):
    raise RuntimeError("task lifecycle changed")
times=[dispatch["unix"],monitor["unix"],launch["started_unix"],run_record["unix"],work["unix"],end["finished_unix"]]
if any(not finite(value) or value<=0 for value in times) or launch["started_unix"]>run_record["unix"] or run_record["unix"]>work["unix"] or work["unix"]>end["finished_unix"]:
    raise RuntimeError("task chronology changed")
for name in ("FAILED.json","primary-error.json","cleanup-error.json"):
    if (run/name).exists(): raise RuntimeError("failure marker present: "+name)
for name in ("error.json",):
    if (parent/name).exists(): raise RuntimeError("launcher failure present")
result_keys={"schema","config","admission","model_before","measurements","resources","model_after",
             "projections","cleanup","runtime_controls","cases","all_case_gates_passed","storage_gate_passed",
             "runtime_gate_passed","feasible_for_route_planning","independent_acceptance_required",*FLAGS}
exact(result,result_keys,"result")
if (result["schema"]!="olmo-granite-source-capacity-result/v1" or result["config"]!=bind(config_path)
    or result["cases"]!=4 or result["all_case_gates_passed"] is not True
    or result["storage_gate_passed"] is not True or result["runtime_gate_passed"] is not True
    or result["feasible_for_route_planning"] is not True
    or result["independent_acceptance_required"] is not True):
    raise RuntimeError("result scope changed")
for name in ("admission","model-before","measurements","resources","model-after","projections","cleanup","runtime-controls"):
    key=name.replace("-","_")
    if result[key]!=bind(run/(name+(".jsonl" if name in {"measurements","resources"} else ".json"))):
        raise RuntimeError("result binding changed: "+name)
controls=read(run/"runtime-controls.json")
exact(controls,{"schema","seed","torch_initial_seed","cuda_initial_seed","deterministic_algorithms_enabled",
 "cublas_workspace_config","cuda_visible_devices","visible_device_count","active_device_index",
 "active_device_name","matmul_tf32_allowed","cudnn_tf32_allowed"},"runtime controls")
if (controls["schema"]!="olmo-granite-source-capacity-runtime-controls/v1" or controls["seed"]!=config["seed"]
    or controls["torch_initial_seed"]!=config["seed"] or controls["cuda_initial_seed"]!=config["seed"]
    or controls["deterministic_algorithms_enabled"] is not True
    or controls["cublas_workspace_config"]!=":4096:8"
    or controls["cuda_visible_devices"]!=config["cuda"]["gpu_uuid"]
    or controls["visible_device_count"]!=1 or controls["active_device_index"]!=0
    or not isinstance(controls["active_device_name"],str) or not controls["active_device_name"]
    or controls["matmul_tf32_allowed"] is not False or controls["cudnn_tf32_allowed"] is not False):
    raise RuntimeError("runtime controls changed")
admission=read(run/"admission.json")
exact(admission,{"schema","gpu","host_memory","processes","own_bytes","free_disk_bytes","unix"},"admission")
cuda=config["cuda"]
if (admission["schema"]!="olmo-granite-source-capacity-admission/v1"
    or admission["gpu"]["uuid"]!=cuda["gpu_uuid"] or admission["gpu"]["free_bytes"]<cuda["minimum_free_bytes"]
    or admission["host_memory"]["available_bytes"]<cuda["minimum_host_available_bytes"]
    or admission["host_memory"]["process_rss_bytes"]>cuda["process_rss_ceiling_bytes"]
    or admission["own_bytes"]>cuda["process_ceiling_bytes"] or admission["free_disk_bytes"]<cuda["disk_reserve_bytes"]
    or {row["pid"] for row in admission["processes"]}!={cuda["protected_pid"],launch["pid"]}
    or admission["own_bytes"]!=sum(row["used_bytes"] for row in admission["processes"] if row["pid"]==launch["pid"])):
    raise RuntimeError("admission changed")
before=read(run/"model-before.json"); after=read(run/"model-after.json")
if before!=after: raise RuntimeError("source model changed")
exact(before,{"tensor_count","finite","tensors","manifest_sha256"},"model manifest")
body={key:before[key] for key in ("tensor_count","finite","tensors")}
if (before["finite"] is not True or type(before["tensor_count"]) is not int
    or before["tensor_count"]!=len(before["tensors"]) or before["manifest_sha256"]!=canonical(body)):
    raise RuntimeError("source model manifest invalid")
for row in before["tensors"]:
    exact(row,{"name","shape","count","dtype","device","native_sha256","finite"},"model tensor")
    if row["dtype"]!="torch.float32" or row["device"]!="cuda" or row["finite"] is not True:
        raise RuntimeError("source execution domain changed")
measurements=lines(run/"measurements.jsonl"); resources=lines(run/"resources.jsonl")
data=read(pathlib.Path(config["data"]["path"])); all_cases=data["cases"]
training=[row for row in all_cases if row.get("split")=="train" and row.get("study_split")=="training"]
selected=[]
for bucket in ("approximately-256","approximately-512"):
    rows=sorted((row for row in training if row.get("prefix_bucket")==bucket),
        key=lambda row:(row["render_checks"]["olmo2"]["prefix_tokens"],row["article_sha256"],row["id"]))
    selected.extend((rows[0],rows[-1]))
if len(all_cases)!=2112 or len(training)!=2048 or len(measurements)!=4: raise RuntimeError("case inventory changed")
thresholds=config["thresholds"]; byte_rates=[]; second_rates=[]
measurement_keys={"schema","case_id","article_sha256","prefix_bucket","prefix_tokens",
 "continuation_tokens","scored_tokens","prefix_ids_sha256","continuation_ids_sha256",
 "target_ids_sha256","geometry","content_nbytes","timing_seconds","roundtrip","repeat_prefix",
 "repeat_full_logits_bit_identical","native_cached","reconstructed_cached","traces","gates","passed"}
score_keys={"native_nll","arm_nll","nll_delta","kl_native_to_arm","scored_tokens","vocab_size",
            "target_ids_sha256","argmax_matches","logits_bit_identical"}
for observed,case,declared in zip(measurements,selected,config["cases"],strict=True):
    exact(observed,measurement_keys,"measurement")
    render=case["render_checks"]["olmo2"]
    if (observed["schema"]!="olmo-granite-source-capacity-case/v1" or observed["case_id"]!=case["id"]
        or observed["article_sha256"]!=case["article_sha256"] or observed["prefix_bucket"]!=case["prefix_bucket"]
        or observed["prefix_tokens"]!=render["prefix_tokens"] or observed["continuation_tokens"]!=65
        or observed["scored_tokens"]!=64 or observed["prefix_ids_sha256"]!=render["prefix_ids"]["sha256"]
        or observed["continuation_ids_sha256"]!=render["continuation_ids"]["sha256"]
        or observed["target_ids_sha256"]!=render["target_ids"]["sha256"]
        or declared["case_id"]!=case["id"] or declared["target_ids_sha256"]!=observed["target_ids_sha256"]):
        raise RuntimeError("measurement provenance changed")
    traces=observed["traces"]
    purposes=("native_full","native_full_repeat","native_prefix","native_prefix_repeat",
              "native_cached","reconstructed_cached")
    if set(traces)!=set(purposes): raise RuntimeError("trace arm inventory changed")
    prefix_ids=None; continuation_ids=None; target_ids=None
    raw_keys={"model_id","process_id","model_artifacts_sha256","input_tokens","input_ids_sha256",
              "cache_present","cache_seq_length","prefix_tokens_forwarded","used_native_prefix",
              "generated_native_prefix","purpose"}
    for purpose in purposes:
        bundle=traces[purpose]; exact(bundle,{"raw","validated"},"trace bundle")
        if not isinstance(bundle["raw"],list) or len(bundle["raw"])!=1: raise RuntimeError("raw trace count changed")
        raw=bundle["raw"][0]; exact(raw,raw_keys,"raw trace")
        if (raw["model_id"]!="olmo2" or raw["process_id"]!=launch["pid"]
            or raw["model_artifacts_sha256"]!=config["model"]["artifact_manifest_sha256"]
            or raw["purpose"]!=purpose.replace("_","-")): raise RuntimeError("raw trace identity changed")
        validated=bundle["validated"]
        if purpose in {"native_prefix","native_prefix_repeat"}:
            exact(validated,{"input_tokens","consumed_input_ids","input_ids_sha256","resulting_cache_tokens"},
                  "prefill validation")
            values=validated["consumed_input_ids"]
            if prefix_ids is None: prefix_ids=values
            if (values!=prefix_ids or len(values)!=observed["prefix_tokens"]
                or canonical(values)!=observed["prefix_ids_sha256"]
                or validated["input_tokens"]!=len(values) or validated["resulting_cache_tokens"]!=len(values)
                or validated["input_ids_sha256"]!=canonical([values])
                or raw["input_tokens"]!=len(values) or raw["input_ids_sha256"]!=canonical([values])
                or raw["cache_present"] is not False or raw["cache_seq_length"]!=0
                or raw["prefix_tokens_forwarded"]!=len(values) or raw["used_native_prefix"] is not True
                or raw["generated_native_prefix"] is not True): raise RuntimeError("prefill trace changed")
        else:
            exact(validated,{"execution_kind","prefix_tokens","cache_tokens_consumed","input_tokens",
                  "consumed_input_ids","input_ids_sha256","target_ids","target_ids_sha256","scored_tokens"},
                  "execution validation")
            values=validated["consumed_input_ids"]; targets=validated["target_ids"]
            if target_ids is None: target_ids=targets
            if (targets!=target_ids or len(targets)!=64 or canonical(targets)!=observed["target_ids_sha256"]
                or validated["target_ids_sha256"]!=canonical([targets]) or validated["scored_tokens"]!=64
                or validated["prefix_tokens"]!=observed["prefix_tokens"]
                or validated["input_tokens"]!=len(values) or validated["input_ids_sha256"]!=canonical([values])
                or raw["input_tokens"]!=len(values) or raw["input_ids_sha256"]!=canonical([values])):
                raise RuntimeError("execution token proof changed")
            if purpose in {"native_full","native_full_repeat"}:
                if (validated["execution_kind"]!="native_full" or validated["cache_tokens_consumed"]!=0
                    or len(values)!=observed["prefix_tokens"]+64
                    or canonical(values[:observed["prefix_tokens"]])!=observed["prefix_ids_sha256"]
                    or raw["cache_present"] is not False or raw["cache_seq_length"]!=0
                    or raw["prefix_tokens_forwarded"]!=observed["prefix_tokens"]
                    or raw["used_native_prefix"] is not True or raw["generated_native_prefix"] is not True):
                    raise RuntimeError("native-full trace changed")
                suffix=values[observed["prefix_tokens"]:]
                if continuation_ids is None: continuation_ids=[suffix[0],*targets]
                if suffix!=continuation_ids[:-1]: raise RuntimeError("native-full continuation IDs changed")
            else:
                if (validated["execution_kind"]!="cached_suffix"
                    or validated["cache_tokens_consumed"]!=observed["prefix_tokens"] or len(values)!=64
                    or raw["cache_present"] is not True or raw["cache_seq_length"]!=observed["prefix_tokens"]
                    or raw["prefix_tokens_forwarded"]!=0 or raw["used_native_prefix"] is not False
                    or raw["generated_native_prefix"] is not False): raise RuntimeError("cached trace changed")
                if continuation_ids is None: continuation_ids=[values[0],*targets]
                if values!=continuation_ids[:-1]: raise RuntimeError("cached continuation IDs changed")
    if (continuation_ids is None or len(continuation_ids)!=65
        or canonical(continuation_ids)!=observed["continuation_ids_sha256"]):
        raise RuntimeError("continuation trace provenance changed")
    geometry=observed["geometry"]
    exact(geometry,{"layers","kv_heads","head_dim","content_shape"},"geometry")
    expected_bytes=geometry["layers"]*observed["prefix_tokens"]*2*geometry["kv_heads"]*geometry["head_dim"]*4
    if (observed["content_nbytes"]!=expected_bytes
        or math.prod(geometry["content_shape"])*4!=observed["content_nbytes"]):
        raise RuntimeError("content byte geometry changed")
    if measurements.index(observed)>0 and {
        key:geometry[key] for key in ("layers","kv_heads","head_dim")
    }!={key:measurements[0]["geometry"][key] for key in ("layers","kv_heads","head_dim")}:
        raise RuntimeError("model geometry differs across cases")
    byte_rates.append(observed["content_nbytes"]/observed["prefix_tokens"])
    timing=observed["timing_seconds"]
    exact(timing,{"native_full","capture","conversion","cpu_copy"},"timing")
    if any(not finite(value) or value<0 for value in timing.values()): raise RuntimeError("timing changed")
    second_rates.append((timing["capture"]+timing["conversion"]+timing["cpu_copy"])/observed["prefix_tokens"])
    layers=observed["roundtrip"]["layers"]
    if observed["roundtrip"].get("all_finite") is not True or len(layers)!=geometry["layers"]:
        raise RuntimeError("roundtrip inventory changed")
    roundtrip_pass=True
    for index,row in enumerate(layers):
        exact(row,{"layer","key_difference_rms","key_nrmse","key_maximum_absolute_error",
                   "key_reference_rms","key_maximum_absolute_error_to_reference_rms",
                   "zero_reference_exact","value_bit_identical"},"roundtrip layer")
        values=[row[key] for key in ("key_difference_rms","key_nrmse","key_maximum_absolute_error",
                                      "key_reference_rms","key_maximum_absolute_error_to_reference_rms")]
        if row["layer"]!=index or any(not finite(value) or value<0 for value in values):
            raise RuntimeError("roundtrip scalar changed")
        denominator=max(row["key_reference_rms"],1e-12)
        if (not math.isclose(row["key_nrmse"],row["key_difference_rms"]/denominator,rel_tol=0,abs_tol=1e-12)
            or not math.isclose(row["key_maximum_absolute_error_to_reference_rms"],
                                row["key_maximum_absolute_error"]/denominator,rel_tol=0,abs_tol=1e-12)):
            raise RuntimeError("roundtrip arithmetic changed")
        if row["key_reference_rms"]==0 and row["zero_reference_exact"] is not True:
            raise RuntimeError("zero-reference equality changed")
        roundtrip_pass &= (row["key_nrmse"]<=thresholds["roundtrip_key_nrmse_maximum"]
            and row["key_maximum_absolute_error_to_reference_rms"]<=thresholds["roundtrip_key_maximum_absolute_error_to_reference_rms_maximum"]
            and row["zero_reference_exact"] is True and row["value_bit_identical"] is True)
    repeat=observed["repeat_prefix"]
    if repeat.get("all_bit_identical") is not True or len(repeat.get("layers",[]))!=geometry["layers"]:
        raise RuntimeError("repeat-prefix changed")
    if any(row!={"layer":index,"key_bit_identical":True,"value_bit_identical":True}
           for index,row in enumerate(repeat["layers"])): raise RuntimeError("repeat layer changed")
    continuation=True
    for arm_name in ("native_cached","reconstructed_cached"):
        arm=observed[arm_name]; exact(arm,score_keys,"continuation score")
        if any(not finite(arm[key]) for key in ("native_nll","arm_nll","nll_delta","kl_native_to_arm")):
            raise RuntimeError("continuation scalar changed")
        if (not math.isclose(arm["nll_delta"],arm["arm_nll"]-arm["native_nll"],rel_tol=0,abs_tol=1e-5)
            or arm["scored_tokens"]!=64 or arm["target_ids_sha256"]!=canonical([target_ids])
            or arm["argmax_matches"]!=64 or type(arm["logits_bit_identical"]) is not bool or arm["kl_native_to_arm"]>thresholds["continuation_mean_kl_maximum"]
            or abs(arm["nll_delta"])>thresholds["continuation_absolute_mean_target_nll_delta_maximum"]):
            continuation=False
    gates={"roundtrip":roundtrip_pass,"continuation":continuation,
           "repeat_prefix":repeat["all_bit_identical"] is True,
           "repeat_full":observed["repeat_full_logits_bit_identical"] is True}
    if observed["gates"]!=gates or observed["passed"] is not all(gates.values()):
        raise RuntimeError("case gate replay changed")
stages=["model-loaded",*[f"case-{index}-complete" for index in range(1,5)]]
if len(resources)!=5 or [row.get("stage") for row in resources]!=stages: raise RuntimeError("resource stages changed")
for row in resources:
    exact(row,{"stage","gpu","host_memory","processes","own_bytes","free_disk_bytes","unix",
               "allocated_bytes","reserved_bytes","peak_reserved_bytes","peak_allocated_bytes"},"resource")
    ints=[row[key] for key in ("own_bytes","free_disk_bytes","allocated_bytes","reserved_bytes",
                               "peak_reserved_bytes","peak_allocated_bytes")]
    if (any(type(value) is not int or value<0 for value in ints)
        or row["own_bytes"]>cuda["process_ceiling_bytes"]
        or row["host_memory"]["process_rss_bytes"]>cuda["process_rss_ceiling_bytes"]
        or row["peak_reserved_bytes"]>cuda["allocator_limit_bytes"]
        or row["peak_allocated_bytes"]>cuda["allocator_limit_bytes"]
        or cuda["protected_pid"] not in {item["pid"] for item in row["processes"]}
        or any(item["pid"] not in {cuda["protected_pid"],launch["pid"]} for item in row["processes"])):
        raise RuntimeError("resource cap changed")
projection=read(run/"projections.json")
projection_keys={"cohort_cases","observed_prefix_token_sum","inventory_scope","model_load_seconds",
 "measured_bytes_per_token_maximum","measured_seconds_per_token_maximum","projected_storage_bytes",
 "conservative_all_prefix_storage_bytes","current_free_disk_bytes","disk_reserve_bytes",
 "projected_runtime_seconds","maximum_runtime_seconds","storage_gate_passed","runtime_gate_passed"}
exact(projection,projection_keys,"projection")
prefix_sum=sum(row["render_checks"]["olmo2"]["prefix_tokens"] for row in all_cases)
rules=config["projections"]; byte_rate=max(byte_rates); second_rate=max(second_rates)
projected=math.ceil(prefix_sum*byte_rate*rules["serialization_allowance"])
conservative=math.ceil(rules["cohort_cases"]*rules["maximum_prefix_tokens"]*byte_rate*rules["serialization_allowance"])
runtime=projection["model_load_seconds"]+2*second_rate*rules["cohort_cases"]*rules["maximum_prefix_tokens"]
if (projection["cohort_cases"]!=2112 or projection["observed_prefix_token_sum"]!=prefix_sum
    or projection["inventory_scope"]!="capacity-reference-only-2048TRAIN-plus-64DEV-no-future-use-authorized"
    or projection["measured_bytes_per_token_maximum"]!=byte_rate
    or not math.isclose(projection["measured_seconds_per_token_maximum"],second_rate,rel_tol=0,abs_tol=1e-12)
    or projection["projected_storage_bytes"]!=projected
    or projection["conservative_all_prefix_storage_bytes"]!=conservative
    or not math.isclose(projection["projected_runtime_seconds"],runtime,rel_tol=0,abs_tol=1e-9)
    or projection["storage_gate_passed"] is not (conservative+rules["disk_reserve_bytes"]<=projection["current_free_disk_bytes"])
    or projection["runtime_gate_passed"] is not (runtime<=rules["maximum_seconds"])):
    raise RuntimeError("projection replay changed")
cleanup=read(run/"cleanup.json")
if cleanup!={"allocated_bytes":0,"reserved_bytes":0,"strict_zero":True}: raise RuntimeError("cleanup changed")
pids={launch["pid"],launch["monitor_pid"]}
if len(pids)!=2 or any(pathlib.Path("/proc",str(pid)).exists() for pid in pids): raise RuntimeError("task still alive")
with pathlib.Path(config["lock"]["path"]).open("r") as lock:
    value=os.fstat(lock.fileno())
    if (value.st_dev,value.st_ino)!=(config["lock"]["device"],config["lock"]["inode"]): raise RuntimeError("lock changed")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"],text=True,timeout=15)
owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip()
        for parts in [line.split(",")] if parts[0].strip()==cuda["gpu_uuid"]}
if owners!={cuda["protected_pid"]}: raise RuntimeError("GPU owner closure changed")
files={};bindings={}
for path in sorted(parent.rglob("*")):
    if path.is_symlink(): raise RuntimeError("symlink in output")
    if path.is_file():
        if path.suffix not in {".json",".jsonl",".log"}: raise RuntimeError("unexpected nonmetadata output")
        name=str(path.relative_to(parent)); payload=path.read_bytes(); files[name]=payload.decode("utf8"); bindings[name]=bind(path)
expected={"dispatch.json","monitor-launch.json","monitor.log","launch.json","run.log","exit.json",
 "run-v1/RUN.json","run-v1/admission.json","run-v1/model-before.json","run-v1/measurements.jsonl",
 "run-v1/resources.jsonl","run-v1/model-after.json","run-v1/projections.json","run-v1/cleanup.json",
 "run-v1/runtime-controls.json",
 "run-v1/result.json","run-v1/WORK-COMPLETE.json"}
if set(files)!=expected or sum(value["bytes"] for value in bindings.values())>64*1024*1024:
    raise RuntimeError("metadata inventory changed")
receipt={"schema":"olmo-granite-source-capacity-physical-closure/v1",
 "verdict":"PASS_SOURCE_CAPACITY_PHYSICAL_CLOSURE","unix":time.time(),"config":bind(config_path),
 "result":bind(run/"result.json"),"work":bind(run/"WORK-COMPLETE.json"),"exit":bind(parent/"exit.json"),
 "installed":installed,"cases_verified":4,"cohort_cases_capacity_reference":2112,
 "tensor_files_rehashed":0,"task_pids_absent":sorted(pids),"original_lock_released":True,
 "protected_pid_present":cuda["protected_pid"],"strict_zero_cleanup":True,
 "feasible_for_route_planning":result["feasible_for_route_planning"],
 "independent_acceptance_required":True,"contains_tensors":False,"files":bindings,**FLAGS}
print(json.dumps({"files":files,"closure":receipt},sort_keys=True))
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    destination = ROOT / "retrieved-v1"
    receipt_path = ROOT / "physical-closure-v1.json"
    if destination.exists() or receipt_path.exists():
        raise FileExistsError("probe metadata or closure already exists")
    manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest file inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    response = operate.transport()._remote_python(
        "h100", REMOTE_CHECK, [str(operate.REMOTE), json.dumps(installed)], timeout=120
    )
    payload = json.loads(response.stdout)
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf8")
        expected = payload["closure"]["files"][name]
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(data)
    receipt = payload["closure"]
    receipt["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"verdict":receipt["verdict"],"files":len(receipt["files"])},sort_keys=True))


if __name__ == "__main__":
    main()
