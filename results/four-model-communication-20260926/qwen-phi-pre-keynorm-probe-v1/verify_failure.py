"""Verify the preserved native-KeyNorm source-feature failure, read-only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import operate
from verify_completion import _publish


EXPECTED_PROTOCOL_SHA256 = (
    "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d"
)

REMOTE_CHECK = r'''
import fcntl, hashlib, json, math, os, pathlib, stat, subprocess, sys, time
root=pathlib.Path(sys.argv[1]); wanted=sys.argv[2]
FLAGS={"quality_certified":False,"qualification_allowed":False,"route_qualified":False,
       "promotion_allowed":False,"winner_selected":False}
SCHEMA="qwen-phi-pre-keynorm-probe-result/v1"
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("metadata not regular: "+str(path))
    value=json.loads(path.read_text())
    if not isinstance(value,dict): raise RuntimeError("metadata not object: "+str(path))
    return value
def sha(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""): value.update(block)
    return value.hexdigest()
def binding(path): return {"path":str(path),"bytes":path.stat().st_size,"sha256":sha(path)}
def exact(value,keys,label):
    if set(value)!=set(keys): raise RuntimeError(label+" keys changed")
def false_flags(value,label):
    if any(value.get(key) is not expected for key,expected in FLAGS.items()):
        raise RuntimeError(label+" flags changed")
def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
protocol=root/"code-v1/protocol-gh200-v1.json"
if sha(protocol)!=wanted: raise RuntimeError("protocol changed")
p=read(protocol); parent=pathlib.Path(p["output_root"]); run=parent/"run-v1"
if parent!=root/"attempt-v1/gh200": raise RuntimeError("output scope changed")
dispatch=read(parent/"dispatch.json"); monitor=read(parent/"monitor-launch.json")
launch=read(parent/"launch.json"); exit_record=read(parent/"exit.json")
run_record=read(run/"RUN.json"); failed=read(run/"FAILED.json")
for label,value,keys in (
    ("dispatch",dispatch,{"unix","protocol_sha256","cublas_workspace_config",*FLAGS}),
    ("monitor",monitor,{"monitor_pid","unix","output","cublas_workspace_config",*FLAGS}),
    ("launch",launch,{"pid","monitor_pid","started_unix","cublas_workspace_config",*FLAGS}),
    ("exit",exit_record,{"unix","returncode","timed_out","pid","signals_received","error","cublas_workspace_config",*FLAGS}),
    ("RUN",run_record,{"schema","protocol_sha256","pid",*FLAGS}),
    ("FAILED",failed,{"error_type","error","traceback","protocol_sha256",*FLAGS}),
):
    exact(value,keys,label); false_flags(value,label)
pid=run_record["pid"]; monitor_pid=monitor["monitor_pid"]
times=(dispatch["unix"],monitor["unix"],launch["started_unix"],exit_record["unix"])
if (run_record["schema"]!=SCHEMA or run_record["protocol_sha256"]!=wanted
    or failed["protocol_sha256"]!=wanted or failed["error_type"]!="PreKeyNormFeatureError"
    or failed["error"]!="native keynorm exceeds frozen parity tolerances"
    or not isinstance(failed["traceback"],str) or "PreKeyNormFeatureError" not in failed["traceback"]
    or dispatch["protocol_sha256"]!=wanted or monitor["output"]!=str(run)
    or launch["pid"]!=pid or exit_record["pid"]!=pid
    or launch["monitor_pid"]!=monitor_pid or exit_record["returncode"]!=1
    or exit_record["timed_out"] is not False or exit_record["signals_received"]!=[]
    or exit_record["error"] is not None
    or any(value["cublas_workspace_config"]!=":4096:8" for value in (dispatch,monitor,launch,exit_record))
    or any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
           or value<=0 for value in times)
    or dispatch["unix"]>monitor["unix"] or exit_record["unix"]<launch["started_unix"]):
    raise RuntimeError("failure lifecycle changed")
pids={pid,monitor_pid}
if (len(pids)!=2 or any(type(value) is not int or value<=1 for value in pids)
    or any(pathlib.Path("/proc",str(value)).exists() for value in pids)):
    raise RuntimeError("task process remains alive or PID inventory changed")
source_cleanup=read(run/"source-cleanup.json"); cleanup=read(run/"cleanup.json")
zero={"allocated_bytes":0,"reserved_bytes":0,"strict_zero":True}
if source_cleanup!=zero or cleanup!=zero: raise RuntimeError("failure cleanup not strict zero")
admission=read(run/"admission.json"); false_flags(admission,"admission")
exact(admission,{"schema","owners","free_bytes","host_available_bytes",*FLAGS},"admission")
owners=admission["owners"]
if (admission["schema"]!="qwen-phi-pre-keynorm-admission/v1" or not isinstance(owners,list)
    or len(owners)!=1 or set(owners[0])!={"gpu_uuid","pid","memory_mib"}
    or owners[0]["gpu_uuid"]!=p["cuda"]["gpu_uuid"]
    or owners[0]["pid"]!=p["cuda"]["protected_pid"]
    or type(owners[0]["memory_mib"]) is not int or owners[0]["memory_mib"]<0
    or type(admission["free_bytes"]) is not int
    or admission["free_bytes"]<p["cuda"]["minimum_free_bytes"]
    or type(admission["host_available_bytes"]) is not int
    or admission["host_available_bytes"]<p["cuda"]["host_rss_ceiling_bytes"]):
    raise RuntimeError("admission evidence changed")
for name in ("result.json","WORK-COMPLETE.json","SOURCE-FEATURES-FROZEN.json",
             "source-parity.json","input-identities.json","model-after.json"):
    if (run/name).exists(): raise RuntimeError("unexpected post-failure artifact: "+name)
progress=[json.loads(line) for line in (run/"progress.jsonl").read_text().splitlines()]
if progress!=[{"stage":"source","completed":index,"total":128} for index in (1,2)]:
    raise RuntimeError("partial source progress changed")
rows=[json.loads(line) for line in (run/"feature-manifest.jsonl").read_text().splitlines()]
cases=read(root/"code-v1/cases-v1.json")["edges"]["qwen3_to_phi3"]["cases"]
samples={row["case_id"]:row for row in read(root/"code-v1/sample-manifest-v1.json")["rows"]}
source_physical=read(root/"code-v1/source-physical-completion-v1.json")["source_records"]
sample_physical=read(root/"code-v1/sample-physical-completion-v1.json")["samples"]
source_by_path={row["path"]:row for row in source_physical}
sample_by_case={row["case_id"]:row for row in sample_physical}
if (len(cases)!=128 or len(rows)!=2
    or [row.get("case_id") for row in rows]!=[case["case_id"] for case in cases[:2]]
    or any(case["audit_split"]!="fit" for case in cases[:2]) or len(samples)!=128
    or len(source_by_path)!=2112 or len(sample_by_case)!=128):
    raise RuntimeError("partial feature manifest changed")
feature_root=run/"probe_features"; feature_bindings=[]; historical=[]
if feature_root.is_symlink() or not feature_root.is_dir(): raise RuntimeError("feature directory scope changed")
for case,row in zip(cases[:2],rows,strict=True):
    exact(row,{"schema","case_id","article_sha256","audit_split","source_input","sample_input",
        "source_input_ids_sha256","source_capture_identity_sha256","source_render_sha256",
        "target_render_sha256","alignment_sha256","probe_positions_sha256","feature_file","epsilon",
        "arm_order","block_order","d","aligned_features","parity","evidence","trace"},"feature row")
    expected_source=case["capture"]["file"]; expected_sample=samples[row["case_id"]]["sample"]
    accepted_source=source_by_path[expected_source["path"]]
    accepted_sample=sample_by_case[row["case_id"]]
    if (row["schema"]!="qwen-phi-pre-keynorm-feature-binding/v1" or row["audit_split"]!="fit"
        or row["article_sha256"]!=case["article_sha256"]
        or any(row["source_input"].get(key)!=expected_source[key] for key in ("path","bytes","sha256"))
        or any(row["sample_input"].get(key)!=expected_sample[key] for key in ("path","bytes","sha256"))
        or any(row["source_input"].get(key)!=accepted_source[key]
               for key in ("path","bytes","sha256","device","inode","mtime_ns"))
        or any(row["sample_input"].get(key)!=accepted_sample[key]
               for key in ("bytes","sha256","device","inode","mtime_ns"))
        or row["source_input_ids_sha256"]!=canonical([case["source_render"]["prefix_ids"]])
        or row["arm_order"]!=["A","C","T","R"] or row["block_order"]!=["primary","anchor"]
        or row["source_capture_identity_sha256"]!=canonical(row["source_input"])):
        raise RuntimeError("partial feature row changed")
    feature=pathlib.Path(row["feature_file"]["path"])
    if (feature!=feature_root/(row["case_id"]+".pt") or feature.is_symlink()
        or not feature.is_file() or feature.resolve().parent!=feature_root.resolve()):
        raise RuntimeError("partial feature payload changed")
    observed=binding(feature)
    if observed!=row["feature_file"]: raise RuntimeError("partial feature payload changed")
    feature_bindings.append(observed)
    for kind in ("source_input","sample_input"):
        identity=row[kind]; path=pathlib.Path(identity["path"])
        exact(identity,{"path","bytes","sha256","device","inode","mtime_ns"},kind)
        value=path.stat()
        if (path.is_symlink() or not stat.S_ISREG(value.st_mode)
            or root.parent not in path.resolve().parents or value.st_size!=identity["bytes"]
            or value.st_dev!=identity["device"] or value.st_ino!=identity["inode"]
            or value.st_mtime_ns!=identity["mtime_ns"]):
            raise RuntimeError("historical input stat identity changed")
        historical.append({"case_id":row["case_id"],"kind":kind,"identity":identity})
if {path.name for path in feature_root.iterdir()}!={row["case_id"]+".pt" for row in rows}:
    raise RuntimeError("partial feature directory inventory changed")
model_before=read(run/"model-before.json")
exact(model_before,{"tensor_count","finite","tensors","manifest_sha256"},"model before")
model_body={key:model_before[key] for key in ("tensor_count","finite","tensors")}
if (model_before["finite"] is not True or type(model_before["tensor_count"]) is not int
    or not isinstance(model_before["tensors"],list)
    or model_before["tensor_count"]!=len(model_before["tensors"])
    or model_before["manifest_sha256"]!=canonical(model_body)
    or any(set(row)!={"name","shape","count","dtype","device","native_sha256","finite"}
           or row["finite"] is not True for row in model_before["tensors"])):
    raise RuntimeError("source model-before manifest changed")
lockpath=pathlib.Path(p["lock"]["path"])
with lockpath.open("r") as lock:
    value=os.fstat(lock.fileno())
    if (value.st_dev,value.st_ino)!=(p["lock"]["device"],p["lock"]["inode"]):
        raise RuntimeError("lock identity changed")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"],text=True,timeout=15)
owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip()
        for parts in [line.split(",")] if parts[0].strip()==p["cuda"]["gpu_uuid"]}
if owners!={p["cuda"]["protected_pid"]}: raise RuntimeError("GPU ownership changed")
print(json.dumps({"schema":"qwen-phi-pre-keynorm-failed-run-closure/v1",
    "verdict":"PASS_PRESERVED_NATIVE_KEYNORM_FAILURE_AND_PHYSICAL_CLOSURE","unix":time.time(),
    "protocol_sha256":wanted,"failure":binding(run/"FAILED.json"),"exit":binding(parent/"exit.json"),
    "source_cleanup":binding(run/"source-cleanup.json"),"cleanup":binding(run/"cleanup.json"),
    "admission":binding(run/"admission.json"),
    "model_before":binding(run/"model-before.json"),"feature_manifest":binding(run/"feature-manifest.jsonl"),
    "progress":binding(run/"progress.jsonl"),"new_feature_files_rehashed":2,
    "feature_files":feature_bindings,"historical_inputs_statted":4,"historical_input_records":historical,
    "historical_tensor_files_rehashed":0,"cases_completed":2,"fits_started":False,
    "target_loaded":False,"task_pids_absent":sorted(pids),"original_lock_released":True,
    "protected_pid_present":p["cuda"]["protected_pid"],**FLAGS},sort_keys=True))
'''


def main() -> None:
    output = Path(__file__).with_name("failure-physical-closure-v1.json")
    if output.exists():
        raise FileExistsError(output)
    _, manifest_sha, _, protocol_sha = operate._local_bundle("gh200")
    if protocol_sha != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("failure verifier is not bound to the installed protocol")
    installed = operate._verify_remote("gh200", manifest_sha)
    response = operate._remote_python(
        "gh200", REMOTE_CHECK, [str(operate.REMOTE_ROOT), protocol_sha], timeout=180
    )
    result = json.loads(response.stdout)
    result["installed"] = installed
    result["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _publish(output, result)
    print(json.dumps({"output": str(output), "verdict": result["verdict"]}))


if __name__ == "__main__":
    main()
