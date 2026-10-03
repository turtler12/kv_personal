"""Collect the one-case native-KeyNorm diagnostic metadata and verify closure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import operate  # noqa: E402


REMOTE_CHECK = r'''
import fcntl,hashlib,json,math,os,pathlib,stat,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); parent=root/"attempt-v1"; run=parent/"run-v1"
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
    if not isinstance(value,dict): raise RuntimeError("metadata is not an object")
    return value
def exact(value,keys,label):
    if set(value)!=set(keys): raise RuntimeError(label+" keys changed")
def false_flags(value,label):
    if any(value.get(key) is not expected for key,expected in FLAGS.items()):
        raise RuntimeError(label+" flags changed")
def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
for name,want in installed.items():
    path=root/name
    if path.is_symlink() or not path.is_file() or sha(path)!=want:
        raise RuntimeError("diagnostic installed code changed: "+name)
protocol_path=root.parent/"code-v1/protocol-gh200-v1.json"; p=read(protocol_path)
if sha(protocol_path)!="e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d":
    raise RuntimeError("parent protocol changed")
launch=read(parent/"launch.json"); end=read(parent/"exit.json"); run_record=read(run/"RUN.json")
report=read(run/"diagnostic-report.json"); work=read(run/"WORK-COMPLETE.json")
admission=read(run/"admission.json"); source_cleanup=read(run/"source-cleanup.json")
model_before=read(run/"model-before.json"); model_after=read(run/"model-after.json")
for label,value in (("launch",launch),("exit",end),("RUN",run_record),("report",report),
                    ("WORK",work),("admission",admission),("evidence",report["evidence"])):
    false_flags(value,label)
exact(launch,{"pid","monitor_pid","started_unix","timeout_seconds","diagnostic_sha256",
    "original_protocol_sha256","cublas_workspace_config",*FLAGS},"launch")
exact(end,{*launch,"finished_unix","returncode","timed_out","signals_received","signals_sent",
    "child_reaped"},"exit")
exact(run_record,{"schema","protocol_sha256","pid",*FLAGS},"RUN")
exact(work,{"schema","result","source_cleanup","exit_status",*FLAGS},"WORK")
times=(launch["started_unix"],end["finished_unix"])
if (end["returncode"]!=0 or end["timed_out"] is not False or end["child_reaped"] is not True
    or end["signals_received"]!=[] or end["signals_sent"]!=[] or end["pid"]!=launch["pid"]
    or end["monitor_pid"]!=launch["monitor_pid"] or end["diagnostic_sha256"]!=installed["parity_diagnostic.py"]
    or end["original_protocol_sha256"]!=sha(protocol_path) or end["cublas_workspace_config"]!=":4096:8"
    or end["timeout_seconds"]!=180 or run_record["pid"]!=launch["pid"]
    or run_record["protocol_sha256"]!=sha(protocol_path)
    or run_record["schema"]!="qwen-pre-keynorm-parity-diagnostic/v1"
    or any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
           or value<=0 for value in times) or end["finished_unix"]<launch["started_unix"]):
    raise RuntimeError("launcher or child lifecycle changed")
for name in ("FAILED.json","cleanup.json"):
    if (run/name).exists(): raise RuntimeError("unexpected child artifact: "+name)
if (parent/"error.json").exists(): raise RuntimeError("launcher failure present")
if (work["schema"]!="qwen-pre-keynorm-parity-diagnostic/v1"
    or work["result"]!=bind(run/"diagnostic-report.json")
    or work["source_cleanup"]!=bind(run/"source-cleanup.json") or work["exit_status"]!=0
    or source_cleanup!={"allocated_bytes":0,"reserved_bytes":0,"strict_zero":True}):
    raise RuntimeError("diagnostic work or cleanup changed")
expected_report={"schema","case_index","case_id","article_sha256","source_input",
    "source_input_ids_sha256","parent_protocol","parent_failure","installed_normalization",
    "parent_failure_record","evidence","admission","resources","model_before","model_after",
    "source_cleanup","source_model_loaded","target_model_loaded","target_sample_loaded",
    "fit_performed","classification_performed","thresholds_changed",*FLAGS}
exact(report,expected_report,"report")
if (report["schema"]!="qwen-pre-keynorm-parity-diagnostic/v1" or report["case_index"]!=2
    or report["source_model_loaded"] is not True or report["target_model_loaded"] is not False
    or report["target_sample_loaded"] is not False or report["fit_performed"] is not False
    or report["classification_performed"] is not False or report["thresholds_changed"] is not False
    or report["parent_protocol"]!=bind(protocol_path)
    or report["parent_failure"]!=bind(root.parent/"attempt-v1/gh200/run-v1/FAILED.json")
    or report["installed_normalization"]!=bind(root.parent/"installed-normalization-v1.json")
    or report["admission"]!=bind(run/"admission.json") or report["model_before"]!=bind(run/"model-before.json")
    or report["model_after"]!=bind(run/"model-after.json")
    or report["source_cleanup"]!=bind(run/"source-cleanup.json")):
    raise RuntimeError("diagnostic scope or binding changed")
if model_before!=model_after: raise RuntimeError("frozen source model changed")
exact(model_before,{"tensor_count","finite","tensors","manifest_sha256"},"model manifest")
body={key:model_before[key] for key in ("tensor_count","finite","tensors")}
if (model_before["finite"] is not True or type(model_before["tensor_count"]) is not int
    or not isinstance(model_before["tensors"],list) or model_before["tensor_count"]!=len(model_before["tensors"])
    or model_before["manifest_sha256"]!=canonical(body)):
    raise RuntimeError("source model manifest changed")
exact(admission,{"schema","owners","free_bytes","host_available_bytes",*FLAGS},"admission")
owners=admission["owners"]
if (admission["schema"]!="qwen-pre-keynorm-parity-diagnostic-admission/v1"
    or not isinstance(owners,list) or len(owners)!=1 or set(owners[0])!={"gpu_uuid","pid","memory_mib"}
    or owners[0]["gpu_uuid"]!=p["cuda"]["gpu_uuid"] or owners[0]["pid"]!=p["cuda"]["protected_pid"]
    or type(admission["free_bytes"]) is not int or admission["free_bytes"]<p["cuda"]["minimum_free_bytes"]
    or type(admission["host_available_bytes"]) is not int
    or admission["host_available_bytes"]<p["cuda"]["host_rss_ceiling_bytes"]):
    raise RuntimeError("diagnostic admission changed")
resources=report["resources"]
if not isinstance(resources,list) or [row.get("stage") for row in resources]!=["source-model-loaded","third-case-complete"]:
    raise RuntimeError("resource stages changed")
for row in resources:
    exact(row,{"stage","owners","protected_pid_present","foreign_owner_present","process_bytes",
        "host_rss_bytes","allocated_bytes","reserved_bytes","peak_reserved_bytes"},"resource")
    if (row["protected_pid_present"] is not True or row["foreign_owner_present"] is not False
        or row["process_bytes"]>p["cuda"]["process_ceiling_bytes"]
        or row["host_rss_bytes"]>p["cuda"]["host_rss_ceiling_bytes"]
        or row["peak_reserved_bytes"]>p["cuda"]["allocator_limit_bytes"]
        or {owner["pid"] for owner in row["owners"]}!={p["cuda"]["protected_pid"],launch["pid"]}):
        raise RuntimeError("resource evidence changed")
cases=read(root.parent/"code-v1/cases-v1.json")["edges"]["qwen3_to_phi3"]["cases"]
source_records={row["path"]:row for row in read(root.parent/"code-v1/source-physical-completion-v1.json")["source_records"]}
case=cases[2]; saved=report["source_input"]; accepted=source_records[case["capture"]["file"]["path"]]
path=pathlib.Path(saved["path"]); value=path.stat()
if (len(cases)!=128 or report["case_id"]!=case["case_id"] or report["article_sha256"]!=case["article_sha256"]
    or report["source_input_ids_sha256"]!=canonical([case["source_render"]["prefix_ids"]])
    or any(saved.get(key)!=case["capture"]["file"][key] for key in ("path","bytes","sha256"))
    or any(saved.get(key)!=accepted[key] for key in ("path","bytes","sha256","device","inode","mtime_ns"))
    or path.is_symlink() or not stat.S_ISREG(value.st_mode) or root.parent.parent not in path.resolve().parents
    or (value.st_size,value.st_dev,value.st_ino,value.st_mtime_ns)!=(saved["bytes"],saved["device"],saved["inode"],saved["mtime_ns"])):
    raise RuntimeError("one historical source input stat changed")
pids={end["pid"],end["monitor_pid"]}
if len(pids)!=2 or any(pathlib.Path("/proc",str(pid)).exists() for pid in pids): raise RuntimeError("task still alive")
with pathlib.Path(p["lock"]["path"]).open("r") as lock:
    value=os.fstat(lock.fileno())
    if (value.st_dev,value.st_ino)!=(p["lock"]["device"],p["lock"]["inode"]): raise RuntimeError("lock changed")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip()
            for parts in [line.split(",")] if parts[0].strip()==p["cuda"]["gpu_uuid"]}
if gpu_owners!={p["cuda"]["protected_pid"]}: raise RuntimeError("GPU owner closure changed")
files={};bindings={}
for path in sorted(parent.rglob("*")):
    if path.is_symlink(): raise RuntimeError("symlink in metadata")
    if path.is_file():
        if path.suffix not in {".json",".log"}: raise RuntimeError("unexpected nonmetadata output")
        name=str(path.relative_to(parent)); payload=path.read_bytes(); files[name]=payload.decode("utf8"); bindings[name]=bind(path)
if len(files)!=10 or sum(value["bytes"] for value in bindings.values())>8*1024*1024:
    raise RuntimeError("metadata scope changed")
receipt={"schema":"qwen-pre-keynorm-parity-diagnostic-closure/v1",
    "verdict":"PASS_ONE_CASE_PHYSICAL_CLOSURE","unix":time.time(),
    "report":bind(run/"diagnostic-report.json"),"work":bind(run/"WORK-COMPLETE.json"),
    "exit":bind(parent/"exit.json"),"installed":installed,"task_pids_absent":sorted(pids),
    "original_lock_released":True,"protected_pid_present":p["cuda"]["protected_pid"],
    "strict_zero_cleanup":True,"historical_files_statted":1,"historical_tensor_files_rehashed":0,
    "preserved_parent_feature_files_rehashed":0,"contains_tensors":False,"files":bindings,**FLAGS}
print(json.dumps({"files":files,"closure":receipt},sort_keys=True))
'''


def main() -> None:
    destination = ROOT / "retrieved-v1"
    if destination.exists():
        raise FileExistsError(destination)
    names = ("PLAN.md", "parity_diagnostic.py", "launch_parity_v1.py")
    installed = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names
    }
    response = operate._remote_python(
        "gh200",
        REMOTE_CHECK,
        [str(operate.REMOTE_ROOT / "parity-diagnostic-v1"), json.dumps(installed)],
        timeout=120,
    )
    payload = json.loads(response.stdout)
    destination.mkdir()
    for name, content in payload["files"].items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("metadata path escaped")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf8")
        want = payload["closure"]["files"][name]
        if len(data) != want["bytes"] or hashlib.sha256(data).hexdigest() != want["sha256"]:
            raise ValueError("metadata transport changed")
        with path.open("xb") as stream:
            stream.write(data)
    receipt = payload["closure"]
    receipt["collector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (ROOT / "physical-closure-v1.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "verdict": receipt["verdict"],
                "files": len(receipt["files"]),
                "bytes": sum(value["bytes"] for value in receipt["files"].values()),
            }
        )
    )


if __name__ == "__main__":
    main()
