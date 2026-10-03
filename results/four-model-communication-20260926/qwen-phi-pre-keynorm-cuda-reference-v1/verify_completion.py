"""Read-only physical and lifecycle closure for the native pre-keynorm probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import operate


REMOTE_CHECK = r"""
import fcntl, hashlib, json, math, os, pathlib, stat, subprocess, sys, time
root = pathlib.Path(sys.argv[1]); protocol_sha = sys.argv[2]
protocol_path = root / "code-v1/protocol-gh200-v1.json"
FLAGS = {key: False for key in ("quality_certified", "qualification_allowed",
    "route_qualified", "promotion_allowed", "winner_selected")}
SCHEMA = "qwen-phi-pre-keynorm-cuda-reference-probe-result/v1"; CUBLAS = ":4096:8"
def read(path):
    if path.is_symlink() or not path.is_file(): raise RuntimeError("missing regular metadata: " + str(path))
    value = json.loads(path.read_text())
    if not isinstance(value, dict): raise RuntimeError("metadata is not an object")
    return value
def binding(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""): value.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": value.hexdigest()}
def exact(value, keys, label):
    if set(value) != set(keys): raise RuntimeError(label + " keys changed")
def false_flags(value, label):
    if any(value.get(key) is not False for key in FLAGS):
        raise RuntimeError(label + " publication flags changed")
def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
def parity_metric(value, mandatory, reference_device=None):
    keys={"layers","maximum_normalized_rms_error","maximum_absolute_error_over_reference_rms",
        "normalized_rms_error_limit","maximum_absolute_error_over_reference_rms_limit",
        "reference_rms_floor","passed","admission_gate"}
    if reference_device is not None: keys.add("reference_device")
    if not mandatory: keys.add("descriptive_only")
    exact(value,keys,"parity metric")
    if (value["normalized_rms_error_limit"]!=0.002
        or value["maximum_absolute_error_over_reference_rms_limit"]!=0.01
        or value["reference_rms_floor"]!=1e-8 or value["admission_gate"] is not mandatory
        or (mandatory and value["passed"] is not True)
        or (reference_device is not None and value["reference_device"]!=reference_device)
        or (not mandatory and value["descriptive_only"] is not True)
        or not isinstance(value["layers"],list) or len(value["layers"])!=36):
        raise RuntimeError("parity metric contract changed")
    for layer,row in enumerate(value["layers"]):
        exact(row,{"layer","normalized_rms_error","maximum_absolute_error_over_reference_rms","passed"},"parity layer")
        if row["layer"]!=layer: raise RuntimeError("parity layer order changed")
        nrmse=row["normalized_rms_error"]; maximum=row["maximum_absolute_error_over_reference_rms"]
        if (not isinstance(nrmse,(int,float)) or isinstance(nrmse,bool) or not math.isfinite(nrmse) or nrmse<0
            or not isinstance(maximum,(int,float)) or isinstance(maximum,bool) or not math.isfinite(maximum) or maximum<0
            or row["passed"] is not (nrmse<=0.002 and maximum<=0.01)
            or (mandatory and row["passed"] is not True)):
            raise RuntimeError("parity layer evidence changed")
    if (value["maximum_normalized_rms_error"]!=max(row["normalized_rms_error"] for row in value["layers"])
        or value["maximum_absolute_error_over_reference_rms"]!=max(
            row["maximum_absolute_error_over_reference_rms"] for row in value["layers"])
        or value["passed"] is not all(row["passed"] for row in value["layers"])):
        raise RuntimeError("parity aggregate changed")
if binding(protocol_path)["sha256"] != protocol_sha: raise RuntimeError("protocol changed")
p = read(protocol_path); parent = pathlib.Path(p["output_root"]); run = parent / "run-v1"
if parent != root / "attempt-v1/gh200": raise RuntimeError("output scope changed")
for marker in (run / "FAILED.json", parent / "dispatch-failed.json"):
    if marker.exists(): raise RuntimeError("failure evidence present")
dispatch = read(parent / "dispatch.json"); monitor = read(parent / "monitor-launch.json")
launch = read(parent / "launch.json"); exit_record = read(parent / "exit.json")
run_record = read(run / "RUN.json"); work = read(run / "WORK-COMPLETE.json")
exact(dispatch, {"unix", "protocol_sha256", "cublas_workspace_config", *FLAGS}, "dispatch")
exact(monitor, {"monitor_pid", "unix", "output", "cublas_workspace_config", *FLAGS}, "monitor")
exact(launch, {"pid", "monitor_pid", "started_unix", "cublas_workspace_config", *FLAGS}, "launch")
exact(exit_record, {"unix", "returncode", "timed_out", "pid", "signals_received",
                    "error", "cublas_workspace_config", *FLAGS}, "exit")
exact(run_record, {"schema", "protocol_sha256", "pid", *FLAGS}, "RUN")
exact(work, {"schema", "protocol_sha256", "result", "cleanup", "exit_status", *FLAGS}, "WORK")
for label, value in (("dispatch", dispatch), ("monitor", monitor), ("launch", launch),
                     ("exit", exit_record), ("RUN", run_record), ("WORK", work)):
    false_flags(value, label)
pid = run_record["pid"]; monitor_pid = monitor["monitor_pid"]
times = (dispatch["unix"], monitor["unix"], launch["started_unix"], exit_record["unix"])
if (run_record["schema"] != SCHEMA or run_record["protocol_sha256"] != protocol_sha
        or work["schema"] != SCHEMA or work["protocol_sha256"] != protocol_sha
        or dispatch["protocol_sha256"] != protocol_sha
        or type(pid) is not int or pid <= 1 or type(monitor_pid) is not int or monitor_pid <= 1
        or launch["pid"] != pid or exit_record["pid"] != pid
        or launch["monitor_pid"] != monitor_pid or monitor["output"] != str(run)
        or exit_record["returncode"] != 0 or exit_record["timed_out"] is not False
        or exit_record["signals_received"] != [] or exit_record["error"] is not None
        or work["exit_status"] != 0
        or any(value["cublas_workspace_config"] != CUBLAS
               for value in (dispatch, monitor, launch, exit_record))
        or any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in times)
        or dispatch["unix"] > monitor["unix"] or exit_record["unix"] < launch["started_unix"]):
    raise RuntimeError("terminal lifecycle changed")
pids = {pid, monitor_pid}
if len(pids) != 2: raise RuntimeError("task process inventory changed")
for task_pid in pids:
    if pathlib.Path("/proc", str(task_pid)).exists(): raise RuntimeError("task process is still alive")
result_path = run / "result.json"; cleanup_path = run / "cleanup.json"
if work["result"] != binding(result_path) or work["cleanup"] != binding(cleanup_path):
    raise RuntimeError("WORK artifact changed")
result = read(result_path); cleanup = read(cleanup_path); false_flags(result, "result")
exact(result, {"schema", "protocol_sha256", "cases", "selection_layers", "outer_layers",
    "selection", "outer", "classification", "fit_normalization", "admission", "model_before", "model_after",
    "source_cleanup", "source_parity", "feature_manifest", "source_features_frozen",
    "input_identities", "resource_observations", "source_model_loaded", "target_model_loaded",
    "training_performed", *FLAGS}, "result")
if (result.get("schema") != SCHEMA or result.get("protocol_sha256") != protocol_sha
        or result.get("cases") != 128 or result.get("source_model_loaded") is not True
        or result.get("target_model_loaded") is not False
        or result.get("training_performed") is not False):
    raise RuntimeError("source-only diagnostic scope changed")
if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
    raise RuntimeError("cleanup is not strict zero")
artifacts = (("model_before", "model-before.json"), ("model_after", "model-after.json"),
    ("source_cleanup", "source-cleanup.json"), ("source_parity", "source-parity.json"),
    ("feature_manifest", "feature-manifest.jsonl"),
    ("source_features_frozen", "SOURCE-FEATURES-FROZEN.json"),
    ("input_identities", "input-identities.json"), ("admission", "admission.json"))
for name, filename in artifacts:
    if result.get(name) != binding(run / filename): raise RuntimeError("result artifact changed: " + name)
model_before = read(run / "model-before.json"); model_after = read(run / "model-after.json")
if model_before != model_after: raise RuntimeError("frozen source model changed")
source_cleanup = read(run / "source-cleanup.json")
if source_cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
    raise RuntimeError("source cleanup is not strict zero")
identities = read(run / "input-identities.json"); parity = read(run / "source-parity.json")
freeze = read(run / "SOURCE-FEATURES-FROZEN.json"); admission = read(run / "admission.json")
for label, value in (("input identities", identities), ("source parity", parity),
                     ("feature freeze", freeze), ("admission", admission)):
    false_flags(value, label)
exact(identities, {"schema", "before", "after", "unchanged", *FLAGS}, "input identities")
exact(parity, {"schema", "cases", "all_128_passed_before_target_load_or_scoring", *FLAGS}, "source parity")
exact(freeze, {"schema", "protocol_sha256", "cases", "ordered_case_ids", "feature_manifest",
               "source_parity", "all_source_guards_passed", "feature_files_frozen",
               "target_samples_loaded", "scoring_performed", *FLAGS}, "feature freeze")
exact(admission, {"schema", "owners", "free_bytes", "host_available_bytes", *FLAGS}, "admission")
if (identities["schema"] != "qwen-phi-pre-keynorm-input-identities/v1"
        or parity["schema"] != "qwen-phi-pre-keynorm-source-parity/v1"
        or admission["schema"] != "qwen-phi-pre-keynorm-admission/v1"
        or freeze["schema"] != "qwen-phi-pre-keynorm-source-features-frozen/v1"
        or freeze["protocol_sha256"] != protocol_sha or freeze["cases"] != 128
        or freeze["all_source_guards_passed"] is not True
        or freeze["feature_files_frozen"] is not True
        or freeze["target_samples_loaded"] is not False
        or freeze["scoring_performed"] is not False
        or freeze["feature_manifest"] != result["feature_manifest"]
        or freeze["source_parity"] != result["source_parity"]):
    raise RuntimeError("feature freeze contract changed")
if (parity.get("all_128_passed_before_target_load_or_scoring") is not True
        or not isinstance(parity.get("cases"), list) or len(parity["cases"]) != 128):
    raise RuntimeError("source parity prerequisite changed")
owners = admission["owners"]
if (not isinstance(owners, list) or len(owners) != 1
        or set(owners[0]) != {"gpu_uuid", "pid", "memory_mib"}
        or owners[0]["gpu_uuid"] != p["cuda"]["gpu_uuid"]
        or owners[0]["pid"] != p["cuda"]["protected_pid"]
        or type(owners[0]["memory_mib"]) is not int or owners[0]["memory_mib"] < 0
        or type(admission["free_bytes"]) is not int
        or admission["free_bytes"] < p["cuda"]["minimum_free_bytes"]
        or type(admission["host_available_bytes"]) is not int
        or admission["host_available_bytes"] < p["cuda"]["host_rss_ceiling_bytes"]):
    raise RuntimeError("admission evidence changed")
if identities["unchanged"] is not True or identities["before"] != identities["after"]:
    raise RuntimeError("input identity changed during run")
rows = identities["after"]
if (not isinstance(rows, list) or len(rows) != 128
        or len({row.get("case_id") for row in rows}) != 128):
    raise RuntimeError("input case inventory changed")
files = {}; identity_by_case = {}
for row in rows:
    exact(row, {"case_id", "source", "sample"}, "input row"); identity_by_case[row["case_id"]] = row
    for kind in ("source", "sample"):
        saved = row[kind]; exact(saved, {"path", "bytes", "sha256", "device", "inode", "mtime_ns"}, "input file")
        path = pathlib.Path(saved["path"])
        if not path.is_relative_to(root.parent) or path.is_symlink(): raise RuntimeError("input path escaped task scope")
        value = path.stat()
        if not stat.S_ISREG(value.st_mode): raise RuntimeError("input is not regular")
        observed = {"path": str(path), "bytes": value.st_size, "device": value.st_dev,
                    "inode": value.st_ino, "mtime_ns": value.st_mtime_ns, "sha256": saved["sha256"]}
        if saved != observed: raise RuntimeError("input stat identity changed after run")
        if path in files and files[path] != saved: raise RuntimeError("conflicting input binding")
        files[path] = saved
if len(files) != 256: raise RuntimeError("physical input file count changed")
case_ids = [row["case_id"] for row in rows]
cases_path = pathlib.Path(p["inputs"]["cases"]["path"]); cases_payload = read(cases_path)
if binding(cases_path) != p["inputs"]["cases"]: raise RuntimeError("bound cases changed")
cases = cases_payload["edges"]["qwen3_to_phi3"]["cases"]
if not isinstance(cases, list) or len(cases) != 128 or [case.get("case_id") for case in cases] != case_ids:
    raise RuntimeError("bound case order changed")
case_by_id = {case["case_id"]: case for case in cases}
if freeze["ordered_case_ids"] != case_ids: raise RuntimeError("frozen feature case order changed")
if [row.get("case_id") for row in parity["cases"]] != case_ids:
    raise RuntimeError("source parity case order changed")
parity_by_case = {row["case_id"]: row["parity"] for row in parity["cases"]}
for row in parity["cases"]:
    exact(row, {"case_id", "parity"}, "source parity row")
    proof = row["parity"]
    if (set(proof) != {"fresh_historical_key", "fresh_historical_value",
            "native_keynorm_cuda_formula", "native_keynorm_cpu_formula_descriptive",
            "restoration_identity_checked"}
            or proof["restoration_identity_checked"] is not False):
        raise RuntimeError("source parity guard changed")
    parity_metric(proof["fresh_historical_key"],True)
    parity_metric(proof["fresh_historical_value"],True)
    parity_metric(proof["native_keynorm_cuda_formula"],True,"cuda:0")
    parity_metric(proof["native_keynorm_cpu_formula_descriptive"],False,"cpu")
manifest_path = run / "feature-manifest.jsonl"
if manifest_path.is_symlink() or not manifest_path.is_file():
    raise RuntimeError("feature manifest changed")
manifest_rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
if len(manifest_rows) != 128 or [row.get("case_id") for row in manifest_rows] != case_ids:
    raise RuntimeError("feature manifest order changed")
feature_root = run / "probe_features"
if feature_root.is_symlink() or not feature_root.is_dir(): raise RuntimeError("feature directory changed")
verified = []
row_keys = {"schema", "case_id", "article_sha256", "audit_split", "source_input", "sample_input",
    "source_input_ids_sha256", "source_capture_identity_sha256", "source_render_sha256", "target_render_sha256", "alignment_sha256",
    "probe_positions_sha256", "feature_file", "epsilon", "arm_order", "block_order", "d",
    "aligned_features", "parity", "evidence", "trace"}
for row in manifest_rows:
    exact(row, row_keys, "feature manifest row")
    case_id = row["case_id"]; expected_identity = identity_by_case[case_id]
    case = case_by_id[case_id]
    if (row["schema"] != "qwen-phi-pre-keynorm-feature-binding/v1"
            or row["article_sha256"] != case["article_sha256"]
            or row["audit_split"] != case["audit_split"]
            or row["source_input"] != expected_identity["source"]
            or row["sample_input"] != expected_identity["sample"]
            or row["parity"] != parity_by_case[case_id]
            or row["source_capture_identity_sha256"] != canonical(expected_identity["source"])
            or row["source_input_ids_sha256"] != canonical([case["source_render"]["prefix_ids"]])
            or row["source_render_sha256"] != canonical(case["source_render"])
            or row["target_render_sha256"] != canonical(case["target_render"])
            or row["probe_positions_sha256"] != canonical(case["probe_positions"])
            or row["arm_order"] != ["A", "C", "T", "R"]
            or row["block_order"] != ["primary", "anchor"]
            or row["d"].get("shape") != [36, len(case["source_render"]["prefix_ids"]), 8]
            or row["d"].get("dtype") != "torch.float32"
            or row["aligned_features"] != {"shape": [4, 2, 32, 8, 2048],
                "dtype": "torch.float32", "sha256": row["aligned_features"].get("sha256")}
            or not all(isinstance(row[name], str) and len(row[name]) == 64 for name in
                       ("source_input_ids_sha256", "source_capture_identity_sha256",
                        "source_render_sha256", "target_render_sha256",
                        "alignment_sha256", "probe_positions_sha256"))):
        raise RuntimeError("feature manifest geometry or input crosslink changed")
    evidence = row["evidence"]
    if (not isinstance(evidence, dict)
            or evidence.get("schema") != "qwen-phi-pre-keynorm-cuda-reference-feature-evidence/v1"
            or evidence.get("arm_order") != ["A", "C", "T", "R"]
            or evidence.get("block_order") != ["primary", "anchor"]
            or evidence.get("values_bit_identical_across_arms") is not True
            or evidence.get("rotated_d_multiset_preserved") is not True
            or not isinstance(row["epsilon"], (int, float)) or isinstance(row["epsilon"], bool)
            or not math.isfinite(row["epsilon"]) or row["epsilon"] <= 0
            or evidence.get("epsilon") != row["epsilon"]
            or type(evidence.get("d_reference_floor_count")) is not int
            or evidence["d_reference_floor_count"] < 0
            or not isinstance(evidence.get("d_summaries"), list)
            or len(evidence["d_summaries"]) != 36 * 8
            or any(not isinstance(evidence.get(name), str) or len(evidence[name]) != 64
                   for name in ("historical_value_sha256", "aligned_value_sha256",
                                "gamma_sha256", "gamma_epsilon_sha256"))):
        raise RuntimeError("feature evidence contract changed")
    trace = row["trace"]
    if (not isinstance(trace, list) or len(trace) != 1
            or set(trace[0]) != {"model_id", "purpose", "input_tokens", "input_ids_sha256",
                "used_native_prefix", "generated_native_prefix", "prefix_tokens_forwarded",
                "cache_present", "cache_seq_length", "model_artifacts_sha256", "process_id"}
            or trace[0]["model_id"] != "qwen3"
            or trace[0]["purpose"] != "source-pre-keynorm-parity"
            or trace[0]["input_tokens"] != len(case["source_render"]["prefix_ids"])
            or trace[0]["prefix_tokens_forwarded"] != trace[0]["input_tokens"]
            or trace[0]["input_ids_sha256"] != row["source_input_ids_sha256"]
            or trace[0]["used_native_prefix"] is not True
            or trace[0]["generated_native_prefix"] is not True
            or trace[0]["cache_present"] is not False or trace[0]["cache_seq_length"] != 0
            or trace[0]["process_id"] != pid):
        raise RuntimeError("source native-prefix trace changed")
    for tensor in (row["d"], row["aligned_features"]):
        if not isinstance(tensor.get("sha256"), str) or len(tensor["sha256"]) != 64:
            raise RuntimeError("feature tensor digest changed")
    path = pathlib.Path(row["feature_file"]["path"])
    if (path != feature_root / (case_id + ".pt") or path.is_symlink() or not path.is_file()
            or path.resolve().parent != feature_root.resolve()):
        raise RuntimeError("feature file scope changed")
    observed = binding(path)
    if observed != row["feature_file"]: raise RuntimeError("feature payload hash changed")
    verified.append(observed)
if {path.name for path in feature_root.iterdir()} != {case_id + ".pt" for case_id in case_ids}:
    raise RuntimeError("feature directory inventory changed")
resources = result.get("resource_observations")
expected_stages = (["source-model-loaded"] + [f"source-{index}" for index in range(1, 129)]
    + ["source-features-frozen", "source-cleanup"] + [f"layer-{index}" for index in range(32)])
if not isinstance(resources, list) or [row.get("stage") for row in resources] != expected_stages:
    raise RuntimeError("resource stage inventory changed")
for row in resources:
    exact(row, {"stage", "owners", "protected_pid_present", "foreign_owner_present", "process_bytes",
        "host_rss_bytes", "allocated_bytes", "reserved_bytes", "peak_reserved_bytes"}, "resource row")
    numeric = ("process_bytes", "host_rss_bytes", "allocated_bytes", "reserved_bytes", "peak_reserved_bytes")
    if (any(type(row[key]) is not int or row[key] < 0 for key in numeric)
            or row["process_bytes"] > p["cuda"]["process_ceiling_bytes"]
            or row["host_rss_bytes"] > p["cuda"]["host_rss_ceiling_bytes"]
            or row["peak_reserved_bytes"] > p["cuda"]["allocator_limit_bytes"]
            or row["protected_pid_present"] is not True or row["foreign_owner_present"] is not False
            or any(set(owner) != {"gpu_uuid", "pid", "memory_mib"} for owner in row["owners"])
            or {owner.get("pid") for owner in row["owners"]} != {p["cuda"]["protected_pid"], pid}
            or any(owner.get("gpu_uuid") != p["cuda"]["gpu_uuid"] for owner in row["owners"])
            or any(type(owner.get("memory_mib")) is not int or owner["memory_mib"] < 0
                   for owner in row["owners"])):
        raise RuntimeError("resource evidence changed")
lockpath = pathlib.Path(p["lock"]["path"])
with lockpath.open("r") as lock:
    info = os.fstat(lock.fileno())
    if info.st_dev != p["lock"]["device"] or info.st_ino != p["lock"]["inode"]:
        raise RuntimeError("persistent lock identity changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
gpu_rows = [line.split(",") for line in gpu.stdout.splitlines() if line.strip()]
selected_pids = {int(row[1].strip()) for row in gpu_rows if row[0].strip() == p["cuda"]["gpu_uuid"]}
if p["cuda"]["protected_pid"] not in selected_pids or pids & selected_pids:
    raise RuntimeError("GPU owner closure failed")
print(json.dumps({"schema": "qwen-phi-pre-keynorm-physical-completion/v1",
    "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE", "unix": time.time(),
    "protocol_sha256": protocol_sha, "result": binding(result_path),
    "work": binding(run / "WORK-COMPLETE.json"), "input_identities": result["input_identities"],
    "source_parity": result["source_parity"], "feature_manifest": result["feature_manifest"],
    "source_features_frozen": result["source_features_frozen"],
    "model_before": result["model_before"], "model_after": result["model_after"],
    "source_cleanup": result["source_cleanup"], "admission": result["admission"],
    "new_feature_files_rehashed": len(verified), "verified_features": verified,
    "input_files_statted": len(files), "historical_tensor_files_rehashed": 0,
    "task_pids_absent": sorted(pids), "original_lock_released": True,
    "strict_zero_cleanup": True, "protected_pid_present": p["cuda"]["protected_pid"],
    "selected_gpu_pids_observed": sorted(selected_pids), **FLAGS}, sort_keys=True))
"""


def _publish(path: Path, value: dict[str, object]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            "completion output already exists; do not repeat physical checks"
        )
    _, manifest_sha, _, protocol_sha = operate._local_bundle("gh200")
    installed = operate._verify_remote("gh200", manifest_sha)
    result = operate._remote_python(
        "gh200", REMOTE_CHECK, [str(operate.REMOTE_ROOT), protocol_sha], timeout=1200
    )
    receipt = json.loads(result.stdout)
    receipt["installed"] = installed
    receipt["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _publish(args.output, receipt)
    print(json.dumps({"output": str(args.output), "verdict": receipt["verdict"]}))


if __name__ == "__main__":
    main()
