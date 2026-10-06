from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent.parent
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


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def binding(path: Path) -> dict[str, Any]:
    import hashlib

    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def stage(
    tmp_path: Path,
    *,
    tamper_adapter: bool = False,
    tamper_resource: bool = False,
    tamper_token_semantics: bool = False,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    builder = load("bridge_remote_builder", HERE / "build_bundle.py")
    prospective = json.loads((builder.STUDY / "prospective-inputs-v1.json").read_text())
    evidence = prospective["accepted_evidence_bindings"]
    base = json.loads(Path(evidence["repeat_evaluation_config"]["path"]).read_text())
    review = HERE / "code-review-v1.json"
    data = {
        "prospective": prospective,
        "evidence": evidence,
        "base": base,
        "raw": lambda path: (
            b"{}\n" if Path(path) == review else Path(path).read_bytes()
        ),
        "plan": builder.STUDY / "PLAN.md",
        "prospective_path": builder.STUDY / "prospective-inputs-v1.json",
        "approval_path": builder.STUDY / "prospective-plan-review-v1.json",
        "review_path": review,
    }
    config, files = builder.protocol(data)
    root = tmp_path / "bridge"
    code = root / "code-v1"
    code.mkdir(parents=True)
    aliases: dict[str, str] = {}
    for name, raw in files.items():
        path = code / name
        path.write_bytes(raw)
        aliases[str(builder.REMOTE / name)] = str(path)

    accepted_eval = (
        CAMPAIGN / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1"
    )
    for record in (*config["helpers"].values(), config["manifest"]):
        remote = str(record["path"])
        parts = Path(remote).parts
        campaign_index = parts.index("model-mesh-20260926")
        study = parts[campaign_index + 1]
        local = CAMPAIGN / study / "upload-v1" / Path(remote).name
        assert local.is_file() and binding(local)["sha256"] == record["sha256"]
        aliases[remote] = str(local)
    aliases.update(
        {
            "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl": str(
                accepted_eval
                / "retrieved-evaluation-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl"
            ),
            "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1/run-v1/evaluation/dev-repeat_pass_endpoint_02496-measurements.jsonl": str(
                accepted_eval
                / "retrieved-evaluation-v1/run-v1/evaluation/dev-repeat_pass_endpoint_02496-measurements.jsonl"
            ),
        }
    )
    config_path = code / "protocol-gh200-v1.json"
    write(config_path, config)
    config_sha = binding(config_path)["sha256"]

    phase = load("bridge_remote_phase_fixture", HERE / "evaluate_bridge.py")
    metadata = {
        key: json.loads(Path(aliases[value["path"]]).read_text())
        for key, value in config.items()
        if key in phase.METADATA_KEYS
        and isinstance(value, dict)
        and isinstance(value.get("path"), str)
        and Path(value["path"]).suffix == ".json"
    }
    source_records = metadata["dev_source_manifest"]["records"]
    native_records = metadata["dev_native_references"]["records"]
    eval_physical = metadata["repeat_evaluation_physical_closure"]
    stats = {
        record["file"]["path"]: record["stat_identity"] for record in source_records
    }
    stats.update(
        {row["path"]: row for row in eval_physical["native_reference_stat_identities"]}
    )
    checkpoint_stats = {
        "current_endpoint_00576_checkpoint": metadata[
            "endpoint_00576_training_physical_closure"
        ]["endpoint_stat"],
        "seeded_untrained_checkpoint": metadata["accepted_seeded_control_identity"][
            "accepted"
        ],
    }
    stats.update({row["path"]: row for row in checkpoint_stats.values()})

    attempt = root / "attempt-v1"
    run = attempt / "run-v1"
    evaluation = run / "evaluation"
    evaluation.mkdir(parents=True)
    launch_pid, monitor_pid = 987654, 987653
    rows = [
        json.loads(line)
        for line in Path(
            aliases[
                "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl"
            ]
        )
        .read_text()
        .splitlines()
    ]
    for row in rows:
        for arm in (
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        ):
            row["arms"][arm]["evidence"]["suffix_trace"][0]["process_id"] = launch_pid
        native_evidence = row["arms"]["native_cached"]["evidence"]
        native_evidence["prefix_trace"][0]["process_id"] = launch_pid
        native_evidence["suffix_trace"][0]["process_id"] = launch_pid
    if tamper_token_semantics:
        rows[0]["arms"]["mapped_correct_source"]["evidence"]["suffix_proof"][
            "cache_tokens_consumed"
        ] = 0
    measurements = evaluation / "dev-current_endpoint_00576-measurements.jsonl"
    measurements.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )

    endpoint_manifest = metadata["current_endpoint_00576_metadata"]["adapter_manifest"]
    seeded_manifest = json.loads(
        (
            accepted_eval
            / "retrieved-evaluation-v1/run-v1/evaluation/seeded-untrained-before.json"
        ).read_text()
    )
    model_manifest = metadata["accepted_target_model_manifest"]
    documents = {
        "model-before.json": model_manifest,
        "model-after.json": model_manifest,
        "cleanup.json": {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
        },
        "evaluation/seeded-untrained-before.json": seeded_manifest,
        "evaluation/seeded-untrained-after.json": seeded_manifest,
        "evaluation/dev-current_endpoint_00576-adapter-before.json": (
            {"coherent": "tamper"} if tamper_adapter else endpoint_manifest
        ),
        "evaluation/dev-current_endpoint_00576-adapter-after.json": (
            {"coherent": "tamper"} if tamper_adapter else endpoint_manifest
        ),
    }
    for name, value in documents.items():
        write(run / name, value)

    checkpoint = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-checkpoint-identities/v1",
        "before": checkpoint_stats,
        "after": checkpoint_stats,
        "unchanged": True,
        **FLAGS,
    }
    write(run / "checkpoint-identities.json", checkpoint)
    inventory = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-tensor-inventory/v1",
        "source_records": [row["file"] for row in source_records],
        "native_records": [row["file"] for row in native_records],
        "checkpoint_records": list(checkpoint_stats.values()),
        "historical_tensor_files": 130,
        "source_files_loaded": 64,
        "source_files_metadata_only": 64,
        "native_files_loaded": 64,
        "checkpoint_files_loaded": 2,
        "historical_files_hashed": 0,
        "historical_files_copied": 0,
        "historical_files_transported": 0,
        "new_tensor_files": 0,
        **FLAGS,
    }
    write(run / "tensor-inventory.json", inventory)

    stages = [
        "target-model-loaded",
        "historical-native-validated",
        "candidate-current_endpoint_00576-loaded",
    ]
    stages.extend(f"case-dev-current_endpoint_00576-{index}" for index in range(1, 65))
    stages.extend(["candidate-current_endpoint_00576-complete", "completed"])
    resource = {
        "gpu": {
            "uuid": config["cuda"]["gpu_uuid"],
            "free_bytes": 100,
            "total_bytes": 200,
        },
        "host_memory": {
            "available_bytes": config["cuda"]["minimum_host_available_bytes"],
            "process_rss_bytes": 1,
        },
        "processes": [{"pid": launch_pid, "used_bytes": 1}],
        "own_bytes": 1,
        "free_disk_bytes": config["cuda"]["disk_reserve_bytes"],
        "unix": 2.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 1,
    }
    if tamper_resource:
        resource["processes"] = [
            {"pid": launch_pid, "used_bytes": 1},
            {"pid": launch_pid, "used_bytes": 0},
        ]
    (run / "resources.jsonl").write_text(
        "".join(
            json.dumps({"stage": stage, **resource}, sort_keys=True) + "\n"
            for stage in stages
        )
    )
    admission = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-admission/v1",
        "gpu": {
            "uuid": config["cuda"]["gpu_uuid"],
            "free_bytes": config["cuda"]["minimum_free_bytes"],
            "total_bytes": config["cuda"]["minimum_free_bytes"] + 1,
        },
        "host_memory": {
            "available_bytes": config["cuda"]["minimum_host_available_bytes"],
            "process_rss_bytes": 1,
        },
        "processes": config["cuda"]["external_owner_baseline"],
        "own_bytes": 0,
        "free_disk_bytes": sum(config["tensor_budget"].values()),
        "unix": 1.0,
    }
    write(run / "admission.json", admission)
    controls = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-runtime-controls/v1",
        "seed": config["seed"],
        "deterministic_algorithms": True,
        "cuda_visible_devices": config["cuda"]["gpu_uuid"],
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **FLAGS,
    }
    write(run / "runtime-controls.json", controls)
    candidate = {
        "scope": "dev",
        "label": "current_endpoint_00576",
        "rows": 64,
        "measurements": binding(measurements),
        "adapter_before": binding(
            evaluation / "dev-current_endpoint_00576-adapter-before.json"
        ),
        "adapter_after": binding(
            evaluation / "dev-current_endpoint_00576-adapter-after.json"
        ),
        "adapter_frozen": True,
        "evaluation_seconds": 1.0,
        "case_ids": [case["id"] for case in metadata["fresh_dev_cases"]["cases"]],
        **FLAGS,
    }
    result = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-result/v1",
        "config_sha256": config_sha,
        "cases": 64,
        "evaluation_rows": 64,
        "evaluation": {"current_endpoint_00576": candidate},
        "frozen_cases": {"dev": metadata["fresh_dev_cases"]["cases"]},
        "historical_native_references": config["dev_native_references"],
        "historical_native_references_frozen": config["dev_native_references_frozen"],
        "tensor_inventory": binding(run / "tensor-inventory.json"),
        "checkpoint_identities": binding(run / "checkpoint-identities.json"),
        "seeded_untrained_before": binding(evaluation / "seeded-untrained-before.json"),
        "seeded_untrained_after": binding(evaluation / "seeded-untrained-after.json"),
        "seeded_untrained_frozen": True,
        "resources": binding(run / "resources.jsonl"),
        "model_before": binding(run / "model-before.json"),
        "model_after": binding(run / "model-after.json"),
        "cleanup": binding(run / "cleanup.json"),
        "strict_zero": True,
        "training_performed": False,
        "data_selection_performed": False,
        "source_capture_performed": False,
        "native_reference_creation_performed": False,
        "dev_evaluation_performed": True,
        **FLAGS,
    }
    write(run / "result.json", result)
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-run/v1",
            "pid": launch_pid,
            "started_unix": 2.0,
            "config_sha256": config_sha,
            "worker_id": "gh200",
        },
    )
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-work-complete/v1",
            "pid": launch_pid,
            "completed_unix": 3.0,
            "config_sha256": config_sha,
            "result": binding(run / "result.json"),
            "flags": FLAGS,
        },
    )
    output = str(run)
    args = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        str(root / "code-v1/launch_evaluation.py"),
        "--config",
        str(config_path),
        "--config-sha256",
        config_sha,
        "--monitor",
    ]
    lifecycle = {
        "dispatch.json": {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-dispatch/v1",
            "monitor_pid": monitor_pid,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": output,
            **FLAGS,
        },
        "monitor-launch.json": {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-monitor-launch/v1",
            "monitor_pid": monitor_pid,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": output,
            "arguments": args,
            **FLAGS,
        },
        "launch.json": {
            "pid": launch_pid,
            "monitor_pid": monitor_pid,
            "started_unix": 1.5,
            "timeout_seconds": 900,
            "config_sha256": config_sha,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
    }
    lifecycle["exit.json"] = {
        **lifecycle["launch.json"],
        "finished_unix": 4.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    for name, value in lifecycle.items():
        write(attempt / name, value)
    (attempt / "monitor.log").write_text("monitor\n")
    (attempt / "run.log").write_text("run\n")
    lock = tmp_path / "lock"
    lock.write_text("lock\n")
    return root, aliases, {"stats": stats, "lock": str(lock)}


def execute_remote(
    root: Path, aliases: dict[str, str], host: dict[str, Any]
) -> subprocess.CompletedProcess[str]:
    collector = load("bridge_remote_collector", HERE / "collect_bridge.py")
    needle = "config=read(config_path);config_sha="
    injection = """
aliases=json.loads(sys.argv[3]);fake_stats=json.loads(sys.argv[4]);lock_file=pathlib.Path(sys.argv[5])
original_read=read
def routed_read(path):
 mapped=aliases.get(str(path));return original_read(pathlib.Path(mapped) if mapped else path)
read=routed_read
original_check=phase.check
def routed_check(value):
 mapped=aliases.get(str(value.get('path')))
 if mapped is None:return original_check(value)
 replacement=dict(value);replacement['path']=mapped;return original_check(replacement)
phase.check=routed_check
phase.stat_check=lambda value:pathlib.Path(str(value['path']))
phase.stat_identity=lambda path:fake_stats[str(path)]
statrow=lambda path:fake_stats[str(path)]
original_exists=pathlib.Path.exists
pathlib.Path.exists=lambda self:False if str(self).startswith('/proc/') else original_exists(self)
original_open=pathlib.Path.open
pathlib.Path.open=lambda self,*a,**k:original_open(lock_file,*a,**k) if str(self).endswith('.counterfactual-cuda-fp32.lock') else original_open(self,*a,**k)
class LockStat:
 st_dev=64769;st_ino=19190451
os.fstat=lambda _fd:LockStat()
subprocess.check_output=lambda *_a,**_k:''
"""
    assert collector.REMOTE_CHECK.count(needle) == 1
    script = collector.REMOTE_CHECK.replace(needle, injection + "\n" + needle)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(root),
            "{}",
            json.dumps(aliases),
            json.dumps(host["stats"]),
            host["lock"],
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def test_deployed_remote_check_executes_to_exact_closure(tmp_path: Path) -> None:
    root, aliases, host = stage(tmp_path)
    completed = execute_remote(root, aliases, host)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert (
        payload["closure"]["verdict"]
        == "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE"
    )
    assert len(payload["closure"]["files"]) == 16
    assert len(payload["files"]) == 22
    assert set(payload["transport_bindings"]) == set(payload["files"])
    assert payload["closure"]["source_files_statted"] == 64
    assert payload["closure"]["historical_native_files_statted"] == 64
    assert payload["closure"]["checkpoint_files_statted"] == 2


def test_deployed_remote_check_rejects_coherent_adapter_manifest_tamper(
    tmp_path: Path,
) -> None:
    root, aliases, host = stage(tmp_path, tamper_adapter=True)
    completed = execute_remote(root, aliases, host)
    assert completed.returncode != 0
    assert "model, adapter, or seeded-control identity changed" in completed.stderr


def test_deployed_remote_check_rejects_duplicate_resource_pid(tmp_path: Path) -> None:
    root, aliases, host = stage(tmp_path, tamper_resource=True)
    completed = execute_remote(root, aliases, host)
    assert completed.returncode != 0
    assert "resource evidence changed" in completed.stderr


def test_deployed_remote_check_rejects_token_semantic_tamper(tmp_path: Path) -> None:
    root, aliases, host = stage(tmp_path, tamper_token_semantics=True)
    completed = execute_remote(root, aliases, host)
    assert completed.returncode != 0
    assert "cached suffix token proof changed" in completed.stderr
