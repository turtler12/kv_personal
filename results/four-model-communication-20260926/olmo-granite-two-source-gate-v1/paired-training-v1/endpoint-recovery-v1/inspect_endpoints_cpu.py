"""One-shot CPU integrity inspection of two endpoints from a failed finalization.

This never repairs the failed phase or transports tensor values. Original tensor
files remain read-only; the exclusive journal prevents accidental repeat hashes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import sys
import time
import types
from typing import Any, Mapping


ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/paired-training-v1"
)
CONFIG_SHA = "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
PRODUCER_SHA = "e830c74c811d2f6bca47c46929385396eb49a3122b6ffa5454d9635526f5ac4c"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "promotion_allowed",
        "route_qualified",
        "winner_selected",
    )
}
REQUEST_KEYS = {
    "schema",
    "config",
    "producer",
    "inspection_code",
    "failure_evidence",
    "failure_files",
    "endpoint_stats",
    "original_phase_returncode",
    "metadata_validated",
    "metadata_validation",
    "metadata_review",
    "source_stats_sha256",
    "historical_checkpoint_stats",
    "plan",
    "plan_review",
    "inspection_review",
    "flags",
}


def require(value: Any, message: str) -> None:
    if not value:
        raise ValueError(message)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def identity(path: Path, value: os.stat_result | None = None) -> dict[str, Any]:
    value = path.lstat() if value is None else value
    require(stat.S_ISREG(value.st_mode), "nonregular file")
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def snapshot(path: Path, expected: Mapping[str, Any]) -> bytes:
    require(path.suffix in {".json", ".jsonl", ".log", ".py", ".md"}, "metadata only")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = identity(path, os.fstat(descriptor))
        require(before["bytes"] == expected["bytes"], "metadata size changed")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        require(
            before == identity(path, os.fstat(descriptor)) == identity(path),
            "metadata identity changed",
        )
        require(
            hashlib.sha256(raw).hexdigest() == expected["sha256"],
            "metadata digest changed",
        )
        return raw
    finally:
        os.close(descriptor)


def load_module(path: Path, expected: Mapping[str, Any], name: str) -> Any:
    raw = snapshot(path, expected)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def host_capacity() -> dict[str, int]:
    memory = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    }
    rss = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmRSS:")
    )
    require(
        memory["MemAvailable"] >= 64 << 30 and rss <= 64 << 30,
        "CPU resource bound exceeded",
    )
    return {"host_available_bytes": memory["MemAvailable"], "process_rss_bytes": rss}


def inspect_state(
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
    config: Mapping[str, Any],
    roster: Any,
    torch: Any,
    last_alpha_digest: str | None,
) -> dict[str, Any]:
    expected_scalars = {
        key: value
        for key, value in metadata.items()
        if key not in {"checkpoint", "adapter_manifest"}
    }
    require(
        set(payload) == set(expected_scalars) | {"state_dict"},
        "checkpoint fields changed",
    )
    require(
        {key: payload[key] for key in expected_scalars} == expected_scalars,
        "checkpoint scalar metadata changed",
    )
    state = payload["state_dict"]
    require(isinstance(state, dict), "checkpoint state missing")
    treatment = metadata["arm"] == "two_source_scalar_gate_pure_kl"
    rows = metadata["adapter_manifest"]["tensors"]
    floating_names = [row["name"] for row in rows]
    require(len(set(floating_names)) == len(rows), "duplicate manifest names")
    buffers = {"selected": config["primary_mapping"]}
    if treatment:
        buffers["secondary_selected"] = config["secondary_mapping"]
    require(
        set(state) == set(floating_names) | set(buffers),
        "complete tensor inventory changed",
    )
    require(("alpha" in floating_names) is treatment, "alpha inventory changed")
    floating = []
    for row in rows:
        tensor = state[row["name"]]
        require(
            isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu",
            "non-CPU tensor",
        )
        require(
            tensor.dtype == torch.float32
            and row["dtype"] == "torch.float32"
            and row["device"] == "cuda",
            "floating dtype/original device changed",
        )
        require(
            list(tensor.shape) == row["shape"] and tensor.numel() == row["count"],
            "floating geometry changed",
        )
        digest, finite = roster._tensor_digest(torch, tensor)
        require(
            finite is True and row["finite"] is True and digest == row["native_sha256"],
            "floating value digest changed",
        )
        floating.append(
            {
                key: row[key]
                for key in (
                    "name",
                    "shape",
                    "dtype",
                    "count",
                    "native_sha256",
                    "finite",
                )
            }
        )
    integer = []
    for name, expected in buffers.items():
        tensor = state[name]
        require(
            isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu",
            "non-CPU integer buffer",
        )
        require(
            tensor.dtype == torch.int64 and list(tensor.shape) == [40],
            "integer buffer geometry changed",
        )
        require(tensor.tolist() == expected, "integer mapping changed")
        integer.append(
            {
                "name": name,
                "shape": [40],
                "dtype": "torch.int64",
                "count": 40,
                "canonical_values_sha256": canonical(expected),
                "equal_to_config": True,
            }
        )
    if treatment:
        require(list(state["alpha"].shape) == [40], "alpha shape changed")
        require(
            canonical(state["alpha"].tolist()) == last_alpha_digest,
            "last-update alpha digest changed",
        )
    else:
        require(last_alpha_digest is None, "control alpha digest unexpected")
    return {
        "complete_state_names": sorted(state),
        "floating": floating,
        "integer_buffers": integer,
        "all_floats_finite": True,
        "alpha_update_digest_verified": treatment,
        "tensor_values_transported": 0,
    }


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def valid_binding(value: Any, path: Path | None = None) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"path", "bytes", "sha256"}
        and isinstance(value["path"], str)
        and Path(value["path"]).is_absolute()
        and (path is None or value["path"] == str(path))
        and type(value["bytes"]) is int
        and value["bytes"] > 0
        and isinstance(value["sha256"], str)
        and len(value["sha256"]) == 64
        and all(c in "0123456789abcdef" for c in value["sha256"])
    )


def same_binding_content(left: Any, right: Any) -> bool:
    return (
        valid_binding(left)
        and valid_binding(right)
        and all(left[k] == right[k] for k in ("bytes", "sha256"))
    )


def verify_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate all staged prerequisites before creating output or opening tensors."""
    require(set(request) == REQUEST_KEYS, "exact inspection request fields changed")
    require(
        request["schema"]
        == "olmo-granite-two-source-gate-endpoint-inspection-request/v1",
        "request schema changed",
    )
    require(
        request["flags"] == FLAGS
        and request["metadata_validated"] is True
        and request["original_phase_returncode"] == 1,
        "request claim flags changed",
    )
    code = ROOT / "endpoint-recovery-v1/code-v1"
    names = {
        "inspection_code": "inspect_endpoints_cpu.py",
        "plan": "RECOVERY-PLAN.md",
        "plan_review": "recovery-plan-review-v1.json",
        "inspection_review": "inspection-code-review-v1.json",
        "metadata_review": "metadata-validator-review-v1.json",
        "metadata_validation": "metadata-validation-result-v1.json",
        "failure_evidence": "failure-evidence-v1.json",
    }
    staged = {}
    for key, name in names.items():
        require(
            valid_binding(request[key], code / name),
            "staged prerequisite binding changed: " + key,
        )
        raw = snapshot(code / name, request[key])
        if name.endswith(".json"):
            staged[key] = json.loads(raw)
    require(
        request["plan"]["sha256"]
        == "238af854078361de5faa125cbaba0991cdab99a5922ee8c3cad6cb26c5e59f25",
        "recovery plan changed",
    )
    require(
        request["failure_evidence"]["sha256"]
        == "6f407222e3b775d5a82afbb00791341f2a920de8d5c828c01cf28897afe79b5a",
        "failure evidence changed",
    )
    require(
        valid_binding(request["config"], ROOT / "code-v1/protocol-h100-v1.json")
        and request["config"]["sha256"] == CONFIG_SHA,
        "failed config binding changed",
    )
    require(
        valid_binding(request["producer"], ROOT / "code-v1/training_phase.py")
        and request["producer"]["sha256"] == PRODUCER_SHA,
        "failed producer binding changed",
    )
    for key, schema, verdict in (
        (
            "plan_review",
            "endpoint-recovery-plan-review",
            "APPROVE_CPU_ONLY_ENDPOINT_RECOVERY_PLAN",
        ),
        (
            "inspection_review",
            "endpoint-inspection-code-review",
            "APPROVE_CPU_ONLY_ENDPOINT_INSPECTION",
        ),
        (
            "metadata_review",
            "endpoint-metadata-validator-review",
            "APPROVE_METADATA_REPLAY_FOR_CPU_ENDPOINT_INSPECTION",
        ),
    ):
        value = staged[key]
        require(
            value.get("schema") == "olmo-granite-two-source-gate-" + schema + "/v1"
            and value.get("verdict") == verdict,
            "review schema/verdict changed: " + key,
        )
        require(
            value.get("approved") is True and all(value.get(k) is False for k in FLAGS),
            "independent approval required: " + key,
        )
    require(
        same_binding_content(staged["plan_review"].get("plan"), request["plan"]),
        "reviewed plan differs from staged plan",
    )
    require(
        same_binding_content(
            staged["inspection_review"].get("inspector"), request["inspection_code"]
        ),
        "reviewed inspector differs from staged inspector",
    )
    require(
        same_binding_content(
            staged["metadata_review"].get("validated_result"),
            request["metadata_validation"],
        ),
        "reviewed metadata result differs from staged result",
    )
    validation = staged["metadata_validation"]
    failure = staged["failure_evidence"]
    require(
        validation.get("schema")
        == "olmo-granite-two-source-gate-paired-endpoint-recovery-validation/v1"
        and validation.get("config_sha256") == CONFIG_SHA,
        "metadata validation lineage changed",
    )
    require(
        all(validation.get(k) is False for k in FLAGS),
        "metadata qualification flags changed",
    )
    require(
        same_binding_content(
            validation.get("failure_evidence"), request["failure_evidence"]
        ),
        "validated failure binding changed",
    )
    require(
        validation.get("raw_failure_response") == failure.get("raw_response")
        and failure["raw_response"]["sha256"]
        == "e42073ca58a39fcd3261e75e9cad709887c5f4019bffa3249812436feac30d55",
        "raw failure lineage changed",
    )
    require(
        validation.get("failure_files_verified") == 26
        and validation.get("updates_verified_per_arm") == 2048
        and validation.get("source_records_verified") == 2048
        and validation.get("resource_rows_verified") == 4098
        and validation.get("strict_zero_cleanups_verified") == 2,
        "validated counters changed",
    )
    require(
        failure.get("files") == request["failure_files"]
        and len(request["failure_files"]) == 26,
        "failure metadata inventory changed",
    )
    arms = ["contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl"]
    require(
        validation.get("arms") == arms and set(request["endpoint_stats"]) == set(arms),
        "recovery arms changed",
    )
    require(
        validation.get("lifecycle")
        == {
            "monitor_pid": 529411,
            "child_pid": 529412,
            "returncode": 1,
            "child_reaped": True,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
        },
        "validated failed lifecycle changed",
    )
    require(
        failure.get("task_pids_absent") == [529411, 529412]
        and failure.get("original_lock_released") is True
        and failure.get("protected_pid_present") is True
        and failure.get("tensor_content_hashes") == 0
        and failure.get("tensor_values_loaded") == 0,
        "failure physical boundary changed",
    )
    require(
        sorted(request["endpoint_stats"].values(), key=lambda v: v["path"])
        == sorted(failure["tensor_stat_inventory"], key=lambda v: v["path"]),
        "endpoint stat anchor changed",
    )
    stats = validation["source_stat_identities"]
    require(
        len(stats) == 2048
        and len({v["path"] for v in stats}) == 2048
        and canonical(sorted(stats, key=lambda v: v["path"]))
        == request["source_stats_sha256"],
        "source stat anchor changed",
    )
    checkpoints = {
        row["path"]: row
        for row in (
            validation["initialized_checkpoint_stat"],
            validation["seeded_control_checkpoint_stat"],
        )
    }
    require(
        request["historical_checkpoint_stats"] == checkpoints,
        "historical checkpoint anchors changed",
    )
    return staged


def verify_endpoint_binding(
    binding: Any, expected_stat: Mapping[str, Any], path: Path
) -> None:
    require(valid_binding(binding, path), "exact endpoint checkpoint binding changed")
    require(
        set(expected_stat) == {"path", "bytes", "device", "inode", "mtime_ns"},
        "endpoint stat fields changed",
    )
    require(
        expected_stat["path"] == str(path)
        and binding["bytes"] == expected_stat["bytes"],
        "endpoint binding/stat size mismatch",
    )
    require(
        all(
            type(expected_stat[k]) is int and expected_stat[k] > 0
            for k in ("bytes", "device", "inode", "mtime_ns")
        )
        and expected_stat["bytes"] <= 1 << 30,
        "endpoint stat geometry changed",
    )


def inspect(request: Mapping[str, Any]) -> dict[str, Any]:
    import fcntl
    import subprocess

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    staged = verify_request(request)
    snapshot(Path(__file__), request["inspection_code"])
    require(
        request["config"]["path"] == str(ROOT / "code-v1/protocol-h100-v1.json")
        and request["config"]["sha256"] == CONFIG_SHA,
        "wrong failed config",
    )
    require(request["producer"]["sha256"] == PRODUCER_SHA, "producer changed")
    require(
        request["original_phase_returncode"] == 1
        and request["metadata_validated"] is True,
        "metadata replay required",
    )
    require(request["flags"] == FLAGS, "qualification flags changed")
    for pid in (529411, 529412):
        require(not Path("/proc", str(pid)).exists(), "original task still exists")
    require(Path("/proc/68068").exists(), "protected service missing")
    initial_capacity = host_capacity()
    out = ROOT / "endpoint-recovery-v1/inspection-v1"
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "request.json", request)
    journal = out / "hash-journal.jsonl"

    def record(value: Any) -> None:
        with journal.open("a") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    lock_path = ROOT.parent.parent / ".counterfactual-cuda-fp32.lock"
    lock_fd = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        lock_stat = os.fstat(lock_fd)
        require(
            (lock_stat.st_dev, lock_stat.st_ino) == (64769, 30718008),
            "original lock changed",
        )
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owners = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        require(
            len(owners) == 2 and all(int(row.split(",")[1]) == 68068 for row in owners),
            "unexpected GPU owners",
        )
        raw_config = snapshot(Path(request["config"]["path"]), request["config"])
        config = json.loads(raw_config)
        producer = load_module(
            Path(request["producer"]["path"]),
            request["producer"],
            "failed_paired_producer_for_validation",
        )
        validated = producer.validate_config(
            config, Path(request["config"]["path"]), CONFIG_SHA, raw_config
        )
        originals = {}
        for name, binding in request["failure_files"].items():
            require(
                binding["path"] == str(ROOT / "attempt-v1" / name)
                and ".." not in Path(name).parts,
                "original metadata path changed",
            )
            originals[name] = snapshot(Path(binding["path"]), binding)
        require(len(originals) == 26, "failure metadata inventory changed")
        stat_rows = sorted(
            (row["stat_identity"] for row in validated["source_records"].values()),
            key=lambda row: row["path"],
        )
        require(len(stat_rows) == 2048, "source stat count changed")
        # The frozen producer validator above already checks every historical stat.
        checkpoints = validated["checkpoint_identities"]
        require(len(checkpoints) == 2, "historical checkpoint stat count changed")
        require(
            canonical(stat_rows) == request["source_stats_sha256"]
            and checkpoints == request["historical_checkpoint_stats"],
            "live historical stat closure differs from validated request",
        )
        # Validate BOTH endpoint bindings before the first endpoint is opened.
        for arm in config["training"]["arms"]:
            prefix = f"run-v1/training/{arm}/"
            metadata = json.loads(
                originals[prefix + f"adapter-endpoint-{arm}-02048.json"]
            )
            endpoint_path = (
                ROOT / "attempt-v1" / prefix / f"adapter-endpoint-{arm}-02048.pt"
            )
            verify_endpoint_binding(
                metadata.get("checkpoint"),
                request["endpoint_stats"][arm],
                endpoint_path,
            )
            if arm == "two_source_scalar_gate_pure_kl":
                last = json.loads(originals[prefix + "updates.jsonl"].splitlines()[-1])
                require(
                    last["alpha_parameter_sha256"]
                    == staged["metadata_validation"]["last_alpha"]["sha256"],
                    "validated last alpha digest changed",
                )
        roster = load_module(
            Path(config["helpers"]["roster_runtime"]["path"]),
            config["helpers"]["roster_runtime"],
            "failed_paired_roster_for_inspection",
        )
        import torch

        torch.set_num_threads(4)
        require(
            not torch.cuda.is_initialized(), "CUDA initialized during CPU inspection"
        )
        endpoints = {}
        for arm in config["training"]["arms"]:
            host_capacity()
            prefix = f"run-v1/training/{arm}/"
            metadata = json.loads(
                originals[prefix + f"adapter-endpoint-{arm}-02048.json"]
            )
            path = Path(metadata["checkpoint"]["path"])
            require(
                path
                == ROOT / "attempt-v1" / prefix / f"adapter-endpoint-{arm}-02048.pt",
                "endpoint path changed",
            )
            expected_stat = request["endpoint_stats"][arm]
            verify_endpoint_binding(metadata["checkpoint"], expected_stat, path)
            require(
                identity(path) == expected_stat
                and 0 < expected_stat["bytes"] <= 1 << 30,
                "endpoint stat changed",
            )
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                require(
                    identity(path, os.fstat(descriptor)) == expected_stat,
                    "opened endpoint stat changed",
                )
                record(
                    {
                        "arm": arm,
                        "event": "hash_started",
                        "stat": expected_stat,
                        "unix": time.time(),
                    }
                )
                digest = hashlib.sha256()
                with os.fdopen(descriptor, "rb", closefd=False) as stream:
                    while chunk := stream.read(8 << 20):
                        digest.update(chunk)
                    measured = digest.hexdigest()
                    record(
                        {
                            "arm": arm,
                            "event": "hash_finished",
                            "sha256": measured,
                            "unix": time.time(),
                        }
                    )
                    require(
                        measured == metadata["checkpoint"]["sha256"],
                        "endpoint producer digest mismatch",
                    )
                    stream.seek(0)
                    payload = torch.load(stream, map_location="cpu", weights_only=True)
                require(
                    identity(path, os.fstat(descriptor))
                    == expected_stat
                    == identity(path),
                    "endpoint changed during same-FD inspection",
                )
                updates = originals[prefix + "updates.jsonl"].splitlines()
                last = json.loads(updates[-1])
                result = inspect_state(
                    payload,
                    metadata,
                    config,
                    roster,
                    torch,
                    last["alpha_parameter_sha256"],
                )
                endpoints[arm] = {
                    "file": metadata["checkpoint"],
                    "stat_identity": expected_stat,
                    "state_inspection": result,
                }
                record(
                    {"arm": arm, "event": "inspection_finished", "unix": time.time()}
                )
                del payload
                gc.collect()
            finally:
                os.close(descriptor)
        require(
            not torch.cuda.is_initialized(), "CUDA initialized during CPU inspection"
        )
        final_capacity = host_capacity()
        require(
            all(identity(Path(row["path"])) == row for row in stat_rows),
            "historical source stat changed after inspection",
        )
        require(
            all(identity(Path(path)) == value for path, value in checkpoints.items()),
            "historical checkpoint stat changed after inspection",
        )
        require(
            all(
                identity(Path(value["stat_identity"]["path"])) == value["stat_identity"]
                for value in endpoints.values()
            ),
            "endpoint stat changed after inspection",
        )
        require(Path("/proc/68068").exists(), "protected service disappeared")
        result = {
            "schema": "olmo-granite-two-source-gate-endpoint-cpu-inspection/v1",
            "inspection_passed": True,
            "request_sha256": canonical(request),
            "config_sha256": CONFIG_SHA,
            "endpoints": endpoints,
            "source_files_statted": 2048,
            "source_stats_sha256": canonical(stat_rows),
            "historical_checkpoint_stats": checkpoints,
            "historical_tensor_hashes": 0,
            "new_endpoint_collector_hashes": 2,
            "new_endpoint_cpu_loads": 2,
            "tensor_values_transported": 0,
            "cuda_initialized": False,
            "gpu_execution": False,
            "original_phase_returncode": 1,
            "original_phase_accepted": False,
            "post_treatment_model_manifest_available": False,
            "strict_zero_cleanups": 2,
            "task_pids_absent": [529411, 529412],
            "protected_pid_present": 68068,
            "lock_identity": {"device": 64769, "inode": 30718008},
            "original_lock_acquired": True,
            "initial_capacity": initial_capacity,
            "final_capacity": final_capacity,
            "gpu_owners": owners,
            "inspection_pid": os.getpid(),
            "completed_unix": time.time(),
            **FLAGS,
        }
        write_new(out / "result.json", result)
        return result
    except BaseException as error:
        write_new(
            out / "FAILED.json",
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "retry_hashes_allowed": False,
                **FLAGS,
            },
        )
        raise
    finally:
        os.close(lock_fd)


def main() -> None:
    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("endpoint inspection exceeded 600 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    try:
        result = inspect(json.loads(sys.argv[1]))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
