from __future__ import annotations

import ast
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
if "operate" not in sys.modules:
    if (HERE / "operate.py").exists():
        OPERATE_SPEC = importlib.util.spec_from_file_location(
            "operate", HERE / "operate.py"
        )
        assert OPERATE_SPEC and OPERATE_SPEC.loader
        OPERATE = importlib.util.module_from_spec(OPERATE_SPEC)
        OPERATE_SPEC.loader.exec_module(OPERATE)
    else:
        OPERATE = ModuleType("operate")
        setattr(OPERATE, "ROOT", HERE)
        setattr(OPERATE, "REMOTE", Path("/remote/training-resource-contract-v1"))
        setattr(OPERATE, "transport", lambda: None)
    sys.modules["operate"] = OPERATE
SPEC = importlib.util.spec_from_file_location(
    "route_training_collect_v2", HERE / "collect_training.py"
)
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


PREFIX_IDS = list(range(12))
CONTINUATION_IDS = list(range(100, 165))
TARGET_IDS = CONTINUATION_IDS[1:]


def _render_checks() -> dict[str, Any]:
    return {
        "granite": {
            "prefix_ids": {"count": 12, "sha256": collector.canonical(PREFIX_IDS)},
            "continuation_ids": {
                "count": 65,
                "sha256": collector.canonical(CONTINUATION_IDS),
            },
            "target_ids": {"count": 64, "sha256": collector.canonical(TARGET_IDS)},
        }
    }


def _trace(*, cached: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    consumed = (
        CONTINUATION_IDS[:-1] if cached else [*PREFIX_IDS, *CONTINUATION_IDS[:-1]]
    )
    proof = {
        "execution_kind": "cached_suffix" if cached else "native_full",
        "prefix_tokens": 12,
        "cache_tokens_consumed": 12 if cached else 0,
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": collector.canonical([consumed]),
        "target_ids": TARGET_IDS,
        "target_ids_sha256": collector.canonical([TARGET_IDS]),
        "scored_tokens": 64,
    }
    return [
        {
            "model_id": "granite",
            "model_artifacts_sha256": (
                "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
            ),
            "purpose": (
                "pure_kl_coverage_pure_kl_mapped"
                if cached
                else "pure_kl_coverage_pure_kl_teacher"
            ),
            "cache_present": cached,
            "input_tokens": len(consumed),
            "input_ids_sha256": collector.canonical([consumed]),
            "process_id": 42,
            "prefix_tokens_forwarded": 0 if cached else 12,
            "used_native_prefix": not cached,
            "generated_native_prefix": not cached,
            "cache_seq_length": 12 if cached else 0,
        }
    ], proof


def _update() -> dict[str, Any]:
    teacher_trace, teacher_proof = _trace(cached=False)
    mapped_trace, mapped_proof = _trace(cached=True)
    return {
        "step": 1,
        "epoch": 1,
        "case_id": "case-1",
        "objective": collector.OBJECTIVE,
        "ce": 1.0,
        "kl_native_to_mapped": 0.2,
        "normalized_prefix_cache_mse": 0.3,
        "loss": 0.2,
        "pre_clip_grad_norm": 1.0,
        "clip_norm": 1.0,
        "clip_applied": False,
        "clip_scale": 1.0,
        "input_cache_gradient_norm": 0.4,
        "input_cache_gradient_tensors": 80,
        "scored_tokens": 64,
        "target_ids_sha256": collector.canonical(TARGET_IDS),
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "teacher_forward_calls": 1,
        "mapped_forward_calls": 1,
        "source_mappings": 1,
        "optimizer_updates": 1,
        "source_frozen": True,
        "recipient_frozen": True,
        "arm": "contemporaneous_primary_pure_kl",
        "alpha_parameter_norm": None,
        "alpha_parameter_sha256": None,
        **collector.FLAGS,
    }


def test_update_contract_accepts_actual_train_core_shape() -> None:
    collector.validate_training_update(
        _update(),
        {
            "step": 1,
            "epoch": 1,
            "case_id": "case-1",
            "render_checks": _render_checks(),
            "arm": "contemporaneous_primary_pure_kl",
        },
    )


def test_update_contract_accepts_active_clipping_proof() -> None:
    row = _update()
    row.update(pre_clip_grad_norm=2.0, clip_applied=True, clip_scale=0.5)
    collector.validate_training_update(
        row,
        {
            "step": 1,
            "epoch": 1,
            "case_id": "case-1",
            "render_checks": _render_checks(),
            "arm": "contemporaneous_primary_pure_kl",
        },
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clip_norm", 0.5),
        ("clip_applied", "false"),
        ("clip_applied", True),
        ("clip_scale", 0.5),
    ],
)
def test_update_contract_rejects_hostile_clip_proof(field: str, value: Any) -> None:
    row = _update()
    row[field] = value
    with pytest.raises(ValueError, match="clip evidence"):
        collector.validate_training_update(
            row,
            {
                "step": 1,
                "epoch": 1,
                "case_id": "case-1",
                "render_checks": _render_checks(),
                "arm": "contemporaneous_primary_pure_kl",
            },
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clip_norm", 0.5),
        ("clip_applied", "false"),
        ("clip_applied", True),
        ("clip_scale", 0.5),
    ],
)
def test_serialized_remote_checker_rejects_hostile_clip_proof(
    field: str, value: Any
) -> None:
    tree = ast.parse(collector.REMOTE_CHECK)
    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "clipproof"
    )
    namespace: dict[str, Any] = {"math": __import__("math")}
    exec(
        compile(ast.Module(body=[definition], type_ignores=[]), "clipproof", "exec"),
        namespace,
    )
    baseline = _update()
    namespace["clipproof"](baseline)
    baseline[field] = value
    with pytest.raises(RuntimeError, match="clip evidence"):
        namespace["clipproof"](baseline)


def test_token_replay_accepts_actual_frozen_continuation_helper() -> None:
    scoring_path = (
        HERE.parents[1] / "native-relative-transfer-v1/continuation_scoring.py"
    )
    spec = importlib.util.spec_from_file_location(
        "frozen_continuation_scoring", scoring_path
    )
    assert spec and spec.loader
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    for cached in (False, True):
        consumed = (
            CONTINUATION_IDS[:-1] if cached else [*PREFIX_IDS, *CONTINUATION_IDS[:-1]]
        )
        trace = [
            {
                "input_tokens": len(consumed),
                "input_ids_sha256": collector.canonical([consumed]),
                "cache_present": cached,
                "cache_seq_length": 12 if cached else 0,
                "prefix_tokens_forwarded": 0 if cached else 12,
                "used_native_prefix": not cached,
                "generated_native_prefix": not cached,
            }
        ]
        proof = scoring.validate_execution(
            trace,
            12,
            CONTINUATION_IDS,
            execution_kind="cached_suffix" if cached else "native_full",
            prefix_ids=None if cached else PREFIX_IDS,
        )
        collector.validate_token_proof(
            {"target_ids_sha256": collector.canonical(TARGET_IDS)},
            trace[0],
            proof,
            _render_checks()["granite"],
            cached=cached,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_ids_sha256", "0" * 64, "digest"),
        ("target_ids_sha256", "0" * 64, "digest"),
        ("consumed_input_ids", [999, *CONTINUATION_IDS[:-2]], "continuation"),
    ],
)
def test_token_replay_rejects_hostile_proof_mutations(
    field: str, value: Any, message: str
) -> None:
    trace, proof = _trace(cached=True)
    proof[field] = value
    if field == "input_ids_sha256":
        trace[0]["input_ids_sha256"] = value
    elif field == "consumed_input_ids":
        proof["input_ids_sha256"] = collector.canonical([value])
        trace[0]["input_ids_sha256"] = proof["input_ids_sha256"]
    with pytest.raises(ValueError, match=message):
        collector.validate_token_proof(
            {"target_ids_sha256": collector.canonical(TARGET_IDS)},
            trace[0],
            proof,
            _render_checks()["granite"],
            cached=True,
        )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("objective",), "cross_entropy", "counters"),
        (("mapped_suffix_only_proof", "execution_kind"), "native_full", "suffix"),
        (("teacher_forward_trace", 0, "cache_present"), True, "trace"),
        (("teacher_forward_trace", 0, "purpose"), "wrong", "trace"),
        (("teacher_forward_trace", 0, "input_tokens"), 75, "trace"),
        (("mapped_forward_trace", 0, "generated_native_prefix"), True, "suffix"),
        (("mapped_suffix_only_proof", "input_tokens"), 63, "trace"),
        (("input_cache_gradient_norm",), 0.0, "gradients"),
        (("loss",), 0.3, "loss arithmetic"),
    ],
)
def test_update_contract_rejects_causal_mutations(
    path: tuple[Any, ...], value: Any, message: str
) -> None:
    row = _update()
    current: Any = row
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        collector.validate_training_update(
            row,
            {
                "step": 1,
                "epoch": 1,
                "case_id": "case-1",
                "render_checks": _render_checks(),
                "arm": "contemporaneous_primary_pure_kl",
            },
        )


def test_remote_checker_closes_metadata_before_two_endpoint_hashes() -> None:
    source = collector.REMOTE_CHECK
    metadata = source.index("'phase':'prehash-metadata-validated'")
    source_stat = source.index("source_stats=[]")
    endpoint_hash = source.index("endpoint_bindings={};endpoint_stats={}")
    assert metadata < source_stat < endpoint_hash
    assert "tensor_files!=expected_tensors" in source
    assert "before!=after" in source
    assert "'endpoint_stats':endpoint_stats" in source
    assert "initialized_checkpoint_rehashed':False" in source
    assert "seeded_control_checkpoint_rehashed':False" in source
    assert "new_endpoint_files_rehashed':2" in source
    assert "signal.alarm(600)" in source
    assert "timeout=600" not in source  # local timeout is tested through main below


def test_remote_checker_executes_staged_driver_validation_before_metadata() -> None:
    source = collector.REMOTE_CHECK
    compile(source, "REMOTE_CHECK", "exec")
    import_driver = source.index("driver_path=code/'training_phase.py'")
    validate = source.index("phase.validate_config(config,config_path,config_sha,")
    metadata = source.index("'phase':'prehash-metadata-validated'")
    assert import_driver < validate < metadata
    assert "eval_phase.py" not in source


def test_serialized_remote_checker_really_imports_and_calls_staged_validator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "remote"
    code = root / "code-v1"
    code.mkdir(parents=True)
    driver = code / "training_phase.py"
    driver.write_text(
        "def validate_config(config, path, claimed, raw):\n"
        "    assert config == {'sentinel': True}\n"
        "    raise RuntimeError('ACTUAL_STAGED_VALIDATOR_CALLED')\n"
    )
    config = code / "protocol-h100-v1.json"
    config.write_text('{"sentinel": true}\n')
    installed = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (driver, config)
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            collector.REMOTE_CHECK,
            str(root),
            json.dumps(installed),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "ACTUAL_STAGED_VALIDATOR_CALLED" in completed.stderr
    assert "prehash-metadata-validated" not in completed.stderr


def test_actual_remote_endpoint_hasher_rejects_same_size_replacement_and_symlink(
    tmp_path: Path,
) -> None:
    tree = ast.parse(collector.REMOTE_CHECK)
    wanted = {"snapshot", "sha", "bind", "stat", "hash_new_endpoint"}
    definitions: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace: dict[str, Any] = {
        "hashlib": hashlib,
        "os": os,
        "snapshots": {},
    }
    exec(
        compile(ast.Module(body=definitions, type_ignores=[]), "hasher", "exec"),
        namespace,
    )
    endpoint = tmp_path / "endpoint.pt"
    endpoint.write_bytes(b"AAAA")
    expected = namespace["bind"](endpoint)
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"BBBB")
    real_bind = namespace["bind"]

    def replacing_bind(path: Path) -> dict[str, Any]:
        value = real_bind(path)
        os.replace(replacement, path)
        return value

    namespace["bind"] = replacing_bind
    with pytest.raises(RuntimeError, match="endpoint tensor changed"):
        namespace["hash_new_endpoint"](endpoint, expected, 10)

    target = tmp_path / "target.pt"
    target.write_bytes(b"CCCC")
    link = tmp_path / "link.pt"
    link.symlink_to(target)
    namespace["bind"] = real_bind
    with pytest.raises(RuntimeError, match="nonregular"):
        namespace["hash_new_endpoint"](link, real_bind(target), 10)


def test_remote_checker_preserves_initialized_identity_until_physical_stat() -> None:
    source = collector.REMOTE_CHECK
    assert (
        "identity=read(run/'training/initialized-checkpoint-identity.json')" in source
    )
    assert "\n identity=os.fstat" not in source
    assert "lock_identity=os.fstat" in source
    assert (
        source.index("lock_identity=os.fstat")
        < source.index("init_stat!=identity['initialized']")
        < source.index("endpoint_bindings={};endpoint_stats={}")
    )

    # Real-shaped producer evidence must remain a mapping through the final stat check.
    observed = {
        "path": "/remote/initialized-start.pt",
        "bytes": 123,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    identity = {
        "schema": "olmo-granite-selected-layer-initialized-checkpoint-identity/v1",
        "binding": {"path": observed["path"], "bytes": 123, "sha256": "a" * 64},
        "before": observed,
        "after": observed,
        "seeded_control_binding": {
            "path": "/remote/control.pt",
            "bytes": 123,
            "sha256": "b" * 64,
        },
        "seeded_control_before": observed,
        "seeded_control_after": observed,
        "unchanged": True,
        **collector.FLAGS,
    }
    assert identity["before"] == observed == identity["after"]


def _resource() -> dict[str, Any]:
    return {
        "stage": "target-model-loaded",
        "gpu": {"uuid": collector.CUDA["gpu_uuid"]},
        "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1},
        "processes": [
            {"pid": collector.CUDA["protected_pid"], "used_bytes": 1},
            {"pid": 42, "used_bytes": 2},
        ],
        "own_bytes": 2,
        "free_disk_bytes": 100 << 30,
        "unix": 1.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 1,
    }


def test_resource_owner_contract_rejects_foreign_owner_and_wrong_sum() -> None:
    collector.validate_resource_row(_resource(), 42)
    foreign = _resource()
    foreign["processes"].append({"pid": 99, "used_bytes": 3})
    with pytest.raises(ValueError, match="owners"):
        collector.validate_resource_row(foreign, 42)
    wrong_sum = _resource()
    wrong_sum["own_bytes"] = 3
    with pytest.raises(ValueError, match="own-bytes"):
        collector.validate_resource_row(wrong_sum, 42)


def _acceptance_fixture() -> tuple[dict[str, Any], ...]:
    capture_sha, capture_physical_sha = "a" * 64, "b" * 64
    init_sha, init_physical_sha = "c" * 64, "d" * 64
    capture = {
        "schema": "olmo-granite-route-source-capture-result/v1",
        "config_sha256": "e" * 64,
        **collector.FLAGS,
    }
    capture_acceptance = {
        "schema": "olmo-granite-route-source-capture-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_SOURCE_CAPTURE_PHASE",
        "approved": True,
        "config_sha256": capture["config_sha256"],
        "result": {"sha256": capture_sha},
        "physical_closure": {"sha256": capture_physical_sha},
        **collector.FLAGS,
    }
    capture_physical = {
        "schema": "olmo-granite-route-source-capture-physical-closure/v1",
        "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "config": {"sha256": capture["config_sha256"]},
        "result": {"sha256": capture_sha},
        **collector.FLAGS,
    }
    init_result = {"mapping": "primary_monotone", **collector.FLAGS}
    init_acceptance = {
        "schema": "olmo-granite-selected-layer-initialization-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION",
        "approved": True,
        "result": {"sha256": init_sha},
        "physical_closure": {"sha256": init_physical_sha},
        **collector.FLAGS,
    }
    init_physical = {
        "verdict": "PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE",
        "historical_tensor_files_rehashed": 0,
        "new_checkpoint_files_hashed": 2,
        **collector.FLAGS,
    }
    bindings = {
        "capture_result": {"sha256": capture_sha},
        "capture_physical_closure": {"sha256": capture_physical_sha},
        "initialization_result": {"sha256": init_sha},
        "initialization_physical_closure": {"sha256": init_physical_sha},
    }
    return (
        capture,
        capture_acceptance,
        capture_physical,
        init_result,
        init_acceptance,
        init_physical,
        bindings,
    )


@pytest.mark.parametrize(
    ("record", "key", "bad"),
    [
        (1, "schema", "wrong/v1"),
        (1, "verdict", "REJECT"),
        (4, "verdict", "REJECT"),
    ],
)
def test_acceptance_headers_reject_wrong_schema_verdict_or_config(
    record: int, key: str, bad: Any
) -> None:
    values = list(_acceptance_fixture())
    collector.validate_acceptance_headers(*values)
    values[record][key] = bad
    with pytest.raises(ValueError, match="lineage"):
        collector.validate_acceptance_headers(*values)


def test_acceptance_headers_reject_wrong_result_or_flags() -> None:
    values = list(_acceptance_fixture())
    values[1]["result"] = {"sha256": "0" * 64}
    with pytest.raises(ValueError, match="lineage"):
        collector.validate_acceptance_headers(*values)
    values = list(_acceptance_fixture())
    values[3]["quality_certified"] = True
    with pytest.raises(ValueError, match="flags"):
        collector.validate_acceptance_headers(*values)


def test_main_uses_bounded_remote_timeout_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = tmp_path / "upload-manifest-v1.json"
    manifest.write_text("{}")
    (tmp_path / "upload-v1").mkdir()
    copied = tmp_path / "collect_training.py"
    copied.write_bytes((HERE / "collect_training.py").read_bytes())
    observed: dict[str, Any] = {}

    class Failure(RuntimeError):
        returncode = 7
        stdout = "out"
        stderr = "err"

    def remote(*args: Any, **kwargs: Any) -> Any:
        observed.update(args=args, kwargs=kwargs)
        raise Failure("remote failed")

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector, "__file__", str(copied))
    monkeypatch.setattr(collector, "validate_upload_manifest", lambda *_: {})
    monkeypatch.setitem(
        sys.modules,
        "operate_training",
        SimpleNamespace(
            REMOTE=Path("/remote/paired-training-v1"),
            transport=lambda: SimpleNamespace(_remote_python=remote),
        ),
    )
    with pytest.raises(RuntimeError, match="paired training closure failed"):
        collector._collect()
    assert observed["kwargs"]["timeout"] == 600
    failure = __import__("json").loads(
        (tmp_path / "paired-training-collector-error-v1.json").read_text()
    )
    assert failure["returncode"] == 7
    assert failure["stdout_tail"] == "out"
    assert failure["stderr_tail"] == "err"
    assert failure["quality_certified"] is False


def _remote_payload(remote_root: Path) -> tuple[bytes, dict[str, str]]:
    attempt = remote_root / "attempt-v1"
    installed = {"protocol-h100-v1.json": "a" * 64}
    endpoint_bindings = {
        arm: {
            "path": str(
                attempt / "run-v1/training" / arm / f"adapter-endpoint-{arm}-02048.pt"
            ),
            "bytes": 4,
            "sha256": ("b" if index == 0 else "c") * 64,
        }
        for index, arm in enumerate(collector.ARMS)
    }
    raw_files: dict[str, bytes] = {}
    for name in collector.expected_metadata_inventory():
        raw_files[name] = b"{}\n"
    raw_files["launch.json"] = b'{"monitor_pid":11,"pid":10}\n'
    raw_files["monitor-launch.json"] = b'{"monitor_pid":11}\n'
    for arm in collector.ARMS:
        name = f"run-v1/training/{arm}/adapter-endpoint-{arm}-02048.json"
        raw_files[name] = (
            json.dumps({"checkpoint": endpoint_bindings[arm]}, sort_keys=True) + "\n"
        ).encode()
    bindings = {
        name: collector.raw_binding(attempt / name, raw)
        for name, raw in raw_files.items()
    }
    stats = [
        {
            "path": f"/source/{index}.pt",
            "bytes": 4,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
        }
        for index in range(2048)
    ]
    endpoint_stats = {
        arm: {
            "path": binding["path"],
            "bytes": binding["bytes"],
            "device": 1,
            "inode": 3000 + index,
            "mtime_ns": 1,
        }
        for index, (arm, binding) in enumerate(endpoint_bindings.items())
    }
    closure = {
        "schema": "olmo-granite-two-source-gate-paired-training-physical-closure/v1",
        "verdict": "PASS_TWO_SOURCE_GATE_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "unix": 1.0,
        "config": {
            "path": str(remote_root / "code-v1/protocol-h100-v1.json"),
            "bytes": 1,
            "sha256": "a" * 64,
        },
        "result": bindings["run-v1/result.json"],
        "work": bindings["run-v1/WORK-COMPLETE.json"],
        "exit": bindings["exit.json"],
        "installed": installed,
        "prehash_metadata_validated": True,
        "source_files_statted": 2048,
        "source_stat_identities": stats,
        "historical_source_files_rehashed": 0,
        "initialized_checkpoint_statted": True,
        "initialized_checkpoint_stat": stats[0] | {"path": "/init.pt"},
        "initialized_checkpoint_rehashed": False,
        "seeded_control_checkpoint_statted": True,
        "seeded_control_checkpoint_stat": stats[1] | {"path": "/seed.pt"},
        "seeded_control_checkpoint_rehashed": False,
        "new_endpoint_files_rehashed": 2,
        "endpoints": endpoint_bindings,
        "endpoint_stats": endpoint_stats,
        "task_pids_absent": [10, 11],
        "original_lock_released": True,
        "protected_pid_present": 68068,
        "strict_zero_cleanups": 2,
        "contains_tensors": False,
        "files": bindings,
        **collector.FLAGS,
    }
    payload = {
        "files": {
            name: __import__("base64").b64encode(raw).decode()
            for name, raw in raw_files.items()
        },
        "closure": closure,
    }
    return json.dumps(payload, sort_keys=True).encode(), installed


def test_decoder_accepts_exact_paired_producer_transport_and_rejects_crosslinks(
    tmp_path: Path,
) -> None:
    remote = tmp_path / "remote"
    raw, installed = _remote_payload(remote)
    decoded, closure = collector.decode_remote_payload(raw, installed, remote)
    assert len(decoded) == 31
    assert closure["new_endpoint_files_rehashed"] == 2
    payload = json.loads(raw)
    payload["closure"]["endpoints"][collector.ARMS[0]]["bytes"] = 5
    with pytest.raises(ValueError, match="crosslink"):
        collector.decode_remote_payload(json.dumps(payload).encode(), installed, remote)


def test_decoder_rejects_duplicate_task_pid_and_endpoint_counter(
    tmp_path: Path,
) -> None:
    remote = tmp_path / "remote"
    raw, installed = _remote_payload(remote)
    payload = json.loads(raw)
    payload["closure"]["task_pids_absent"] = [10, 10]
    with pytest.raises(ValueError, match="physical stat"):
        collector.decode_remote_payload(json.dumps(payload).encode(), installed, remote)
    payload = json.loads(raw)
    payload["closure"]["new_endpoint_files_rehashed"] = 1
    with pytest.raises(ValueError, match="physical closure"):
        collector.decode_remote_payload(json.dumps(payload).encode(), installed, remote)
    payload = json.loads(raw)
    payload["closure"]["task_pids_absent"] = [12, 13]
    with pytest.raises(ValueError, match="PID crosslink"):
        collector.decode_remote_payload(json.dumps(payload).encode(), installed, remote)


def _admission() -> dict[str, Any]:
    child = 10
    return {
        "schema": "olmo-granite-two-source-gate-paired-training-admission/v1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "total_bytes": 100 << 30,
            "free_bytes": 60 << 30,
        },
        "host_memory": {"available_bytes": 70 << 30, "process_rss_bytes": 1},
        "processes": [
            {"pid": collector.CUDA["protected_pid"], "used_bytes": 1},
            {"pid": child, "used_bytes": 2},
        ],
        "own_bytes": 2,
        "free_disk_bytes": 40 << 30,
        "unix": 1.0,
        **collector.FLAGS,
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda row: row["gpu"].update(free_bytes=-1), "capacity"),
        (lambda row: row["gpu"].update(free_bytes=101 << 30), "capacity"),
        (lambda row: row["processes"].append(dict(row["processes"][0])), "structure"),
        (lambda row: row.update(own_bytes=3), "owners"),
    ],
)
def test_admission_validator_rejects_coherent_capacity_and_owner_mutations(
    mutation: Any, message: str
) -> None:
    row = _admission()
    collector.validate_admission(row, 10)
    mutation(row)
    with pytest.raises(ValueError, match=message):
        collector.validate_admission(row, 10)
