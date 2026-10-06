from __future__ import annotations

import importlib.util
from pathlib import Path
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
    "route_training_collect_endpoint_stat", HERE / "collect_training_endpoint_stat.py"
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
            "cache_present": cached,
            "input_ids_sha256": collector.canonical([consumed]),
            "process_id": 42,
            "prefix_tokens_forwarded": 0 if cached else 12,
            "used_native_prefix": not cached,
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
        **collector.FLAGS,
    }


def test_update_contract_accepts_actual_train_core_shape() -> None:
    collector.validate_training_update(
        _update(),
        {"step": 1, "epoch": 1, "case_id": "case-1", "render_checks": _render_checks()},
    )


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
        (("input_cache_gradient_norm",), 0.0, "gradients"),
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
            },
        )


def test_remote_checker_closes_metadata_before_single_endpoint_hash() -> None:
    source = collector.REMOTE_CHECK
    metadata = source.index("'phase':'prehash-metadata-validated'")
    source_stat = source.index("source_stats=[]")
    endpoint_hash = source.index("endpoint_binding,endpoint_stat=hash_new_endpoint(endpoint_path)")
    assert metadata < source_stat < endpoint_hash
    assert "initialized_checkpoint_rehashed':False" in source
    assert "seeded_control_checkpoint_rehashed':False" in source
    assert "new_endpoint_files_rehashed':1" in source
    assert "signal.alarm(600)" in source
    assert "timeout=600" not in source  # local timeout is tested through main below


def test_remote_checker_preserves_initialized_identity_until_physical_stat() -> None:
    source = collector.REMOTE_CHECK
    assert (
        "identity=read(run/'training/initialized-checkpoint-identity.json')" in source
    )
    assert "\n identity=os.fstat" not in source
    assert "lock_identity=os.fstat" in source
    assert (
        source.index("lock_identity=os.fstat")
        < source.index("identity['before']!=init_stat")
        < source.index("endpoint_binding,endpoint_stat=hash_new_endpoint(endpoint_path)")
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
    manifest.write_text('{"files": {}}')
    copied = tmp_path / "collect_training.py"
    copied.write_bytes((HERE / "collect_training_endpoint_stat.py").read_bytes())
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
    monkeypatch.setattr(
        collector.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=remote),
    )
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote/training-resource-contract-v1"))
    with pytest.raises(RuntimeError, match="remote closure failed"):
        collector.main()
    assert observed["kwargs"]["timeout"] == 600
    failure = __import__("json").loads(
        (tmp_path / "training-collector-error-v1.json").read_text()
    )
    assert failure["returncode"] == 7
    assert failure["stdout_tail"] == "out"
    assert failure["stderr_tail"] == "err"
    assert failure["quality_certified"] is False


def endpoint_helpers() -> dict[str, Any]:
    import ast
    import hashlib
    names = {"sha", "bind", "stat", "hash_new_endpoint"}
    tree = ast.parse(collector.REMOTE_CHECK)
    functions: list[ast.stmt] = [row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name in names]
    assert {row.name for row in functions if isinstance(row, ast.FunctionDef)} == names
    namespace: dict[str, Any] = {"hashlib": hashlib}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<remote-endpoint-hash>", "exec"), namespace)
    return namespace


def test_endpoint_stat_anchors_exactly_one_hash(tmp_path: Path) -> None:
    helper = endpoint_helpers()
    path = tmp_path / "new.pt"
    path.write_bytes(b"new endpoint")
    hashed = []
    original = helper["sha"]
    def observe(value):
        hashed.append(value)
        return original(value)
    helper["sha"] = observe
    binding, anchor = helper["hash_new_endpoint"](path)
    assert hashed == [path]
    assert anchor == helper["stat"](path)
    assert binding["bytes"] == anchor["bytes"] == 12


def test_same_size_endpoint_replacement_during_hash_is_rejected(tmp_path: Path) -> None:
    helper = endpoint_helpers()
    path = tmp_path / "new.pt"
    path.write_bytes(b"original")
    original = helper["sha"]
    def replace_after_hash(value):
        digest = original(value)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"replaced")
        replacement.replace(path)
        return digest
    helper["sha"] = replace_after_hash
    with pytest.raises(RuntimeError, match="changed during hash"):
        helper["hash_new_endpoint"](path)


def test_endpoint_hash_refuses_symlink_without_read(tmp_path: Path) -> None:
    helper = endpoint_helpers()
    path = tmp_path / "new.pt"
    path.write_bytes(b"data")
    link = tmp_path / "link.pt"
    link.symlink_to(path)
    helper["sha"] = lambda _: (_ for _ in ()).throw(AssertionError("read symlink"))
    with pytest.raises(RuntimeError, match="nonregular"):
        helper["hash_new_endpoint"](link)
