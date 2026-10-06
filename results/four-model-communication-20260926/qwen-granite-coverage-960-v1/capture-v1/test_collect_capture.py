from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE / "capture-v1"  # type: ignore[attr-defined]
operate.REMOTE = Path("/remote/coverage/capture-v1")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate
SPEC = importlib.util.spec_from_file_location(
    "coverage_capture_collect", HERE / "collect_capture.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def remote_function(name: str):
    tree = ast.parse(subject.REMOTE_CHECK)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<remote-helper>", "exec"), namespace)
    return namespace[name]


def remote_resource_stages(capture: dict[str, Any]) -> list[str]:
    tree = ast.parse(subject.REMOTE_CHECK)
    assignment = next(
        item
        for item in tree.body
        if isinstance(item, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "expected"
            for target in item.targets
        )
        and any(
            isinstance(node, ast.Constant) and node.value == "source-model-loaded"
            for node in ast.walk(item.value)
        )
    )
    namespace: dict[str, Any] = {"capture": capture}
    exec(
        compile(
            ast.Module(body=[assignment], type_ignores=[]),
            "<remote-resource-stages>",
            "exec",
        ),
        namespace,
    )
    return namespace["expected"]


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def combined_manifest() -> tuple[dict[str, Any], list[str]]:
    ids = [f"case-{index:04d}" for index in range(1024)]
    records = [
        {
            "case_id": case_id,
            "order_index": index,
            "provenance": "coverage_960_new_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    return (
        {
            "schema": "qwen-granite-coverage-960-source-combined-manifest/v1",
            "records": records,
            "case_ids_sha256": subject.canonical(ids),
            "total_cases": 1024,
            "training_cases": 960,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 1024,
            "new_bytes": 1,
            "historical_files_rehashed": 0,
            "new_file_hashes_computed_once": 1024,
            "source_model": {"alias": "qwen3"},
            "content_dtype": "float32",
            "source_only": True,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            **subject.FLAGS,
        },
        ids,
    )


def test_all_new_manifest_has_no_historical_branch() -> None:
    combined, ids = combined_manifest()
    new = subject.validate_combined_manifest(combined, ids)
    assert len(new) == 1024
    assert [row["case_id"] for row in new] == ids

    combined["records"][0]["provenance"] = "accepted_fit_reuse"
    with pytest.raises(ValueError, match="provenance"):
        subject.validate_combined_manifest(combined, ids)
    combined, ids = combined_manifest()
    combined["reused_cases"] = 1
    with pytest.raises(ValueError, match="manifest"):
        subject.validate_combined_manifest(combined, ids)


def test_hashes_only_new_files_once_and_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = []
    for index in range(6):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(bytes([index]) * (index + 1))
        paths.append(path)
    records = [{"file": file_binding(path)} for path in paths]
    original = subject.sha256
    calls: dict[Path, int] = {}

    def counted(path: Path) -> str:
        calls[path] = calls.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "sha256", counted)
    observed = subject.hash_new_files(records)
    assert [row["path"] for row in observed] == [str(path) for path in paths]
    assert calls == {path: 1 for path in paths}
    with pytest.raises(ValueError, match="worker bound"):
        subject.hash_new_files(records, maximum_workers=5)


def test_hash_rejects_symlink_without_reading_target(tmp_path: Path) -> None:
    target = tmp_path / "target.pt"
    target.write_bytes(b"tensor")
    link = tmp_path / "0000.pt"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="not regular"):
        subject.hash_new_files([{"file": file_binding(target) | {"path": str(link)}}])


def test_source_trace_closes_flat_and_batched_digest_domains() -> None:
    consumed = [7, 8, 9]
    proof = {
        "consumed_input_ids": consumed,
        "input_ids_sha256": subject.canonical([consumed]),
    }
    trace = {"input_ids_sha256": subject.canonical([consumed])}
    subject.validate_source_trace_hashes(trace, proof, subject.canonical(consumed))
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(
            trace,
            {**proof, "input_ids_sha256": subject.canonical(consumed)},
            subject.canonical(consumed),
        )
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(trace, proof, "f" * 64)


def test_remote_checker_is_metadata_first_and_all_fresh() -> None:
    source = subject.REMOTE_CHECK
    compile(source, "<coverage-capture-remote-check>", "exec")
    assert "signal.alarm(600)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert source.index("tensor physical inventory changed") < source.index(
        "prehash-metadata-validated"
    )
    assert "'new_tensor_files_rehashed':1024" in source
    assert "'reused_files_statted':0" in source
    assert "new-tensor-hash-progress" in source
    assert "new source tensor stat changed during hash" in source
    assert "gpu_owners!=set(cuda['external_owner_baseline'])" in source
    assert "admission['processes']!=cuda['external_owner_baseline']" in source
    assert "storage['free_bytes']<config['tensor_budget']['minimum_free_bytes']" in source
    assert "row['own_bytes']!=owners(row['processes'],launch['pid'])" in source
    assert "accepted_fit_reuse" not in source
    assert "fit_physical" not in source
    assert "coverage_960_new_source_capture" in source
    assert "data-availability-audit/v1" in source
    assert "data-audit-independent-acceptance/v1" in source
    assert "reserve_selected_rows_only_after_balanced_bucket_pass" in source
    assert "selected-row reservation lineage changed" in source
    assert "qwen-granite-coverage-960-quartile-clarification/v1" in source
    assert "quartile clarification binding changed" in source
    assert source.index("quartile clarification changed") < source.index(
        "prehash-metadata-validated"
    )
    assert "canonical([proof['consumed_input_ids']])" in source
    assert (
        "canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']"
        in source
    )


def test_remote_checker_requires_exact_1024_capture_resource_stages() -> None:
    stages = remote_resource_stages({"total_cases": 1024})
    assert len(stages) == 1026
    assert stages[0] == "source-model-loaded"
    assert stages[1:-1] == [
        f"source-{index}-before-write" for index in range(1, 1025)
    ]
    assert stages[-1] == "source-captures-frozen"


def test_capture_package_has_no_predecessor_case_bounds() -> None:
    stale = {1900 + offset for offset in (20, 21, 84, 85)}
    observed: list[tuple[str, int]] = []
    for path in sorted(HERE.glob("*.py")):
        tree = ast.parse(path.read_text())
        observed.extend(
            (path.name, node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value in stale
        )
    assert observed == []


def test_remote_exit_inheritance_rejects_changed_config_and_monitor() -> None:
    validate = remote_function("exit_inherits_launch")
    launch = {
        "pid": 11,
        "monitor_pid": 22,
        "started_unix": 1.0,
        "timeout_seconds": 3600,
        "config_sha256": "a" * 64,
        "cublas_workspace_config": ":4096:8",
        **subject.FLAGS,
    }
    validate(launch, {**launch, "returncode": 0})
    for changed in (
        {**launch, "config_sha256": "b" * 64},
        {**launch, "monitor_pid": 23},
    ):
        with pytest.raises(RuntimeError, match="inheritance"):
            validate(launch, changed)


def test_remote_tensor_capacity_rejects_over_cap_and_noninteger() -> None:
    validate = remote_function("tensor_capacity")
    budget = {"source_serialized_bytes_maximum": 77_137_123_738}
    validate({"bytes": 77_137_123_738}, budget)
    for value in (77_137_123_739, True, "77137123738"):
        with pytest.raises(RuntimeError, match="capacity"):
            validate({"bytes": value}, budget)


def test_cuda_contract_is_exact() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key, value in (
        ("minimum_free_bytes", (50 << 30) - 1),
        ("minimum_host_available_bytes", (64 << 30) - 1),
        ("external_owner_baseline", [1]),
        ("device", "cuda:1"),
    ):
        with pytest.raises(ValueError, match="CUDA contract"):
            subject.validate_cuda_contract({**subject.CUDA_CONTRACT, key: value})


def test_main_preserves_exact_metadata_bytes_and_transports_no_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    staged = tmp_path / "capture_phase.py"
    staged.write_text("driver\n")
    (root / "upload-manifest-v1.json").write_text(
        json.dumps({"files": {"capture_phase.py": file_binding(staged)}})
    )
    raw = "first\r\nsecond\n"
    expected = {
        "path": "/remote/coverage/capture-v1/attempt-v1/run.log",
        "bytes": len(raw.encode()),
        "sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }
    closure = {
        "schema": "qwen-granite-coverage-960-source-capture-physical-closure/v1",
        "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "files": {"attempt-v1/run.log": expected},
        "contains_tensors": False,
        **subject.FLAGS,
    }
    response = SimpleNamespace(
        stdout=json.dumps({"files": {"attempt-v1/run.log": raw}, "closure": closure})
    )
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def remote(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return response

    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject.operate, "REMOTE", Path("/remote/coverage/capture-v1"))
    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    subject.main()
    assert (
        root / "retrieved-capture-v1/attempt-v1/run.log"
    ).read_bytes() == raw.encode()
    receipt = json.loads((root / "capture-physical-closure-v1.json").read_text())
    assert receipt["contains_tensors"] is False
    assert calls[0][1]["timeout"] == 600


def test_main_rejects_transport_inventory_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    staged = tmp_path / "capture_phase.py"
    staged.write_text("driver\n")
    (root / "upload-manifest-v1.json").write_text(
        json.dumps({"files": {"capture_phase.py": file_binding(staged)}})
    )
    response = SimpleNamespace(
        stdout=json.dumps(
            {
                "files": {"attempt-v1/run.log": "x"},
                "closure": {
                    "schema": "qwen-granite-coverage-960-source-capture-physical-closure/v1",
                    "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
                    "files": {},
                    "contains_tensors": False,
                    **subject.FLAGS,
                },
            }
        )
    )
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=lambda *_a, **_k: response),
    )
    with pytest.raises(RuntimeError, match="closure failed"):
        subject.main()
    failure = json.loads((root / "capture-collector-error-v1.json").read_text())
    assert failure["error_type"] == "ValueError"
