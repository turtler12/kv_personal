from __future__ import annotations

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


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def combined_manifest() -> tuple[dict[str, Any], list[str]]:
    ids = [f"case-{index:04d}" for index in range(2112)]
    records = [
        {
            "case_id": case_id,
            "order_index": index,
            "provenance": "coverage_extension_new_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    return (
        {
            "schema": "olmo-granite-coverage-extension-source-combined-manifest/v1",
            "records": records,
            "case_ids_sha256": subject.canonical(ids),
            "total_cases": 2112,
            "training_cases": 2048,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 2112,
            "new_bytes": 1,
            "historical_files_rehashed": 0,
            "new_file_hashes_computed_once": 2112,
            "source_model": {"alias": "olmo2"},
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
    assert len(new) == 2112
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
    assert "'new_tensor_files_rehashed':2112" in source
    assert "'reused_files_statted':0" in source
    assert "new-tensor-hash-progress" in source
    assert "accepted_fit_reuse" not in source
    assert "fit_physical" not in source
    assert "coverage_extension_new_source_capture" in source
    assert "canonical([proof['consumed_input_ids']])" in source
    assert (
        "canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']"
        in source
    )


def test_cuda_contract_is_exact() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key, value in (
        ("minimum_free_bytes", (50 << 30) - 1),
        ("minimum_host_available_bytes", (64 << 30) - 1),
        ("protected_pid", 1),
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
        "schema": "olmo-granite-coverage-extension-source-capture-physical-closure/v1",
        "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "files": {"attempt-v1/run.log": expected},
        "contains_tensors": False,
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
                "closure": {"files": {}, "contains_tensors": False},
            }
        )
    )
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=lambda *_a, **_k: response),
    )
    with pytest.raises(ValueError, match="inventory"):
        subject.main()
