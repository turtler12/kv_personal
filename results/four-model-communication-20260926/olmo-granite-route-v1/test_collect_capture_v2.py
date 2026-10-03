from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
import sys

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate")
operate.REMOTE = Path("/remote/route")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate"] = operate
SPEC = importlib.util.spec_from_file_location("route_capture_collect_v2", HERE / "collect_capture_v2.py")
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def _file(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _combined(tmp_path: Path) -> tuple[dict[str, Any], list[str], set[str]]:
    ids = [f"case-{index:04d}" for index in range(2112)]
    reuse = set(ids[:20])
    records: list[dict[str, Any]] = []
    for index, case_id in enumerate(ids):
        old = case_id in reuse
        row = {
            "case_id": case_id,
            "order_index": index,
            "provenance": "accepted_fit_reuse" if old else "new_source_capture",
            "historical_content_rehashed": False,
        }
        if not old:
            row.pop("historical_content_rehashed")
            row["content_hash_computed_once_at_finalization"] = True
        records.append(row)
    value = {
        "schema": "olmo-granite-route-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": subject.canonical(ids),
        "total_cases": 2112,
        "reused_cases": 20,
        "new_cases": 2092,
        "new_bytes": 1,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 2092,
        "source_model": {"alias": "olmo2"},
        "content_dtype": "float32",
        "source_only": True,
        **subject.FLAGS,
    }
    # Match the producer's sort_keys=True serialization boundary.
    path = tmp_path / "combined-manifest.json"
    path.write_text(json.dumps(value, sort_keys=True))
    return json.loads(path.read_text()), ids, reuse


def test_actual_producer_sorted_serialization_does_not_define_record_order(
    tmp_path: Path,
) -> None:
    combined, ids, reuse = _combined(tmp_path)
    reused, new = subject.validate_combined_manifest(combined, ids, reuse)
    assert [row["case_id"] for row in reused] == ids[:20]
    assert [row["case_id"] for row in new] == ids[20:]

    combined["records"][20], combined["records"][21] = (
        combined["records"][21],
        combined["records"][20],
    )
    with pytest.raises(ValueError, match="order"):
        subject.validate_combined_manifest(combined, ids, reuse)


def test_hash_new_files_hashes_each_file_once_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = []
    for index in range(5):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(bytes([index]) * (index + 1))
        paths.append(path)
    records = [{"file": _file(path)} for path in paths]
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


def test_cuda_contract_rejects_mutated_admission_floors() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key in ("minimum_free_bytes", "minimum_host_available_bytes", "device"):
        changed = {
            **subject.CUDA_CONTRACT,
            key: "cuda:1" if key == "device" else subject.CUDA_CONTRACT[key] - 1,
        }
        with pytest.raises(ValueError, match="CUDA contract"):
            subject.validate_cuda_contract(changed)


def test_readiness_bindings_are_relocatable_but_content_exact() -> None:
    original = {"path": "/local/file", "bytes": 7, "sha256": "a" * 64}
    staged = {"path": "/remote/file", "bytes": 7, "sha256": "a" * 64}
    assert subject.same_content_binding(original, staged)
    assert not subject.same_content_binding(original, {**staged, "bytes": 8})
    assert not subject.same_content_binding(original, {**staged, "sha256": "b" * 64})


def test_main_preserves_carriage_returns_and_transports_no_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code"
    code.mkdir()
    staged = code / "capture_phase.py"
    staged.write_text("driver")
    manifest = {
        "files": {"capture_phase.py": {**_file(staged), "path": str(staged)}}
    }
    (tmp_path / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    raw = "first\r\nsecond\n"
    expected = {
        "path": "/remote/route/attempt-v1/run.log",
        "bytes": len(raw.encode()),
        "sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }
    payload = {
        "files": {"attempt-v1/run.log": raw},
        "closure": {
            "schema": "olmo-granite-route-source-capture-physical-closure/v1",
            "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            "files": {"attempt-v1/run.log": expected},
            "contains_tensors": False,
        },
    }
    response = SimpleNamespace(stdout=json.dumps(payload))
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def remote(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return response

    transport = SimpleNamespace(_remote_python=remote)
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    monkeypatch.setattr(subject.operate, "transport", lambda: transport)
    monkeypatch.setattr(subject.operate, "REMOTE", Path("/remote/route"))
    monkeypatch.setattr(subject, "sha256", lambda path: hashlib.sha256(path.read_bytes()).hexdigest())
    subject.main()
    assert (tmp_path / "retrieved-capture-v1/attempt-v1/run.log").read_bytes() == raw.encode()
    receipt = json.loads((tmp_path / "capture-physical-closure-v1.json").read_text())
    assert receipt["contains_tensors"] is False
    assert calls[0][1]["timeout"] == 3600


def test_remote_checker_orders_all_metadata_before_tensor_hashes() -> None:
    source = subject.REMOTE_CHECK
    assert "signal.alarm(3600)" in source
    assert "shutdown(wait=False,cancel_futures=True)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert "historical_files_rehashed':0" in source
    assert "source-{value}-before-write" in source


def test_actual_accepted_fit_trace_distinguishes_batched_and_flat_digests() -> None:
    captures = json.loads(
        (
            HERE.parent
            / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/source/captures.json"
        ).read_text()
    )
    cases = json.loads((HERE / "data-v1/cases-v1.json").read_text())
    indexed = {
        row["id"]: row
        for row in [*cases["training_cases"], *cases["validation_cases"]]
    }
    case_id, record = next(iter(captures.items()))
    trace = record["source_only_trace"][0]
    proof = record["prefill_proof"]
    expected = indexed[case_id]["render_checks"]["olmo2"]["prefix_ids"]["sha256"]
    assert trace["input_ids_sha256"] != expected
    assert proof["input_ids_sha256"] != expected
    subject.validate_source_trace_hashes(trace, proof, expected)

    changed = {**proof, "consumed_input_ids": [*proof["consumed_input_ids"], 1]}
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(trace, changed, expected)
    rebatched = {**proof, "input_ids_sha256": subject.canonical(proof["consumed_input_ids"])}
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(trace, rebatched, expected)


def test_v2_preserves_success_paths_and_versions_only_error_receipt() -> None:
    source = (HERE / "collect_capture_v2.py").read_text()
    assert 'destination = ROOT / "retrieved-capture-v1"' in source
    assert 'receipt_path = ROOT / "capture-physical-closure-v1.json"' in source
    assert 'error_path = ROOT / "capture-collector-error-v2.json"' in source
    assert '"schema": "olmo-granite-route-source-capture-collector-error/v2"' in source
