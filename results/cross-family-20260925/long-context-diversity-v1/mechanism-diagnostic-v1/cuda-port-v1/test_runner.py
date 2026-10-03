"""CPU-only tests for the CUDA mechanism runner and resource boundary."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DEVICE = _load("mechanism_cuda_device_test", HERE / "device.py")
PORT = _load("mechanism_cuda_runner_test", HERE / "runner.py")
FROZEN = _load("mechanism_frozen_runner_cuda_test", PARENT / "runner.py")


class FakeCuda:
    def __init__(self) -> None:
        self.allocated = 1 * DEVICE.GIB
        self.reserved = 2 * DEVICE.GIB
        self.peak_allocated = 3 * DEVICE.GIB
        self.peak_reserved = 4 * DEVICE.GIB
        self.fractions: list[tuple[float, int]] = []
        self.synchronizations: list[int] = []
        self.empty_cache_calls = 0

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def get_device_properties(_index: int) -> Any:
        return SimpleNamespace(total_memory=80 * DEVICE.GIB)

    def set_per_process_memory_fraction(self, fraction: float, index: int) -> None:
        self.fractions.append((fraction, index))

    def memory_allocated(self, _index: int) -> int:
        return self.allocated

    def memory_reserved(self, _index: int) -> int:
        return self.reserved

    def max_memory_allocated(self, _index: int) -> int:
        return self.peak_allocated

    def max_memory_reserved(self, _index: int) -> int:
        return self.peak_reserved

    def synchronize(self, index: int) -> None:
        self.synchronizations.append(index)

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


def _snapshot(own_pid: int = 123, *, free: int = 60 * DEVICE.GIB,
              own: bool = True, conflict: bool = False) -> dict[str, Any]:
    processes = [{"gpu_uuid": DEVICE.EXPECTED_GPU_UUID, "pid": DEVICE.PROTECTED_PID,
                  "name": DEVICE.PROTECTED_PROCESS_NAME, "used_bytes": DEVICE.GIB}]
    if own:
        processes.append({"gpu_uuid": DEVICE.EXPECTED_GPU_UUID, "pid": own_pid,
                          "name": "python", "used_bytes": 5 * DEVICE.GIB})
    if conflict:
        processes.append({"gpu_uuid": DEVICE.EXPECTED_GPU_UUID, "pid": 999,
                          "name": "foreign", "used_bytes": DEVICE.GIB})
    return {"gpu": {"index": 1, "name": "H100", "uuid": DEVICE.EXPECTED_GPU_UUID,
                    "driver_version": DEVICE.EXPECTED_DRIVER, "total_bytes": 80 * DEVICE.GIB,
                    "free_bytes": free}, "processes": processes}


def _meminfo(available: int = 80, total: int = 100) -> str:
    return f"MemTotal: {total} kB\nMemAvailable: {available} kB\n"


def _boundary(*, snapshot: Any = None, meminfo: Any = None) -> tuple[Any, FakeCuda, list[Any], list[str]]:
    cuda = FakeCuda()
    events: list[Any] = []
    external: list[str] = []
    boundary = DEVICE.CUDADeviceBoundary(
        torch_module=SimpleNamespace(
            cuda=cuda,
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                cudnn=SimpleNamespace(allow_tf32=True),
            ),
        ),
        snapshot=snapshot or (lambda: _snapshot()),
        meminfo=meminfo or (lambda: _meminfo()),
        external_admission=external.append,
        record=events.append,
        own_pid=123,
        environment=lambda: {"CUDA_VISIBLE_DEVICES": "1",
                             "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                             "NVIDIA_TF32_OVERRIDE": "0"},
    )
    return boundary, cuda, events, external


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": PORT._sha256(path),
            "bytes": path.stat().st_size}


def test_exact_frozen_runner_binding_and_schedule_reject_drift() -> None:
    binding = _binding(PARENT / "runner.py")
    assert PORT.validate_frozen_runner(FROZEN, binding) == (PARENT / "runner.py")
    changed = dict(binding, bytes=binding["bytes"] + 1)
    with pytest.raises(ValueError, match="binding changed"):
        PORT.validate_frozen_runner(FROZEN, changed)
    original = FROZEN.ARMS
    FROZEN.ARMS = tuple(reversed(original))
    try:
        with pytest.raises(ValueError, match="schedule changed"):
            PORT.validate_frozen_runner(FROZEN, binding)
    finally:
        FROZEN.ARMS = original


def test_exact_input_mapping_closure_and_order_reject_drift() -> None:
    path = HERE / "input-mapping-v1.json"
    mapping = json.loads(path.read_text())
    PORT.validate_input_mapping(mapping, _binding(path))
    changed = json.loads(path.read_text())
    changed["transfer_payload"]["only_large_or_scientific_binary_inputs_needed"][1][
        "case_id"
    ] = "replacement"
    with pytest.raises(ValueError, match="binding changed"):
        PORT.validate_input_mapping(changed, _binding(path))


def test_cuda_wrapper_delegates_unchanged_objects_and_exact_240_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary, cuda, events, external = _boundary()
    boundary.before_model_load()
    mapping_path = HERE / "input-mapping-v1.json"
    mapping = json.loads(mapping_path.read_text())
    expected_ids = mapping["case_identity"]["ordered_case_ids"]
    cases = [{"id": case_id} for case_id in expected_ids]
    metadata = {"cases": [{"id": case_id} for case_id in expected_ids]}
    runtime = SimpleNamespace(device="cuda:0", sync=lambda: None)
    seen: dict[str, Any] = {}

    def fake_execute(rt: Any, actual_cases: Any, actual_metadata: Any, output: Path, **kwargs: Any) -> Any:
        seen.update(runtime=rt, cases=actual_cases, metadata=actual_metadata, output=output,
                    expected_device=kwargs["expected_device"])
        for case in range(24):
            for repeat in range(2):
                kwargs["admission"](f"before-repeat-{repeat}-case-{case:02d}")
        rt.sync()
        return {"rows": 240, "logits_files": 240, "native_clone_parity_passed": True,
                "source_model_loaded": False, "training_performed": False,
                "quality_certified": False}

    monkeypatch.setattr(FROZEN, "execute_diagnostic", fake_execute)
    result = PORT.execute_cuda_diagnostic(
        FROZEN, _binding(PARENT / "runner.py"), mapping, _binding(mapping_path),
        runtime, cases, metadata, tmp_path, boundary,
    )
    assert result["rows"] == 240
    assert seen == {"runtime": runtime, "cases": cases, "metadata": metadata,
                    "output": tmp_path, "expected_device": "cuda:0"}
    assert boundary.state == "complete" and len(events) == len(external) == 50
    assert [event["label"] for event in events] == external == boundary.labels
    assert cuda.fractions == [(24 / 80, 0)] and cuda.synchronizations == [0]
    cuda.allocated = cuda.reserved = 0
    cleanup = boundary.cleanup()
    assert cleanup["allocated_bytes"] == cleanup["reserved_bytes"] == 0
    assert boundary.state == "cleaned" and cuda.empty_cache_calls == 1
    assert events[-1]["label"] == "after-cleanup" and len(events) == 51


def test_meminfo_and_nvidia_parsers_are_strict() -> None:
    assert DEVICE.parse_meminfo(_meminfo(70, 100))["free_fraction"] == pytest.approx(0.7)
    gpu = DEVICE.parse_gpu_rows(
        "1, NVIDIA H100, GPU-id, 570.1, 81559, 62599\n"
    )[0]
    assert gpu["index"] == 1 and gpu["free_bytes"] == 62599 << 20
    process = DEVICE.parse_process_rows("GPU-id, 68068, service, 1024\n")[0]
    assert process == {"gpu_uuid": "GPU-id", "pid": 68068, "name": "service",
                       "used_bytes": 1024 << 20}
    for bad in ("MemTotal: 10 kB\n", "MemTotal: x kB\nMemAvailable: 1 kB\n"):
        with pytest.raises(ValueError):
            DEVICE.parse_meminfo(bad)
    with pytest.raises(ValueError, match="process row"):
        DEVICE.parse_process_rows("GPU-id, 1, python, N/A\n")


@pytest.mark.parametrize(
    ("snapshot", "meminfo", "message"),
    [
        (lambda: _snapshot(free=31 * DEVICE.GIB), lambda: _meminfo(), "less than 32"),
        (lambda: _snapshot(conflict=True), lambda: _meminfo(), "conflicting"),
        (lambda: _snapshot(), lambda: _meminfo(69, 100), "70%"),
    ],
)
def test_preload_admission_fails_closed(snapshot: Any, meminfo: Any, message: str) -> None:
    boundary, _, events, _ = _boundary(snapshot=snapshot, meminfo=meminfo)
    with pytest.raises(RuntimeError, match=message):
        boundary.before_model_load()
    assert not events and boundary.state == "new"


def test_loaded_admission_requires_own_telemetry_and_enforces_both_memory_ceilings() -> None:
    current = {"value": _snapshot()}
    boundary, cuda, _, _ = _boundary(snapshot=lambda: current["value"])
    boundary.before_model_load()
    current["value"] = _snapshot(own=False)
    with pytest.raises(RuntimeError, match="own-process"):
        boundary.after_model_load()
    current["value"] = _snapshot()
    cuda.peak_reserved = 24 * DEVICE.GIB + 1
    with pytest.raises(RuntimeError, match="allocator peak"):
        boundary.after_model_load()
    cuda.peak_reserved = 4 * DEVICE.GIB
    current["value"]["processes"][1]["used_bytes"] = 28 * DEVICE.GIB + 1
    with pytest.raises(RuntimeError, match="own-process CUDA memory"):
        boundary.after_model_load()


def test_cleanup_uses_internal_floor_and_runs_after_midexecution_failure() -> None:
    boundary, cuda, events, _ = _boundary()
    boundary.before_model_load()
    boundary.after_model_load()
    boundary.before_repeat("before-repeat-0-case-00")
    cuda.allocated = 0
    cuda.reserved = 0
    result = boundary.cleanup()
    assert result["allocated_floor_bytes"] == DEVICE.GIB
    assert result["reserved_floor_bytes"] == 2 * DEVICE.GIB
    assert events[-1]["label"] == "after-cleanup" and boundary.state == "cleaned"
    assert events[-1]["own_process_telemetry_present"] is True


def test_allocator_floor_cannot_be_supplied_by_caller_and_service_name_is_exact() -> None:
    with pytest.raises(TypeError, match="allocated_floor"):
        DEVICE.CUDADeviceBoundary(  # type: ignore[call-arg]
            torch_module=object(), snapshot=lambda: {}, meminfo=lambda: "",
            external_admission=lambda _label: None, record=lambda _event: None,
            allocated_floor=999 * DEVICE.GIB,
        )
    snapshot = _snapshot()
    snapshot["processes"][0]["name"] = "python"
    boundary, _, _, _ = _boundary(snapshot=lambda: snapshot)
    with pytest.raises(RuntimeError, match="protected service"):
        boundary.before_model_load()


def test_execute_rejects_cases_not_crosslinked_to_verified_mapping(tmp_path: Path) -> None:
    mapping_path = HERE / "input-mapping-v1.json"
    mapping = json.loads(mapping_path.read_text())
    ids = mapping["case_identity"]["ordered_case_ids"]
    cases = [{"id": value} for value in reversed(ids)]
    metadata = {"cases": [{"id": value} for value in ids]}
    boundary, _, _, _ = _boundary()
    boundary.before_model_load()
    runtime = SimpleNamespace(device="cuda:0", sync=lambda: None)
    with pytest.raises(ValueError, match="verified input mapping"):
        PORT.execute_cuda_diagnostic(
            FROZEN, _binding(PARENT / "runner.py"), mapping, _binding(mapping_path),
            runtime, cases, metadata, tmp_path, boundary,
        )


def test_completion_rejects_missing_or_reordered_admission() -> None:
    boundary, _, _, _ = _boundary()
    boundary.before_model_load()
    boundary.after_model_load()
    boundary.before_repeat("before-repeat-1-case-00")
    with pytest.raises(RuntimeError, match="coverage/order"):
        boundary.verify_complete()
