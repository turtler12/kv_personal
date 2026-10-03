"""CUDA-only resource boundary for the mechanism diagnostic port."""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import os
from typing import Any, Callable, Mapping

GIB = 1 << 30
EXPECTED_DEVICE = "cuda:0"
EXPECTED_PHYSICAL_INDEX = 1
EXPECTED_GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
EXPECTED_DRIVER = "580.105.08"
PROTECTED_PID = 68068
PROTECTED_PROCESS_NAME = "/home/ubuntu/ultravox-live-venv/bin/python"
HOST_FREE_FRACTION = 0.70
PRELOAD_FREE_BYTES = 32 * GIB
ALLOCATOR_LIMIT_BYTES = 24 * GIB
OBSERVED_PROCESS_LIMIT_BYTES = 28 * GIB


def parse_meminfo(text: str) -> dict[str, int | float]:
    values: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] in {"MemTotal:", "MemAvailable:"} and fields[2] == "kB":
            try:
                values[fields[0][:-1]] = int(fields[1]) * 1024
            except ValueError as error:
                raise ValueError("invalid /proc/meminfo byte count") from error
    total, available = values.get("MemTotal"), values.get("MemAvailable")
    if total is None or available is None or total <= 0 or not 0 <= available <= total:
        raise ValueError("missing or invalid MemTotal/MemAvailable")
    return {"total_bytes": total, "available_bytes": available,
            "free_fraction": available / total}


def parse_gpu_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ValueError("unexpected nvidia-smi GPU row")
        try:
            rows.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2],
                         "driver_version": fields[3], "total_bytes": int(fields[4]) << 20,
                         "free_bytes": int(fields[5]) << 20})
        except ValueError as error:
            raise ValueError("invalid nvidia-smi GPU number") from error
    return rows


def parse_process_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip() or "No running processes" in line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4 or fields[3] in {"N/A", "[Not Supported]"}:
            raise ValueError("unexpected nvidia-smi process row")
        try:
            rows.append({"gpu_uuid": fields[0], "pid": int(fields[1]), "name": fields[2],
                         "used_bytes": int(fields[3]) << 20})
        except ValueError as error:
            raise ValueError("invalid nvidia-smi process number") from error
    return rows


@dataclass
class CUDADeviceBoundary:
    """Enforce platform gates while the frozen runner owns numerical execution."""

    torch_module: Any
    snapshot: Callable[[], Mapping[str, Any]]
    meminfo: Callable[[], str]
    external_admission: Callable[[str], None]
    record: Callable[[dict[str, Any]], None]
    own_pid: int = field(default_factory=os.getpid)
    environment: Callable[[], Mapping[str, str]] = field(default=lambda: os.environ)
    state: str = "new"
    labels: list[str] = field(default_factory=list)
    expected_device: str = EXPECTED_DEVICE
    allocated_floor: int | None = field(default=None, init=False, repr=False)
    reserved_floor: int | None = field(default=None, init=False, repr=False)

    def _observe(
        self, label: str, *, require_preload_free: bool, require_own: bool,
        count_admission: bool = True,
    ) -> dict[str, Any]:
        host = parse_meminfo(self.meminfo())
        if host["free_fraction"] < HOST_FREE_FRACTION:
            raise RuntimeError("host MemAvailable is below the frozen 70% gate")
        snapshot = dict(self.snapshot())
        gpu = snapshot.get("gpu")
        processes = snapshot.get("processes")
        if (not isinstance(gpu, Mapping) or gpu.get("index") != EXPECTED_PHYSICAL_INDEX
                or gpu.get("uuid") != EXPECTED_GPU_UUID
                or gpu.get("driver_version") != EXPECTED_DRIVER
                or "H100" not in str(gpu.get("name")) or not isinstance(processes, list)):
            raise RuntimeError("selected CUDA device identity changed")
        if require_preload_free and int(gpu.get("free_bytes", -1)) < PRELOAD_FREE_BYTES:
            raise RuntimeError("selected CUDA device has less than 32 GiB free before load")
        selected = [row for row in processes if row.get("gpu_uuid") == EXPECTED_GPU_UUID]
        pids = {row.get("pid") for row in selected}
        protected = next((row for row in selected if row.get("pid") == PROTECTED_PID), None)
        if protected is None or protected.get("name") != PROTECTED_PROCESS_NAME:
            raise RuntimeError("protected service PID is absent from the selected GPU")
        conflicts = sorted(pid for pid in pids if pid not in {PROTECTED_PID, self.own_pid})
        if conflicts:
            raise RuntimeError(f"conflicting selected-GPU processes: {conflicts}")
        own = next((row for row in selected if row.get("pid") == self.own_pid), None)
        if require_own and own is None:
            raise RuntimeError("own-process CUDA telemetry is missing")
        cuda = self.torch_module.cuda
        allocator = {
            "allocated_bytes": int(cuda.memory_allocated(0)),
            "reserved_bytes": int(cuda.memory_reserved(0)),
            "peak_allocated_bytes": int(cuda.max_memory_allocated(0)),
            "peak_reserved_bytes": int(cuda.max_memory_reserved(0)),
        }
        if max(allocator["peak_allocated_bytes"], allocator["peak_reserved_bytes"]) > ALLOCATOR_LIMIT_BYTES:
            raise RuntimeError("CUDA allocator peak exceeded 24 GiB")
        if own is not None and int(own["used_bytes"]) > OBSERVED_PROCESS_LIMIT_BYTES:
            raise RuntimeError("observed own-process CUDA memory exceeded 28 GiB")
        if count_admission:
            self.external_admission(label)
        event = {"label": label, "host": host, "gpu": dict(gpu), "processes": selected,
                 "allocator": allocator,
                 "own_process_telemetry_present": own is not None,
                 "own_process_bytes": None if own is None else int(own["used_bytes"])}
        self.record(event)
        if count_admission:
            self.labels.append(label)
        return event

    def before_model_load(self) -> None:
        if self.state != "new":
            raise RuntimeError("before-model-load admission is not first")
        environment = self.environment()
        if (environment.get("CUDA_VISIBLE_DEVICES") != "1"
                or environment.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
                or environment.get("NVIDIA_TF32_OVERRIDE") != "0"):
            raise RuntimeError("frozen CUDA device/determinism environment changed")
        cuda = self.torch_module.cuda
        if not cuda.is_available() or cuda.device_count() != 1:
            raise RuntimeError("CUDA_VISIBLE_DEVICES must expose exactly the selected GPU")
        event = self._observe("before-model-load", require_preload_free=True, require_own=False)
        total = int(cuda.get_device_properties(0).total_memory)
        if total < ALLOCATOR_LIMIT_BYTES:
            raise RuntimeError("selected CUDA device is smaller than the allocator ceiling")
        snapshot_total = int(event["gpu"]["total_bytes"])
        if abs(total - snapshot_total) > (2 << 20):
            raise RuntimeError("logical cuda:0 does not match selected physical GPU capacity")
        self.torch_module.backends.cuda.matmul.allow_tf32 = False
        self.torch_module.backends.cudnn.allow_tf32 = False
        cuda.set_per_process_memory_fraction(min(ALLOCATOR_LIMIT_BYTES / total, 0.95), 0)
        self.allocated_floor = int(event["allocator"]["allocated_bytes"])
        self.reserved_floor = int(event["allocator"]["reserved_bytes"])
        self.state = "preload-admitted"

    def after_model_load(self) -> None:
        if self.state != "preload-admitted":
            raise RuntimeError("model load admission order changed")
        self._observe("after-model-load", require_preload_free=False, require_own=True)
        self.state = "running"

    def before_repeat(self, label: str) -> None:
        if self.state != "running" or not label.startswith("before-repeat-"):
            raise RuntimeError("repeat admission order changed")
        self._observe(label, require_preload_free=False, require_own=True)

    def verify_complete(self) -> None:
        expected = ["before-model-load", "after-model-load"] + [
            f"before-repeat-{repeat}-case-{case:02d}"
            for case in range(24) for repeat in range(2)
        ]
        if self.labels != expected:
            raise RuntimeError("CUDA diagnostic admission coverage/order changed")
        self.state = "complete"

    def cleanup(self) -> dict[str, int]:
        if (self.state not in {"preload-admitted", "running", "complete"}
                or self.allocated_floor is None or self.reserved_floor is None):
            raise RuntimeError("CUDA cleanup called before a captured pre-load floor")
        cuda = self.torch_module.cuda
        gc.collect()
        cuda.synchronize(0)
        clear = getattr(getattr(self.torch_module, "_C", None),
                        "_cuda_clearCublasWorkspaces", None)
        if clear is not None:
            clear()
        cuda.empty_cache()
        cuda.synchronize(0)
        event = self._observe("after-cleanup", require_preload_free=False, require_own=True,
                              count_admission=False)
        result = {"allocated_bytes": int(event["allocator"]["allocated_bytes"]),
                  "reserved_bytes": int(event["allocator"]["reserved_bytes"]),
                  "allocated_floor_bytes": self.allocated_floor,
                  "reserved_floor_bytes": self.reserved_floor}
        if (result["allocated_bytes"] > self.allocated_floor
                or result["reserved_bytes"] > self.reserved_floor):
            raise RuntimeError("CUDA allocations remain above the measured context floor")
        self.state = "cleaned"
        return result


__all__ = [
    "ALLOCATOR_LIMIT_BYTES", "CUDADeviceBoundary", "EXPECTED_DEVICE", "EXPECTED_DRIVER",
    "EXPECTED_GPU_UUID",
    "HOST_FREE_FRACTION", "OBSERVED_PROCESS_LIMIT_BYTES", "PRELOAD_FREE_BYTES",
    "PROTECTED_PID", "PROTECTED_PROCESS_NAME", "parse_gpu_rows", "parse_meminfo",
    "parse_process_rows",
]
