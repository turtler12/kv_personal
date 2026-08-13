"""Environment checks for the real-checkpoint KV-transfer experiment."""

# Heavy GPU dependencies are intentionally absent from the default environment.
# pyright: reportMissingImports=false, reportMissingModuleSource=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

_REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "safetensors",
    "accelerate",
    "huggingface-hub",
)


@dataclass(frozen=True, slots=True)
class EnvironmentReport:
    """Machine and dependency facts used to gate a real POC run."""

    python: str
    platform: str
    architecture: str
    os_id: str | None
    os_version_id: str | None
    cpu_count: int
    host_memory_gib: float
    free_disk_gib: float
    work_root: str
    packages: dict[str, str | None]
    gpu_name: str | None
    gpu_memory_mib: int | None
    driver_version: str | None
    cuda_available: bool
    cuda_runtime: str | None
    bf16_supported: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether the machine meets every requested gate."""

        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible report."""

        result = asdict(self)
        result["passed"] = self.passed
        return result


def inspect_environment(
    work_root: str | Path,
    *,
    acceptance_machine: bool = True,
    import_torch: bool = True,
) -> EnvironmentReport:
    """Inspect the host without downloading models or datasets."""

    root = Path(work_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    warnings: list[str] = []
    packages = {name: _package_version(name) for name in _REQUIRED_PACKAGES}
    missing = [name for name, package_version in packages.items() if package_version is None]
    if missing:
        errors.append(f"missing packages: {', '.join(missing)}")

    cpu_count = os.cpu_count() or 0
    host_memory_gib = _host_memory_gib()
    free_disk_gib = shutil.disk_usage(root).free / (1024**3)
    system = platform.system()
    architecture = platform.machine()
    os_release = _linux_os_release() if system == "Linux" else {}
    os_id = os_release.get("ID")
    os_version_id = os_release.get("VERSION_ID")
    minimum_vram_mib = 45_000 if acceptance_machine else 23_000
    minimum_cpu = 16 if acceptance_machine else 8
    minimum_ram_gib = 120.0 if acceptance_machine else 60.0
    minimum_disk_gib = 190.0 if acceptance_machine else 95.0

    if system != "Linux":
        errors.append(f"need Linux for the CUDA experiment; found {system or 'unknown'}")
    if architecture not in {"x86_64", "AMD64"}:
        errors.append(f"need x86-64 architecture; found {architecture or 'unknown'}")
    if system == "Linux" and (os_id != "ubuntu" or os_version_id not in {"22.04", "24.04"}):
        found = f"{os_id or 'unknown'} {os_version_id or 'unknown'}"
        errors.append(f"need Ubuntu 22.04 or 24.04; found {found}")

    if cpu_count < minimum_cpu:
        errors.append(f"need at least {minimum_cpu} CPU cores; found {cpu_count}")
    if host_memory_gib < minimum_ram_gib:
        errors.append(
            f"need at least {minimum_ram_gib:.0f} GiB host RAM; found {host_memory_gib:.1f}"
        )
    if free_disk_gib < minimum_disk_gib:
        errors.append(
            f"need at least {minimum_disk_gib:.0f} GiB free local disk; found {free_disk_gib:.1f}"
        )

    gpu_name, gpu_memory_mib, driver_version = _nvidia_smi()
    if gpu_name is None:
        errors.append("nvidia-smi did not report an NVIDIA GPU")
    elif gpu_memory_mib is None or gpu_memory_mib < minimum_vram_mib:
        errors.append(
            f"need at least {minimum_vram_mib} MiB GPU memory; found {gpu_memory_mib or 0}"
        )
    elif acceptance_machine and "L40S" not in gpu_name:
        warnings.append(
            "the plan's latency threshold is calibrated for an L40S; record this GPU as a deviation"
        )

    cuda_available = False
    cuda_runtime: str | None = None
    bf16_supported = False
    if import_torch and packages["torch"] is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            cuda_runtime = torch.version.cuda
            bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"PyTorch CUDA inspection failed: {exc}")
    if not cuda_available:
        errors.append("CUDA is not available to PyTorch")
    if not bf16_supported:
        errors.append("the GPU/PyTorch runtime does not report BF16 support")

    return EnvironmentReport(
        python=sys.version.split()[0],
        platform=platform.platform(),
        architecture=architecture,
        os_id=os_id,
        os_version_id=os_version_id,
        cpu_count=cpu_count,
        host_memory_gib=host_memory_gib,
        free_disk_gib=free_disk_gib,
        work_root=str(root.resolve()),
        packages=packages,
        gpu_name=gpu_name,
        gpu_memory_mib=gpu_memory_mib,
        driver_version=driver_version,
        cuda_available=cuda_available,
        cuda_runtime=cuda_runtime,
        bf16_supported=bf16_supported,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def format_report(report: EnvironmentReport) -> str:
    """Render a stable human-readable environment report."""

    return json.dumps(report.to_dict(), indent=2, sort_keys=True)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _host_memory_gib() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().total / (1024**3))
    except ImportError:
        if sys.platform == "linux":
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024**2)
        if sys.platform == "darwin":
            try:
                completed = subprocess.run(
                    ("sysctl", "-n", "hw.memsize"),
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                return int(completed.stdout.strip()) / (1024**3)
            except (
                FileNotFoundError,
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                ValueError,
            ):
                return 0.0
    return 0.0


def _linux_os_release() -> dict[str, str]:
    """Read stable distribution identifiers used by the acceptance gate."""

    path = Path("/etc/os-release")
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"').strip("'")
    return values


def _nvidia_smi() -> tuple[str | None, int | None, str | None]:
    command = (
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    )
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None, None
    first_line = completed.stdout.splitlines()[0] if completed.stdout.splitlines() else ""
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) != 3:
        return None, None, None
    try:
        memory_mib = int(parts[1])
    except ValueError:
        memory_mib = None
    return parts[0] or None, memory_mib, parts[2] or None
