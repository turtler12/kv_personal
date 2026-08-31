#!/usr/bin/env python3
"""Hold a configurable CUDA allocation on two GPUs for one campaign process group.

This helper intentionally imports only the Python standard library. It uses the
CUDA driver API directly and can hand a material loading reservation back to the
campaign without dropping its PID or primary CUDA contexts.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence


class LeaseError(RuntimeError):
    """A local configuration or CUDA failure that must not be retried as contention."""


class LeaseViolation(RuntimeError):
    """A foreign owner, failed ownership query, or lost lease."""


@dataclass(frozen=True)
class OwnershipSnapshot:
    gpu_uuids: dict[int, str]
    compute: tuple[tuple[str, int], ...]
    scheduler_pids: tuple[int, ...]

    def foreign_compute_pids(self, owner_pgid: int) -> tuple[int, ...]:
        foreign: set[int] = set()
        for _gpu_uuid, pid in self.compute:
            try:
                process_pgid = os.getpgid(pid)
            except ProcessLookupError as exc:
                raise LeaseViolation(
                    f"compute PID {pid} disappeared during PGID ownership lookup"
                ) from exc
            except OSError as exc:
                raise LeaseViolation(f"cannot determine PGID for compute PID {pid}: {exc}") from exc
            if process_pgid != owner_pgid:
                foreign.add(pid)
        return tuple(sorted(foreign))

    def lease_devices(self, lease_pid: int) -> frozenset[int]:
        uuid_to_index = {uuid: index for index, uuid in self.gpu_uuids.items()}
        return frozenset(
            uuid_to_index[gpu_uuid]
            for gpu_uuid, pid in self.compute
            if pid == lease_pid and gpu_uuid in uuid_to_index
        )

    def same_pgid_compute_pids(self, owner_pgid: int, lease_pid: int) -> tuple[int, ...]:
        owned: set[int] = set()
        for _gpu_uuid, pid in self.compute:
            if pid == lease_pid:
                continue
            try:
                process_pgid = os.getpgid(pid)
            except ProcessLookupError as exc:
                raise LeaseViolation(
                    f"compute PID {pid} disappeared during PGID ownership lookup"
                ) from exc
            except OSError as exc:
                raise LeaseViolation(f"cannot determine PGID for compute PID {pid}: {exc}") from exc
            if process_pgid == owner_pgid:
                owned.add(pid)
        return tuple(sorted(owned))


def _csv_rows(output: str, expected_columns: int, label: str) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        columns = tuple(column.strip() for column in line.split(","))
        if len(columns) != expected_columns or any(not column for column in columns):
            raise LeaseViolation(f"malformed {label} row: {raw_line!r}")
        rows.append(columns)
    return rows


def parse_gpu_inventory(output: str) -> dict[int, str]:
    inventory: dict[int, str] = {}
    for index_text, gpu_uuid in _csv_rows(output, 2, "GPU inventory"):
        try:
            index = int(index_text)
        except ValueError as exc:
            raise LeaseViolation(f"invalid GPU index: {index_text!r}") from exc
        if index in inventory or gpu_uuid in inventory.values():
            raise LeaseViolation("duplicate GPU index or UUID in inventory")
        inventory[index] = gpu_uuid
    if not inventory:
        raise LeaseViolation("nvidia-smi returned no GPUs")
    return inventory


def parse_compute_apps(output: str) -> tuple[tuple[str, int], ...]:
    rows: list[tuple[str, int]] = []
    for gpu_uuid, pid_text in _csv_rows(output, 2, "compute application"):
        try:
            pid = int(pid_text)
        except ValueError as exc:
            raise LeaseViolation(f"invalid compute PID: {pid_text!r}") from exc
        if pid <= 0:
            raise LeaseViolation(f"invalid compute PID: {pid}")
        rows.append((gpu_uuid, pid))
    return tuple(rows)


def parse_scheduler_pids(output: str) -> tuple[int, ...]:
    pids: set[int] = set()
    for line in output.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            pid = int(text)
        except ValueError as exc:
            raise LeaseViolation(f"invalid scheduler PID: {text!r}") from exc
        if pid <= 0:
            raise LeaseViolation(f"invalid scheduler PID: {pid}")
        pids.add(pid)
    return tuple(sorted(pids))


class OwnershipProbe:
    def __init__(
        self,
        nvidia_smi: str = "nvidia-smi",
        pgrep: str = "pgrep",
        timeout_seconds: float = 5.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.nvidia_smi = nvidia_smi
        self.pgrep = pgrep
        self.timeout_seconds = timeout_seconds
        self.runner = runner

    def _run(self, command: Sequence[str], *, no_match_ok: bool = False) -> str:
        try:
            result = self.runner(
                list(command),
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise LeaseViolation(f"ownership query failed: {' '.join(command)}: {exc}") from exc
        if result.returncode == 0:
            return result.stdout
        if no_match_ok and result.returncode == 1:
            return ""
        detail = result.stderr.strip() or f"exit {result.returncode}"
        raise LeaseViolation(f"ownership query failed: {' '.join(command)}: {detail}")

    def snapshot(self) -> OwnershipSnapshot:
        inventory = parse_gpu_inventory(
            self._run(
                [
                    self.nvidia_smi,
                    "--query-gpu=index,uuid",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        compute = parse_compute_apps(
            self._run(
                [
                    self.nvidia_smi,
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        schedulers = parse_scheduler_pids(
            self._run([self.pgrep, "-f", "^bash -s$"], no_match_ok=True)
        )
        return OwnershipSnapshot(inventory, compute, schedulers)


class CudaDriver:
    CUDA_SUCCESS = 0

    def __init__(self, library: ctypes.CDLL | None = None) -> None:
        if library is None:
            library_name = ctypes.util.find_library("cuda") or "libcuda.so.1"
            try:
                library = ctypes.CDLL(library_name)
            except OSError as exc:
                raise LeaseError(f"cannot load CUDA driver library {library_name!r}: {exc}") from exc
        self.lib = library
        self._bind()

    def _symbol(self, *names: str):
        for name in names:
            symbol = getattr(self.lib, name, None)
            if symbol is not None:
                return symbol
        raise LeaseError(f"CUDA driver is missing required symbol {names[0]}")

    def _bind(self) -> None:
        self.cu_init = self._symbol("cuInit")
        self.cu_device_get = self._symbol("cuDeviceGet")
        self.cu_primary_retain = self._symbol("cuDevicePrimaryCtxRetain")
        self.cu_primary_release = self._symbol(
            "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"
        )
        self.cu_ctx_set_current = self._symbol("cuCtxSetCurrent")
        self.cu_mem_alloc = self._symbol("cuMemAlloc_v2", "cuMemAlloc")
        self.cu_mem_free = self._symbol("cuMemFree_v2", "cuMemFree")

        self.cu_init.argtypes = [ctypes.c_uint]
        self.cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.cu_primary_retain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.cu_primary_release.argtypes = [ctypes.c_int]
        self.cu_ctx_set_current.argtypes = [ctypes.c_void_p]
        self.cu_mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cu_mem_free.argtypes = [ctypes.c_uint64]
        for function in (
            self.cu_init,
            self.cu_device_get,
            self.cu_primary_retain,
            self.cu_primary_release,
            self.cu_ctx_set_current,
            self.cu_mem_alloc,
            self.cu_mem_free,
        ):
            function.restype = ctypes.c_int

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if status != CudaDriver.CUDA_SUCCESS:
            raise LeaseError(f"{operation} failed with CUDA status {status}")

    def initialize(self) -> None:
        self._check(self.cu_init(0), "cuInit")

    def acquire(self, ordinal: int, allocation_bytes: int) -> tuple[int, int, int]:
        device = ctypes.c_int()
        context = ctypes.c_void_p()
        allocation = ctypes.c_uint64()
        self._check(self.cu_device_get(ctypes.byref(device), ordinal), f"cuDeviceGet({ordinal})")
        self._check(
            self.cu_primary_retain(ctypes.byref(context), device.value),
            f"cuDevicePrimaryCtxRetain({ordinal})",
        )
        try:
            self._check(self.cu_ctx_set_current(context), f"cuCtxSetCurrent({ordinal})")
            self._check(
                self.cu_mem_alloc(ctypes.byref(allocation), allocation_bytes),
                f"cuMemAlloc({ordinal}, {allocation_bytes} bytes)",
            )
        except BaseException:
            self.cu_primary_release(device.value)
            raise
        return device.value, int(context.value or 0), allocation.value

    def release(self, lease: tuple[int, int, int]) -> None:
        device, context, allocation = lease
        if context:
            self.cu_ctx_set_current(ctypes.c_void_p(context))
        if allocation:
            self.cu_mem_free(allocation)
        self.cu_primary_release(device)

    def replace_allocation(
        self, lease: tuple[int, int, int], allocation_bytes: int
    ) -> tuple[int, int, int]:
        device, context, old_allocation = lease
        replacement = ctypes.c_uint64()
        self._check(self.cu_ctx_set_current(ctypes.c_void_p(context)), "cuCtxSetCurrent")
        self._check(
            self.cu_mem_alloc(ctypes.byref(replacement), allocation_bytes),
            f"cuMemAlloc({device}, {allocation_bytes} bytes)",
        )
        try:
            self._check(self.cu_mem_free(old_allocation), f"cuMemFree({device})")
        except BaseException:
            self.cu_mem_free(replacement.value)
            raise
        return device, context, replacement.value


class DualGpuLease:
    def __init__(
        self, driver: CudaDriver, devices: Iterable[int], allocation_bytes: int = 1
    ) -> None:
        self.driver = driver
        self.devices = tuple(devices)
        self.allocation_bytes = allocation_bytes
        self.leases: list[tuple[int, int, int]] = []
        self.shrunk = False

    def acquire(self, after_each: Callable[[], None]) -> None:
        self.driver.initialize()
        try:
            for device in self.devices:
                self.leases.append(self.driver.acquire(device, self.allocation_bytes))
                after_each()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        while self.leases:
            lease = self.leases.pop()
            try:
                self.driver.release(lease)
            except Exception as exc:  # best effort during signal/exception cleanup
                print(f"warning: CUDA lease cleanup failed: {exc}", file=sys.stderr)

    def shrink_to_one_byte(self) -> bool:
        """Replace each reservation once while retaining contexts and this process."""
        if self.shrunk or self.allocation_bytes == 1:
            self.shrunk = True
            return False
        replacements: list[tuple[int, int, int]] = []
        for index, old_lease in enumerate(self.leases):
            replacement = self.driver.replace_allocation(old_lease, 1)
            replacements.append(replacement)
            self.leases[index] = replacement
        self.allocation_bytes = 1
        self.shrunk = True
        return True


@dataclass
class HandoffState:
    initial_bytes_per_gpu: int
    current_bytes_per_gpu: int
    handoff_at_utc: str | None = None
    same_pgid_worker_pids: tuple[int, ...] = ()

    def observe(
        self,
        snapshot: OwnershipSnapshot,
        *,
        owner_pgid: int,
        lease_pid: int,
        lease: DualGpuLease,
    ) -> bool:
        workers = snapshot.same_pgid_compute_pids(owner_pgid, lease_pid)
        if not workers or self.handoff_at_utc is not None:
            return False
        lease.shrink_to_one_byte()
        self.current_bytes_per_gpu = 1
        self.handoff_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.same_pgid_worker_pids = workers
        return True


def readiness_payload(
    *,
    devices: tuple[int, ...],
    owner_pgid: int,
    parent_pid: int,
    lease_pid: int,
    snapshot: OwnershipSnapshot,
    state: HandoffState,
    ready_at_utc: str,
) -> dict[str, object]:
    return {
        "devices": list(devices),
        "owner_pgid": owner_pgid,
        "parent_pid": parent_pid,
        "pid": lease_pid,
        "allocation_initial_bytes_per_gpu": state.initial_bytes_per_gpu,
        "allocation_current_bytes_per_gpu": state.current_bytes_per_gpu,
        "handoff_at_utc": state.handoff_at_utc,
        "same_pgid_worker_pids": list(state.same_pgid_worker_pids),
        "observed_scheduler_pids": list(snapshot.scheduler_pids),
        "ready_at_utc": ready_at_utc,
    }


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_contention_marker(path: Path, reason: str, owner_pgid: int) -> None:
    payload = (
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
        f"gpu_lease_violation={json.dumps(reason)} audio_pgid={owner_pgid}\n"
    ).encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def validate_snapshot(
    snapshot: OwnershipSnapshot,
    *,
    devices: tuple[int, ...],
    owner_pgid: int,
    lease_pid: int,
    require_lease: bool,
) -> None:
    missing_devices = set(devices) - set(snapshot.gpu_uuids)
    if missing_devices:
        raise LeaseViolation(f"requested GPUs absent from inventory: {sorted(missing_devices)}")
    # Exact `bash -s` matches are scheduler intent, not CUDA ownership. A parked
    # scheduler may sleep indefinitely, so it is recorded by callers but cannot
    # veto the lease. If it later launches CUDA work, the compute-PID/PGID check
    # below rejects that work just like any other foreign compute process.
    foreign = snapshot.foreign_compute_pids(owner_pgid)
    if foreign:
        raise LeaseViolation(f"foreign compute PIDs present: {foreign}")
    if require_lease:
        covered = snapshot.lease_devices(lease_pid)
        if covered != frozenset(devices):
            raise LeaseViolation(
                f"lease PID {lease_pid} covers GPUs {sorted(covered)}, expected {list(devices)}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--contention-marker", type=Path, required=True)
    parser.add_argument("--expected-pgid", type=int, required=True)
    parser.add_argument("--expected-parent-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--allocation-bytes", type=int, default=1)
    parser.add_argument("--visibility-timeout-seconds", type=float, default=15.0)
    parser.add_argument("--nvidia-smi", default="nvidia-smi")
    parser.add_argument("--pgrep", default="pgrep")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        devices = tuple(int(item) for item in args.devices.split(","))
    except ValueError as exc:
        raise SystemExit(f"invalid --devices: {args.devices!r}") from exc
    if len(devices) != 2 or len(set(devices)) != 2 or any(device < 0 for device in devices):
        raise SystemExit("--devices must name exactly two distinct nonnegative GPU ordinals")
    if args.poll_seconds <= 0 or args.visibility_timeout_seconds <= 0:
        raise SystemExit("poll and visibility timeouts must be positive")
    if args.allocation_bytes <= 0:
        raise SystemExit("allocation bytes must be positive")

    actual_pgid = os.getpgrp()
    actual_parent = os.getppid()
    if actual_pgid != args.expected_pgid or actual_parent != args.expected_parent_pid:
        raise LeaseError(
            f"lease ancestry mismatch: pgid={actual_pgid} parent={actual_parent}, "
            f"expected pgid={args.expected_pgid} parent={args.expected_parent_pid}"
        )

    stop = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    args.ready_file.unlink(missing_ok=True)
    probe = OwnershipProbe(args.nvidia_smi, args.pgrep)
    lease: DualGpuLease | None = None

    def check(require_lease: bool) -> OwnershipSnapshot:
        snapshot = probe.snapshot()
        validate_snapshot(
            snapshot,
            devices=devices,
            owner_pgid=actual_pgid,
            lease_pid=os.getpid(),
            require_lease=require_lease,
        )
        return snapshot

    try:
        # Repeat the shell's zero-compute-owner check immediately before CUDA
        # initialization. Parked schedulers are observations, not GPU owners.
        check(require_lease=False)
        lease = DualGpuLease(CudaDriver(), devices, args.allocation_bytes)
        lease.acquire(lambda: check(require_lease=False))
        handoff = HandoffState(args.allocation_bytes, args.allocation_bytes)

        deadline = time.monotonic() + args.visibility_timeout_seconds
        while True:
            try:
                ready_snapshot = check(require_lease=True)
                break
            except LeaseViolation as exc:
                if "covers GPUs" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(min(args.poll_seconds, 0.1))

        ready_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        def publish(snapshot: OwnershipSnapshot) -> None:
            atomic_write_json(
                args.ready_file,
                readiness_payload(
                    devices=devices,
                    owner_pgid=actual_pgid,
                    parent_pid=actual_parent,
                    lease_pid=os.getpid(),
                    snapshot=snapshot,
                    state=handoff,
                    ready_at_utc=ready_at_utc,
                ),
            )

        publish(ready_snapshot)
        while not stop:
            current_snapshot = check(require_lease=True)
            if handoff.observe(
                current_snapshot,
                owner_pgid=actual_pgid,
                lease_pid=os.getpid(),
                lease=lease,
            ):
                publish(current_snapshot)
            time.sleep(args.poll_seconds)
        return 0
    except LeaseViolation as exc:
        reason = str(exc)
        print(f"GPU lease violation: {reason}", file=sys.stderr)
        write_contention_marker(args.contention_marker, reason, actual_pgid)
        # Terminate only the parent audio driver. Its EXIT trap owns group cleanup.
        if os.getppid() == actual_parent:
            try:
                os.kill(actual_parent, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return 75
    finally:
        args.ready_file.unlink(missing_ok=True)
        if lease is not None:
            lease.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LeaseError as exc:
        print(f"GPU lease error: {exc}", file=sys.stderr)
        raise SystemExit(70) from exc
