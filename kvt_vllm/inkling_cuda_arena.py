"""Same-host CUDA IPC storage for the token-aligned fixed-tail timing experiment.

The mapper owns one dedicated allocation per role and TP rank. Workers import only
their own GPU's allocations. Request receipts travel on tmpfs; tensors remain on
GPU. The caller retains the owner until capture, mapping and receiver load finish.
"""

import ctypes
import json
import os
import uuid
from functools import cache, lru_cache
from pathlib import Path

import torch

from kvt_vllm.inkling_live import Arena, _slots
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require

FORMAT = "inkling-cuda-ipc-arena-v1"


class Handle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 64)]


@lru_cache(maxsize=1)
def runtime():
    # Use the runtime already loaded by PyTorch, including wheel-local installations.
    torch.cuda.init()
    libs = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libcudart.so" in line and line.split()[-1].startswith("/")
    }
    _require(len(libs) == 1, f"expected one loaded CUDA runtime, found {libs}")
    lib = ctypes.CDLL(libs.pop())
    pointer = ctypes.c_void_p
    lib.cudaMalloc.argtypes = [ctypes.POINTER(pointer), ctypes.c_size_t]
    lib.cudaFree.argtypes = [pointer]
    lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(Handle), pointer]
    lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(pointer), Handle, ctypes.c_uint]
    lib.cudaIpcCloseMemHandle.argtypes = [pointer]
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    return lib


def check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation}: {runtime().cudaGetErrorString(rc).decode()} ({rc})")


@cache
def device_for(identity):
    visible = {str(torch.cuda.get_device_properties(i).uuid): i for i in range(torch.cuda.device_count())}
    _require(identity in visible, f"required GPU {identity} is outside CUDA_VISIBLE_DEVICES")
    return torch.device("cuda", visible[identity])


class ByteView:
    def __init__(self, pointer, size):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 2,
        }


class CudaBuffer:
    def __init__(self, device_uuid, size, exported=None):
        _require(type(size) is int and size > 0 and size % 2 == 0, "invalid BF16 buffer extent")
        self.device, self.size = device_for(device_uuid), size
        self.owner = exported is None
        self.pointer = ctypes.c_void_p()
        self.view = None
        _require(self.owner or len(bytes.fromhex(exported)) == 64, "invalid CUDA IPC handle")
        with torch.cuda.device(self.device):
            lib = runtime()
            if self.owner:
                check(lib.cudaMalloc(ctypes.byref(self.pointer), size), "cudaMalloc")
            else:
                handle = Handle.from_buffer_copy(bytes.fromhex(exported))
                check(lib.cudaIpcOpenMemHandle(ctypes.byref(self.pointer), handle, 1), "cudaIpcOpenMemHandle")
            try:
                if self.owner:
                    handle = Handle()
                    check(lib.cudaIpcGetMemHandle(ctypes.byref(handle), self.pointer), "cudaIpcGetMemHandle")
                self.handle = bytes(handle).hex()
                view = torch.as_tensor(ByteView(self.pointer.value, size), device=self.device)
                _require(view.data_ptr() == self.pointer.value and view.element_size() == 1, "unexpected storage copy")
                self.view = view.view(torch.bfloat16)
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.pointer.value is None:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            self.view = None
            fn = runtime().cudaFree if self.owner else runtime().cudaIpcCloseMemHandle
            check(fn(self.pointer), fn.__name__)
            self.pointer = ctypes.c_void_p()


def group_for(key):
    if key == "embeddings":
        return key
    role, rank, _, _ = key.split("/")
    return f"{role}/{rank}"


def layout(slots):
    groups = {}
    for key, spec in slots.items():
        group = group_for(key)
        start = spec["offset"]
        end = start + 2 * spec["count"]
        if group not in groups:
            groups[group] = [start, start]
        _require(groups[group][1] == start and end > start, "noncontiguous native rank layout")
        groups[group][1] = end
    return groups


class AllocationPool:
    """Keep at most one idle capacity buffer per role/rank between serial cold prompts."""

    def __init__(self):
        self.free = {}

    def acquire(self, key, device, size):
        buf = self.free.pop(key, None)
        if buf is not None and buf.size < size:
            buf.close()
            buf = None
        return buf if buf is not None else CudaBuffer(device, size)

    def release(self, key, buf):
        old = self.free.pop(key, None)
        if old is not None:
            old.close()
        self.free[key] = buf

    def clear(self):
        for buf in self.free.values():
            buf.close()
        self.free.clear()


POOL = AllocationPool()


class DeviceArena(Arena):
    @classmethod
    def from_deployments(cls, directory, source, target, ids, *, omit_embeddings=False):
        from kvt_vllm.inkling_online import signature

        config = {"format": FORMAT, "generation": uuid.uuid4().hex, "length": len(ids), "prefix_sha256": digest(ids)}
        if omit_embeddings:
            _require(source.get("role") == "mini" and not target["signature"],
                     "embedding omission is only supported for Mini feature capture")
            config["omit_embeddings"] = True
        depth = int(os.environ.get("INKLING_DONOR_VISITS", "48"))
        _require(depth in {6, 12, 24, 48}, "supported donor depths are 6, 12, 24, and 48")
        if source.get("role") == "mini":
            config["source_visit_limit"] = depth
        devices = {}
        for role, metadata in (("source", source), ("target", target)):
            config[role] = {"signature": signature(metadata), "identity": metadata["identity"]}
            placements = sorted(metadata["placement"], key=lambda p: p["rank"])
            _require(
                [p["rank"] for p in placements] == list(range(metadata["identity"]["world"])), "invalid TP placement"
            )
            devices.update({f"{role}/{p['rank']}": p["gpu_uuid"] for p in placements})
        devices["embeddings"] = devices["source/0"]
        slots, size = _slots(config)
        groups = layout(slots)
        path = Path(directory)
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        owned = {}
        try:
            registry = {}
            for group, (start, end) in groups.items():
                key = (source["role"], target["role"], devices[group], group)
                buf = POOL.acquire(key, devices[group], end - start)
                owned[group] = buf
                registry[group] = {"uuid": devices[group], "bytes": end - start, "handle": buf.handle}
            atomic_write(path / "arena.json", {**config, "buffers": registry, "bytes": size})
            arena = cls(path)
            arena.buffers = owned
            arena.pool_keys = {g: (source["role"], target["role"], devices[g], g) for g in groups}
            return arena
        except BaseException:
            for buffer in owned.values():
                buffer.close()
            raise

    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "arena.json").read_text())
        _require(self.config["format"] == FORMAT, "expected CUDA IPC arena")
        self.slots, size = _slots(self.config)
        self.groups = layout(self.slots)
        registry = self.config["buffers"]
        _require(size == self.config["bytes"] and set(registry) == set(self.groups), "invalid CUDA arena layout")
        _require(all(registry[g]["bytes"] == b - a for g, (a, b) in self.groups.items()), "invalid buffer extent")
        self.buffers = {}
        self.pool_keys = {}
        self.import_receipt = None

    def local_buffer(self, group):
        size = self.config["buffers"][group]["bytes"] // 2
        return self.buffers[group].view.narrow(0, 0, size)

    def tensor(self, key):
        ent = self.slots[key]
        group = group_for(key)
        if group not in self.buffers:
            meta = self.config["buffers"][group]
            if self.import_receipt is None:
                self.import_receipt = self.directory / f"attached.{os.getpid()}.{uuid.uuid4().hex}"
                self.import_receipt.touch(exist_ok=False)
            self.buffers[group] = CudaBuffer(meta["uuid"], meta["bytes"], meta["handle"])
        offset = (ent["offset"] - self.groups[group][0]) // 2
        return self.buffers[group].view.narrow(0, offset, ent["count"]).view(ent["shape"])

    def close(self):
        if self.buffers and any(b.owner for b in self.buffers.values()):
            _require(not any(self.directory.glob("attached.*")), "CUDA arena still has attached readers")
        for group, b in self.buffers.items():
            if group in self.pool_keys:
                POOL.release(self.pool_keys[group], b)
            else:
                b.close()
        self.buffers.clear()
        if self.import_receipt is not None:
            self.import_receipt.unlink()
            self.import_receipt = None
