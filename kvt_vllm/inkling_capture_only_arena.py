"""Allocate donor features without an unused full-model destination cache.

This candidate is not used by the frozen compact-window3 deployment. It retains
all original source slots and requires a native GPU byte gate before promotion.
"""

from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_transfer import atomic_write
from kvt_vllm.inkling_worker import _require


def create(directory, source, ids):
    _require(source["role"] == "mini", "capture-only storage is for Mini features")
    unused = dict(role="capture_only", identity=source["identity"], signature=[], placement=source["placement"])
    arena = DeviceArena.from_deployments(directory, source, unused, ids)
    _require(not any(k.startswith("target/") for k in arena.slots), "capture-only arena allocated destination states")
    arena.config["capture_only"] = True
    atomic_write(arena.directory / "arena.json", arena.config)
    return arena
