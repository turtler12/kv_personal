"""Allocate donor features without an unused full-model destination cache.

This candidate is not used by the frozen compact-window3 deployment. It retains
all original source slots and requires a native GPU byte gate before promotion.
"""

from kvt_vllm.inkling_cuda_arena import DeviceArena
from kvt_vllm.inkling_transfer import atomic_write
from kvt_vllm.inkling_worker import _require


def create(directory, source, ids, *, embedding_source="captured"):
    _require(source["role"] == "mini", "capture-only storage is for Mini features")
    _require(embedding_source in {"captured", "native-table"}, "unknown embedding source")
    unused = dict(role="capture_only", identity=source["identity"], signature=[], placement=source["placement"])
    arena = DeviceArena.from_deployments(directory, source, unused, ids,
                                        omit_embeddings=embedding_source == "native-table")
    _require(not any(k.startswith("target/") for k in arena.slots), "capture-only arena allocated destination states")
    arena.config["capture_only"] = True
    arena.config["embedding_source"] = embedding_source
    atomic_write(arena.directory / "arena.json", arena.config)
    return arena
