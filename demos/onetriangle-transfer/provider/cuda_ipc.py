"""Opt-in CUDA IPC for a trusted, same-host, single-consumer deployment.

The two pinned PyTorch runtimes use the same tested CUDA IPC metadata ABI.
These handles grant GPU-memory access: never accept them from public clients or
share this exchange directory with another tenant. No pickle is deserialized.
"""

from __future__ import annotations

import base64
import math
from typing import Any

import torch


def _bytes(value: Any, *, exact: int | None = None) -> bytes:
    if not isinstance(value, str) or not 1 <= len(value) <= 256:
        raise ValueError("invalid CUDA IPC handle")
    try:
        result = base64.b64decode(value, validate=True)
    except ValueError as error:
        raise ValueError("invalid CUDA IPC handle encoding") from error
    if exact is not None and len(result) != exact:
        raise ValueError("invalid CUDA IPC handle length")
    return result


def validate_descriptor(data: Any, shape: tuple[int, ...]) -> None:
    if not isinstance(data, dict) or set(data) != {
        "producer_torch",
        "shape",
        "shared",
        "consumer_count",
    }:
        raise ValueError("invalid CUDA IPC descriptor")
    if (
        data["producer_torch"] != "2.7.0"
        or type(data["consumer_count"]) is not int
        or data["consumer_count"] != 1
    ):
        raise ValueError("unsupported CUDA IPC producer or consumer count")
    if data["shape"] != list(shape):
        raise ValueError("CUDA IPC geometry mismatch")
    shared = data["shared"]
    if not isinstance(shared, list) or len(shared) != 8:
        raise ValueError("invalid CUDA IPC storage metadata")
    for index in (0, 2, 3, 5):
        if type(shared[index]) is not int or shared[index] < 0:
            raise ValueError("invalid CUDA IPC storage offset")
    if shared[2] != math.prod(shape) * 2 or shared[3] % 2 or shared[3] > 2**40:
        raise ValueError("CUDA IPC storage size or alignment mismatch")
    if type(shared[7]) is not bool or shared[5] >= 2**20:
        raise ValueError("invalid CUDA IPC event or counter")
    # PyTorch 2.7 prepends two allocator/version bytes to CUDA's 64-byte handle.
    _bytes(shared[1], exact=66)
    _bytes(shared[4])
    _bytes(shared[6], exact=64)


def export_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    if torch.__version__.split("+")[0] != "2.7.0":
        raise ValueError("CUDA IPC export requires tested PyTorch 2.7.0")
    if (
        tensor.device.type != "cuda"
        or tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
    ):
        raise ValueError("CUDA IPC export requires contiguous CUDA BF16")
    if (
        tensor.storage_offset()
        or tensor.untyped_storage().nbytes() != tensor.numel() * 2
    ):
        raise ValueError("CUDA IPC export requires an owned complete allocation")
    shared = list(tensor._typed_storage()._share_cuda_())
    for index in (1, 4, 6):
        shared[index] = base64.b64encode(shared[index]).decode("ascii")
    result = {
        "producer_torch": "2.7.0",
        "shape": list(tensor.shape),
        "shared": shared,
        "consumer_count": 1,
    }
    try:
        validate_descriptor(result, tuple(tensor.shape))
    except BaseException:
        cancel_unpublished(result)
        raise
    return result


def cancel_unpublished(data: dict[str, Any]) -> None:
    """Undo the one consumer reference only when no manifest was published."""
    shared = data["shared"]
    torch.storage.TypedStorage._release_ipc_counter(
        _bytes(shared[4]), shared[5], device=shared[0]
    )


def copy_tensor(data: dict[str, Any], shape: tuple[int, ...]) -> torch.Tensor:
    """Copy before returning, so decoder pages never depend on producer lifetime."""
    if torch.__version__.split("+")[0] != "2.13.0":
        raise ValueError("CUDA IPC import requires tested PyTorch 2.13.0")
    validate_descriptor(data, shape)
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    shared = list(data["shared"])
    for index in (1, 4, 6):
        shared[index] = _bytes(shared[index])
    # Logical CUDA ordinals differ between isolated GPU allocations. Open the
    # source allocation in the consumer's current device context (peer access).
    shared[0] = torch.cuda.current_device()
    strides = [math.prod(shape[index + 1 :]) for index in range(len(shape))]
    received = rebuild_cuda_tensor(
        torch.Tensor,
        shape,
        strides,
        0,
        torch.storage.TypedStorage,
        torch.bfloat16,
        *shared[:4],
        False,
        *shared[4:],
    )
    try:
        local = received.clone()
        torch.cuda.synchronize()
    finally:
        del received
    return local
