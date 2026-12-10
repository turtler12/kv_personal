"""Isolated GPU candidates; numerical parity with CPU reference is a required gate.

These helpers deliberately do not change the frozen reference runner. GPU GEMMs
can differ from CPU GEMMs even at identical dtypes; callers must audit actual
target tensors and validate answers before associating reference quality.
"""

from concurrent.futures import ThreadPoolExecutor, wait

import torch

from kvt_vllm.inkling_worker import _require


@torch.inference_mode()
def project_source(source, projection, *, device="cuda:0", rows=512):
    """Gather original-position Mini K/V and embeddings, return only projected64."""
    _require(rows == 512, "reference projection uses 512-row chunks")
    for rank in range(8):
        source.ready("source", rank)
    columns = [source.tensor(f"source/{rank}/5/{name}").flatten(1)
               for name in ("cached_k", "cached_v") for rank in range(8)]
    columns.append(source.tensor("embeddings").flatten(1))
    n = len(columns[0])
    _require(all(len(x) == n and x.dtype == torch.bfloat16 for x in columns), "raw source geometry differs")
    _require(sum(x.shape[1] for x in columns) == 6656, "raw source width differs")
    weight = projection.to(device=device, dtype=torch.bfloat16)
    _require(weight.shape == (6656, 64), "projection geometry differs")
    out = torch.empty((n, 64), dtype=torch.bfloat16)
    for start in range(0, n, rows):
        x = torch.cat([c[start:start + rows].to(device) for c in columns], 1)
        out[start:start + rows].copy_((x @ weight).cpu())
    return out


@torch.inference_mode()
def project_source_cpu_streamed(source, projection, *, embedding_features=None):
    """Preserve CPU BF16 GEMM exactly, overlap pinned copies of the next512 rows.

    Only the data movement changes. Each matrix has the original512-row shape,
    column order and CPU BF16 dtype, including the shorter final chunk. Two
    bounded host staging slots replace whole-document CPU copies.
    """
    _require(projection.device.type == "cpu" and projection.dtype == torch.bfloat16
             and projection.shape == (6656, 64), "exact CPU projection weight differs")
    for rank in range(8):
        source.ready("source", rank)
    if embedding_features is None:
        source.ready("embeddings")
    else:
        _require(source.config.get("omit_embeddings") is True
                 and embedding_features.input_ids_sha256 == source.config["prefix_sha256"]
                 and embedding_features.table.device.type == "cpu",
                 "native table features are not bound to this original prefix")
    columns = [source.tensor(f"source/{rank}/5/{name}").flatten(1)
               for name in ("cached_k", "cached_v") for rank in range(8)]
    if embedding_features is None:
        columns.append(source.tensor("embeddings").flatten(1))
    n = len(columns[0])
    _require(all(len(c) == n and c.dtype == torch.bfloat16 and c.is_cuda for c in columns),
             "raw CUDA source geometry differs")
    _require(sum(c.shape[1] for c in columns) == (6656 if embedding_features is None else 2048),
             "raw source width differs")
    devices = sorted({c.device for c in columns}, key=str)
    streams = {d: torch.cuda.Stream(device=d) for d in devices}
    buffers = [[torch.empty((512, c.shape[1]), dtype=torch.bfloat16, pin_memory=True)
                for c in columns] for _ in range(2)]
    output = torch.empty((n, 64), dtype=torch.bfloat16)

    def enqueue(start, slot):
        count = min(512, n - start)
        for column, destination in zip(columns, buffers[slot], strict=True):
            with torch.cuda.device(column.device), torch.cuda.stream(streams[column.device]):
                destination[:count].copy_(column[start:start + count], non_blocking=True)
        events = []
        for device in devices:
            with torch.cuda.device(device):
                event = torch.cuda.Event()
                event.record(streams[device])
                events.append(event)
        return count, events

    count, events = enqueue(0, 0)
    try:
        for index, start in enumerate(range(0, n, 512)):
            for event in events:
                event.synchronize()
            current_count = count
            if start + 512 < n:
                count, events = enqueue(start + 512, (index + 1) % 2)
            blocks = [c[:current_count] for c in buffers[index % 2]]
            if embedding_features is not None:
                blocks.append(embedding_features.rows(start, start + current_count).flatten(1))
            block = torch.cat(blocks, 1)
            output[start:start + current_count].copy_(block @ projection)
        return output
    finally:
        # Never free source IPC mappings or pinned staging while copies remain.
        for stream in streams.values():
            stream.synchronize()


@torch.inference_mode()
def patch_bank(k, v, phi, head, key_weight, value_weight):
    """Patch one global bank, preserving original opening and BF16 output ABI."""
    _require(k.shape == v.shape and k.flatten(1).shape == (len(phi), 128), "bank geometry differs")
    _require(k.dtype == v.dtype == torch.bfloat16 and phi.dtype == torch.float32, "bank dtype differs")
    _require(phi.shape[1] == 128 and 0 <= head <= len(phi), "invalid feature pool/head")
    _require(key_weight.shape == value_weight.shape == (385, 128), "weight geometry differs")
    _require(key_weight.dtype == value_weight.dtype == torch.float32, "weights must be FP32")
    _require(all(x.device == k.device for x in (v, phi, key_weight, value_weight)), "bank devices differ")
    # Preserve reference [K128,V128] order and both original banks until both
    # residuals are computed; the V map must never see an already-patched K.
    original = torch.stack([k.flatten(1), v.flatten(1)], 1).float()
    x = torch.cat([phi[head:], original[head:].flatten(1), torch.ones_like(phi[head:, :1])], 1)
    mapped_k = (original[head:, 0] + x @ key_weight).bfloat16()
    mapped_v = (original[head:, 1] + x @ value_weight).bfloat16()
    k[head:].copy_(mapped_k.reshape(k[head:].shape))
    v[head:].copy_(mapped_v.reshape(v[head:].shape))


class ShardedResidual:
    """Eight-device resident residual weights; request-local pools copied once/rank."""

    def __init__(self, weights, devices):
        _require(len(devices) == 8 and len(set(map(str, devices))) == 8, "eight distinct devices required")
        _require(not torch.backends.cuda.matmul.allow_tf32, "disable TF32 before loading this candidate")
        self.devices = list(map(torch.device, devices))
        self.weights = [{name: weights[name][rank::8].to(device=device, dtype=torch.float32)
                         for name in ("key", "value")} for rank, device in enumerate(self.devices)]

    @torch.inference_mode()
    def _rank(self, arena, rank, phi, head):
        device = self.devices[rank]
        with torch.cuda.device(device):
            arena.ready("source", rank)
            arena.claim("target", rank)
            source, target = arena.local_buffer(f"source/{rank}"), arena.local_buffer(f"target/{rank}")
            _require(target.device == source.device == device and target.shape == source.shape,
                     "rank device/layout differs")
            target.copy_(source)
            local_phi = phi.to(device)
            for bank in range(8):
                k, v = [arena.tensor(f"target/{rank}/{5 + 6 * bank}/{name}")
                        for name in ("cached_k", "cached_v")]
                patch_bank(k, v, local_phi, head, self.weights[rank]["key"][bank],
                           self.weights[rank]["value"][bank])
            torch.cuda.synchronize(device)
        return rank

    def apply(self, arena, phi, head):
        _require(phi.device.type == "cpu" and phi.dtype == torch.float32, "use audited CPU feature pool")
        _require(torch.isfinite(phi).all().item(), "nonfinite feature pool")
        _require(not torch.backends.cuda.matmul.allow_tf32, "TF32 changed after loading")
        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(self._rank, arena, rank, phi, head) for rank in range(8)]
            wait(futures)  # Keep every source/target allocation alive even if one rank fails.
            ranks = [future.result() for future in futures]
        return dict(ranks=ranks, correction_device="sharded-cuda-fp32", native_state_tensors=2304,
                    corrected_global_tensors=128, requires_reference_gate=True)
