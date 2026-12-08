"""Bounded native packed-vLLM training rows; no backend emulation.

The connector samples allocated current-chunk pages BEFORE the next scheduler
step can evict them. Batches <=1024 avoid Small's sequence-parallel path, which
only replicates selected hidden-conv rows (threshold1536 at TP8). Mini's loop
executor does not use that path. Native BF16 cached K/V are post-convolution;
conv_k/v are pre-convolution projections; conv_attn/mlp are the TP-reduced
sublayer outputs BEFORE convolution and BEFORE residual addition. They are not
AttnRes mixes or residual streams. No dequantization/replacement of experts.

Raw chunk files retain head-sharded groups on each rank, full hidden groups on
rank0, and hashes of hidden replicas on every rank. Merge rejects any unequal
replica, missing chunk/rank, changed provenance, truncated file, or evicted
sample. It writes inkling-ridge-capture-v1, consumable by the existing assembler.
CPU memory is bounded by sampled chunks and one merged state tensor. Full KV,
model weights and native workspaces still occupy GPU memory; this is not a
latency path. GPU execution remains an explicit external verification step.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, prefix_token_hash
from kvt_vllm.inkling_worker import _require, verify_source

STATES = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
REPLICAS = frozenset(STATES[4:])
FORMAT = "inkling-packed-training-chunk-v1"
MAX_CHUNK = 1024
CAPTURE_SOURCES = {
    "models/inkling2/nvidia/model.py": "b4d2bc025ea9fc1177f374c73b145268bf84924209f29b80645b0d50fa778948",
    "models/inkling2/nvidia/loop.py": "56ee5d67f7db0a585566eb508633756d2842fa6fb575ecc3c90c3b5acc040ae6",
    "models/inkling2/nvidia/ops/seq_parallel.py": "dbe414350ae07dbe373fb1a3969d6adc1acf6e85d6406de7dbb78f9b99adc0dc",
    "models/inkling2/nvidia/ops/sconv.py": "008545d86582ec0b6b1683b41e62e9fa53f9c7452cab5ff99a87d8101c18e284",
}
# Public commit899943466 C++ references; wheels need not install csrc.
KERNEL_SOURCES = {
    "csrc/inkling2/conv_mix.cu": "42a3bfab6b685a4637a6256ecdd7f54e93487e287ac08c443aa9a8915aaa4531",
    "csrc/inkling2/allreduce_conv_mix.cu": "1a77b931646f0bf6e9d80c34b07756f91a082324e060b42cc45e6034a464e716",
}


def verify_capture_source(root, version):
    verify_source(root, version)
    for name, expected in CAPTURE_SOURCES.items():
        _require(file_digest(Path(root) / name) == expected, f"capture source changed: {name}")


def tensor_digest(value):
    _require(value.device.type == "cpu", "hash only selected CPU rows")
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass
class ChunkPlan:
    request_id: str
    artifact: str
    token_hash: str
    length: int
    start: int
    stop: int
    stride: int
    block_ids: tuple[tuple[int, ...], ...]

    @property
    def positions(self):
        return torch.arange((self.start + self.stride - 1) // self.stride * self.stride,
                            self.stop, self.stride, dtype=torch.int64)


class ChunkScheduler:
    """Pinned scheduler callbacks run before _update_after_schedule advances counts."""

    def __init__(self, stride):
        _require(type(stride) is int and stride > 0, "positive stride required")
        self.stride, self.requests, self.next_start = stride, {}, {}

    def add(self, request):
        params = request.kv_transfer_params or {}
        _require(params.get("inkling_action") == "training", "training connector accepts capture requests only")
        artifact = params.get("inkling_artifact")
        _require(isinstance(artifact, str) and len(artifact) == 64
                 and all(c in "0123456789abcdef" for c in artifact), "invalid document artifact")
        _require(request.sampling_params.max_tokens == 1 and request.num_prompt_tokens > 0,
                 "training requires prompt-only prefill and max_tokens=1")
        self.requests[request.request_id] = request
        self.next_start[request.request_id] = 0

    def build(self, output, manager):
        scheduled = output.num_scheduled_tokens
        _require(len(scheduled) <= 1 and sum(scheduled.values()) <= MAX_CHUNK,
                 "capture requires single request and <=1024 native tokens per step")
        result = []
        for uid, count in scheduled.items():
            req = self.requests[uid]
            start, stop = req.num_computed_tokens, req.num_computed_tokens + count
            _require(0 < count and start == self.next_start[uid] and stop <= req.num_prompt_tokens,
                     "capture preempted/replayed, skipped, or scheduled decode tokens")
            blocks = manager.get_blocks(uid)
            result.append(ChunkPlan(uid, req.kv_transfer_params["inkling_artifact"], prefix_token_hash(req.prompt_token_ids, req.num_prompt_tokens),
                                    req.num_prompt_tokens, start, stop, self.stride,
                                    tuple(tuple(b.block_id for b in group) for group in blocks.blocks)))
            self.next_start[uid] = stop
        return result

    def finish(self, request):
        _require(self.next_start.pop(request.request_id) == request.num_prompt_tokens
                 and request.num_computed_tokens == request.num_prompt_tokens, "incomplete capture at request EOF")
        del self.requests[request.request_id]


def selected_slots(cache, table, positions):
    _require(positions.ndim == 1 and positions.dtype == torch.int64, "invalid sample positions")
    _require(bool((positions >= 0).all()) and bool((positions[1:] > positions[:-1]).all()),
             "sample positions must be nonnegative and strictly increasing")
    _require(table.ndim == 1 and table.dtype in (torch.int32, torch.int64), "invalid absolute block table")
    logical = positions // cache.shape[2]
    _require(not len(logical) or int(logical[-1]) < len(table), "sample exceeds block table")
    blocks = table[logical].long()
    _require(bool(((blocks > 0) & (blocks < cache.shape[0])).all()), "sample was evicted/unallocated")
    slots = blocks * cache.shape[2] + positions % cache.shape[2]
    _require(slots.unique().numel() == slots.numel(), "sample physical slots alias")
    return blocks.to(cache.device), (positions % cache.shape[2]).to(cache.device)


@torch.no_grad()
def sample_chunk(bridge, tables, plan):
    _require(type(plan.stride) is int and plan.stride > 0 and 0 <= plan.start < plan.stop <= plan.length
             and plan.stop - plan.start <= MAX_CHUNK,
             "invalid native chunk extent")
    positions, states, replicas = plan.positions, {}, {}
    bridge._synchronize()
    for visit in bridge.visits:
        b, o = selected_slots(visit.kv, tables[visit.attention_name], positions)
        # Advanced-index ONLY the selected rows, never a full activation/cache copy.
        rows = visit.kv[b, :, o, :].cpu()
        groups = {"cached_k": rows[..., :visit.head_dim].flatten(1).contiguous(),
                  "cached_v": rows[..., visit.head_dim:].flatten(1).contiguous()}
        b, o = selected_slots(visit.conv, tables[visit.convolution_name], positions)
        for name, (offset, width) in zip(STATES[2:], visit.stream_ranges, strict=True):
            groups[name] = visit.conv[b, :, o, offset:offset + width].flatten(1).cpu().contiguous()
        for name, value in groups.items():
            _require(bool(torch.isfinite(value).all()), f"nonfinite sampled {name}")
            key = f"{visit.logical_visit}.{name}"
            if name in REPLICAS:
                replicas[key] = tensor_digest(value)
            if name not in REPLICAS or bridge.rank == 0:
                states[key] = value
    return {"format": FORMAT, "rank": bridge.rank, "world": bridge.world, "positions": positions,
            "signature": bridge._signature(), "states": states, "replicas": replicas}


def chunk_stem(plan, rank):
    return f"{plan.start}-{plan.stop}.rank{rank}"


def write_chunk(root, plan, sampled, identity):
    root = Path(root) / plan.artifact
    root.mkdir(parents=True, exist_ok=True)
    stem = chunk_stem(plan, sampled["rank"])
    path, receipt = root / f"{stem}.pt", root / f"{stem}.json"
    _require(not path.exists() and not receipt.exists(), "chunk already exists; use fresh raw directory")
    atomic_write(path, sampled, tensor=True)
    record = {"format": FORMAT, "identity": identity, "artifact": plan.artifact, "token_hash": plan.token_hash,
              "length": plan.length, "start": plan.start, "stop": plan.stop, "stride": plan.stride,
              "rank": sampled["rank"], "world": sampled["world"], "signature": sampled["signature"],
              "replicas": sampled["replicas"], "bytes": path.stat().st_size, "sha256": file_digest(path)}
    atomic_write(receipt, record)
    return record


def checked_chunks(root, row, *, world, stride, identity=None):
    """Return verified chunk metadata and lazy tensor views backed by the original rank files."""
    root = Path(root) / digest(row["id"])
    records = sorted((json.loads(p.read_text()) for p in root.glob("*.rank0.json")), key=lambda x: x["start"])
    _require(bool(records), "missing capture chunks")
    expected_start, chunks, signature = 0, [], records[0]["signature"]
    identity = records[0]["identity"] if identity is None else identity
    for first in records:
        start, stop = first["start"], first["stop"]
        _require(start == expected_start and start < stop <= len(row["input_ids"])
                 and stop - start <= MAX_CHUNK, "missing/replayed/out-of-range chunk")
        ranks = []
        for rank in range(world):
            stem = f"{start}-{stop}.rank{rank}"
            path, receipt = root / f"{stem}.pt", root / f"{stem}.json"
            _require(path.is_file() and receipt.is_file(), f"missing completed TP rank {rank}")
            record = json.loads(receipt.read_text())
            expected = {"format": FORMAT, "identity": identity, "artifact": digest(row["id"]),
                        "token_hash": row["input_ids_sha256"], "length": len(row["input_ids"]),
                        "start": start, "stop": stop, "stride": stride, "rank": rank,
                        "world": world, "signature": signature, "replicas": first["replicas"]}
            _require(all(record.get(k) == v for k, v in expected.items()), "chunk provenance/layout/hidden replicas disagree")
            _require(path.stat().st_size == record["bytes"] and file_digest(path) == record["sha256"],
                     "chunk file truncated or digest mismatched")
            value = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            _require(value["format"] == FORMAT and value["rank"] == rank and value["world"] == world
                     and digest(value["signature"]) == digest(signature) and value["replicas"] == first["replicas"],
                     "chunk payload metadata mismatch")
            positions = torch.arange((start + stride - 1) // stride * stride, stop, stride)
            _require(torch.equal(value["positions"], positions), "chunk sample positions differ")
            expected_keys = {f"{v['visit']}.{s}" for v in signature for s in STATES if rank == 0 or s not in REPLICAS}
            _require(set(value["states"]) == expected_keys, "missing/extra training states")
            ranks.append(value)
        chunks.append((len(positions), ranks))
        expected_start = stop
    _require(expected_start == len(row["input_ids"]), "capture lacks final prompt chunk/EOF")
    return identity, signature, chunks


def merge_document(raw, row, output, *, role, world, stride=16, chunk_size=1024, embeddings=None, identity=None, expected_split="train"):
    from scripts import inkling_ridge_fit as ridge
    from scripts.inkling_ridge_capture import CAPTURE_FORMAT, save_ref

    _require(expected_split in {"train", "select"} and row["split"] == expected_split and role in {"mini", "small"},
             "capture document outside requested split or model role")
    identity, signature, chunks = checked_chunks(raw, row, world=world, stride=stride, identity=identity)
    root = Path(output) / role / digest(row["id"])
    root.mkdir(parents=True, exist_ok=True)
    _require(not (root / "metadata.json").exists(), "merged capture exists; use fresh output")
    positions = torch.arange(0, len(row["input_ids"]), stride, dtype=torch.int64)
    shared = {"input_ids": torch.tensor(row["input_ids"], dtype=torch.int64), "positions": positions}
    if role == "mini":
        _require(isinstance(embeddings, torch.Tensor) and embeddings.ndim == 3
                 and embeddings.shape[:2] == (len(positions), 2) and bool(torch.isfinite(embeddings).all())
                 and bool((embeddings[0, 1] == 0).all()), "Mini needs normalized [t,t-1] embeddings with zero previous at t0")
        shared["embeddings"] = embeddings
    settings = {"format": CAPTURE_FORMAT, "role": role,
                "model": {"model": identity["model"], "revision": identity["model_revision"]},
                "document_id": row["id"], "text_sha256": row["prompt_sha256"],
                "input_ids_sha256": row["input_ids_sha256"], "tokenizer": row["tokenizer"],
                "stride": stride, "chunk_size": chunk_size, "runtime": identity,
                "config_sha256": identity["config_sha256"], "capture_revision": capture_revision(),
                "precision": "native packed-vLLM BF16 persistent states; exact BF16 hidden replicas"}
    if expected_split != "train":
        settings["split"] = expected_split
    meta = {"settings": settings, "shared": save_ref(root, "shared.pt", shared), "states": {},
            "visits": [{"physical_layer": v["physical"], "cache_slot": v["visit"],
                        "type": "full_attention" if v["window"] is None else "sliding_attention"}
                       for v in signature]}
    for visit in signature:
        for state in STATES:
            key = f"{visit['visit']}.{state}"
            width = visit["hidden_size"] if state in REPLICAS else visit["heads"] * visit["head_dim"] * world
            result = torch.empty((len(positions), width), dtype=torch.bfloat16)
            offset = 0
            for count, ranks in chunks:
                for rank, data in enumerate(ranks if state not in REPLICAS else ranks[:1]):
                    value = data["states"][key]
                    local_width = width if state in REPLICAS else width // world
                    _require(value.dtype == torch.bfloat16 and value.shape == (count, local_width)
                             and bool(torch.isfinite(value).all()), "sample tensor shape/dtype/nonfinite mismatch")
                    if state in REPLICAS:
                        _require(tensor_digest(value) == data["replicas"][key], "hidden replica payload mismatch")
                    result[offset:offset + count, rank * local_width:(rank + 1) * local_width].copy_(value)
                offset += count
            meta["states"][key] = save_ref(root, f"{key}.pt", result)
    ridge.atomic_save(root / "metadata.json", meta)
    return meta


def capture_revision():
    return digest({name: file_digest(Path(__file__).with_name(name)) for name in
                   ("inkling_training.py", "inkling_training_connector.py", "inkling_training_cli.py")})


def paired_embedding_ids(input_ids, stride):
    _require(type(stride) is int and stride > 0 and len(input_ids) > 0, "invalid embedding input/stride")
    ids = torch.tensor(input_ids, dtype=torch.int64)
    _require(ids.ndim == 1 and bool((ids >= 0).all()), "invalid embedding token IDs")
    positions = torch.arange(0, len(ids), stride)
    return torch.stack((ids[positions], ids[(positions - 1).clamp_min(0)]), 1)


@torch.no_grad()
def embedding_rpc(worker, input_ids, stride, directory, artifact):
    """Actual worker callback: lookup selected IDs with loaded native embed+norm.

    All ranks participate in VocabParallelEmbedding's collective. Only rank0
    persists data; every rank returns its digest. No forward over the document,
    no expert calls, no weight copy and no CPU normalization approximation.
    """
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    dist = importlib.metadata.distribution("vllm")
    verify_capture_source(dist.locate_file("vllm"), dist.version)
    rank = get_tensor_model_parallel_rank()
    model = worker.model_runner.get_model().model
    paired = paired_embedding_ids(input_ids, stride)
    device = model.embed_tokens.weight.device
    parts = []
    with gpu_sync_allowed():
        for start in range(0, len(paired), 512):
            value = model.embed_input_ids(paired[start:start + 512].flatten().to(device))
            parts.append(value.reshape(-1, 2, value.shape[-1]).cpu())
        embeddings = torch.cat(parts)
        embeddings[0, 1].zero_()
    info = {"rank": rank, "token_hash": digest(input_ids), "stride": stride,
            "shape": list(embeddings.shape), "sha256": tensor_digest(embeddings)}
    if rank == 0:
        path = Path(directory) / f"{artifact}.embeddings.pt"
        _require(not path.exists(), "embedding artifact already exists")
        atomic_write(path, {"info": info, "embeddings": embeddings}, tensor=True)
    return info
