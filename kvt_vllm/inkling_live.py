"""One-use shared-memory handoff for the bounded 32K Inkling experiment.

Create arenas in a common /dev/shm bind mount before starting the request clock.
Only JSON control records are serialized. BF16 tensor storage is mmap shared;
no tensor files, tensor hashes, pickle, CUDA IPC, or changed ridge precision.
Each role/rank has one exclusive writer and an immutable completion record.
The arena must stay alive until the receiver finishes. No reuse or recycling is
supported; interrupted writes require a fresh arena. This is a trusted local
process transport, not a durable or adversarially authenticated artifact.
"""

from __future__ import annotations

import copy
import json
import math
import mmap
import os
import time
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_map import _layout, _provenance, _slice, _start, _width
from kvt_vllm.inkling_training import REPLICAS, STATES
from kvt_vllm.inkling_transfer import (
    SchedulerPlans,
    TransferPlan,
    artifact_name,
    atomic_write,
    digest,
    load_prefix_length,
    prefix_token_hash,
)
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require
from scripts.inkling_ridge_apply import ResidentRidge, _sync
from scripts.inkling_ridge_capture import source_visits

ARENA_FORMAT = "inkling-local-shared-arena-v1"


def _signature(value):
    return [{**s, "streams": [tuple(pair) for pair in s["streams"]]} for s in value]


def _slots(config):
    """Deterministic contiguous BF16 extents, regenerated when attaching."""
    offset, slots = 0, {}

    def add(key, shape):
        nonlocal offset
        count = math.prod(shape)
        slots[key] = {"shape": list(shape), "offset": offset, "count": count}
        offset += 2 * count

    length = config["length"]
    for role in ("source", "target"):
        entry = config[role]
        retained = config.get("source_visit_limit", len(entry["signature"])) if role == "source" else len(entry["signature"])
        for rank in range(entry["identity"]["world"]):
            for spec in entry["signature"][:retained]:
                for state in STATES:
                    shape = (length - _start(spec, state, length), _width(spec, state))
                    if state in STATES[:2]:
                        shape = (shape[0], spec["heads"], spec["head_dim"])
                    add(f"{role}/{rank}/{spec['visit']}/{state}", shape)
    if not config.get("omit_embeddings", False):
        add("embeddings", (length, 2, config["source"]["signature"][0]["hidden_size"]))
    return slots, offset


class Arena:
    @classmethod
    def create(cls, directory, *, source_identity, source_signature, target_identity, target_signature,
               length, prefix_sha256):
        _require(type(length) is int and 0 < length <= 32767, "live experiment supports prefixes up to 32767")
        _require(isinstance(prefix_sha256, str) and len(prefix_sha256) == 64, "prefix digest required")
        for identity, signature in ((source_identity, source_signature), (target_identity, target_signature)):
            _layout(signature)
            _require(identity["runtime"] == VERSION and identity["precision"] == "torch.bfloat16"
                     and type(identity["world"]) is int and identity["world"] > 0, "invalid arena runtime/TP")
        config = {"format": ARENA_FORMAT, "generation": uuid.uuid4().hex, "length": length,
                  "prefix_sha256": prefix_sha256,
                  "source": {"identity": source_identity, "signature": source_signature},
                  "target": {"identity": target_identity, "signature": target_signature}}
        slots, size = _slots(config)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "storage").open("xb") as stream:
            # Reserve actual tmpfs capacity before timed execution; fail here,
            # rather than SIGBUS in a worker when a sparse file fills /dev/shm.
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(stream.fileno(), 0, size)
            else:
                stream.truncate(size)  # macOS CPU fixtures only.
        atomic_write(directory / "arena.json", {**config, "slots": slots, "bytes": size})
        return cls(directory)

    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "arena.json").read_text())
        _require(self.config["format"] == ARENA_FORMAT, "unknown arena format")
        slots, size = _slots(self.config)
        _require(self.config["slots"] == slots and self.config["bytes"] == size
                 and (self.directory / "storage").stat().st_size == size, "arena extents changed")
        self.slots = slots
        with (self.directory / "storage").open("r+b") as stream:
            self.buffer = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE)

    def tensor(self, key):
        spec = self.slots[key]
        return torch.frombuffer(self.buffer, dtype=torch.bfloat16, count=spec["count"],
                                offset=spec["offset"]).reshape(spec["shape"])

    def close(self):
        # Caller must release every borrowed tensor view first.
        self.buffer.close()

    def claim(self, role, rank=0):
        self._entry(role, rank)
        with (self.directory / f"{role}.{rank}.writing").open("x") as stream:
            stream.write(self.config["generation"])

    def _entry(self, role, rank):
        _require(role in {"source", "target", "embeddings"}, "unknown arena role")
        world = 1 if role == "embeddings" else self.config[role]["identity"]["world"]
        _require(type(rank) is int and 0 <= rank < world, "arena rank out of range")
        return {"format": ARENA_FORMAT, "generation": self.config["generation"], "role": role, "rank": rank,
                "prefix_length": self.config["length"], "prefix_sha256": self.config["prefix_sha256"]}

    def publish(self, role, rank, request_id):
        entry = self._entry(role, rank)
        _require(isinstance(request_id, str) and request_id, "request ID required")
        _require((self.directory / f"{role}.{rank}.writing").read_text() == self.config["generation"],
                 "writer generation mismatch")
        path = self.directory / f"{role}.{rank}.ready.json"
        _require(not path.exists(), "arena completion is immutable")
        # This digest identifies control metadata ONLY; it is not a tensor hash.
        atomic_write(path, {**entry, "request_id": request_id, "sha256": digest(entry),
                            "digest_scope": "arena-generation-and-rank-metadata-only"})

    def ready(self, role, rank=0):
        value = json.loads((self.directory / f"{role}.{rank}.ready.json").read_text())
        expected = self._entry(role, rank)
        _require(all(value.get(k) == v for k, v in expected.items()) and value.get("sha256") == digest(expected),
                 "stale or mismatched arena generation")
        return value

    def snapshot(self, role, rank, request_id):
        entry, length = self.config[role], self.config["length"]
        self._entry(role, rank)
        signature = _signature(entry["signature"])
        kept = self.config.get("source_visit_limit", len(signature)) if role == "source" else len(signature)
        return {"format": FORMAT, "runtime": VERSION, "rank": rank, "world": entry["identity"]["world"],
                "request_id": request_id, "prefix_length": length, "signature": signature,
                "states": [{"kv_start": _start(s, "cached_k", length), "conv_start": _start(s, "conv_k", length),
                            "groups": {name: self.tensor(f"{role}/{rank}/{s['visit']}/{name}") for name in STATES}}
                           for s in signature[:kept]]}

    def envelopes(self, role):
        entries = []
        for rank in range(self.config[role]["identity"]["world"]):
            receipt = self.ready(role, rank)
            entries.append({"identity": copy.deepcopy(self.config[role]["identity"]),
                            "prefix_sha256": self.config["prefix_sha256"],
                            "snapshot": self.snapshot(role, rank, receipt["request_id"])})
        _require(len({e["snapshot"]["request_id"] for e in entries}) == 1, "TP ranks captured different requests")
        return entries


@torch.no_grad()
def capture_into(bridge, tables, arena, request_id):
    """Copy retained native pages directly into shared CPU views, then publish."""
    expected = arena.config["source"]
    _require(bridge._signature() == _signature(expected["signature"])
             and bridge.world == expected["identity"]["world"], "live source geometry mismatch")
    arena.claim("source", bridge.rank)
    length = arena.config["length"]
    snapshot = arena.snapshot("source", bridge.rank, request_id)
    bridge._synchronize()
    kept = arena.config.get("source_visit_limit", len(bridge.visits))
    slots = bridge.request_slots()
    for visit, state in zip(bridge.visits[:kept], snapshot["states"], strict=True):
        kb, ko = slots(visit.kv, tables[visit.attention_name], state["kv_start"], length)
        cb, co = slots(visit.conv, tables[visit.convolution_name], state["conv_start"], length)
        rows = visit.kv[kb, :, ko, :]
        state["groups"]["cached_k"].copy_(rows[..., :visit.head_dim])
        state["groups"]["cached_v"].copy_(rows[..., visit.head_dim:])
        conv = visit.conv[cb, :, co, :]
        for name, (offset, width) in zip(STATES[2:], visit.stream_ranges, strict=True):
            state["groups"][name].copy_(conv[..., offset:offset + width].flatten(1))
    bridge._synchronize()
    arena.publish("source", bridge.rank, request_id)


class LiveMapper:
    """Prepare fixed geometry once; identical FP32 matmul/BF16 output to translate.

    Raw-prefix only, no native opening; bounded single-use arenas. Startup checks
    all map/provenance/shape metadata. Each request still checks finite features
    and predictions and exact hidden replicas; it never hashes tensor bytes.
    """
    weight_dtypes = (torch.float32,)
    expected_neighbors = staticmethod(source_visits)

    def __init__(self, resident, arena, *, provenance, batch_rows=512):
        _require(isinstance(resident, ResidentRidge) and not resident.closed, "open resident checkpoint required")
        _require(type(batch_rows) is int and batch_rows > 0, "positive map batch required")
        self.resident, self.arena, self.batch_rows = resident, arena, batch_rows
        source, target = arena.config["source"], arena.config["target"]
        sl, tl = _layout(source["signature"]), _layout(target["signature"])
        _provenance(provenance, source["identity"], target["identity"], sl, tl)
        index = resident.index
        _require(index["complete"] is True and index["run"]["provenance"] == provenance
                 and index["run"]["lambda"] == 0.01 and index["run"]["lambda_scale"] == "sum",
                 "ridge checkpoint convention mismatch")
        _require(all(s["physical"] == s["visit"] and s["pass"] == 0 for s in target["signature"]),
                 "Small target must be nonlooping")
        self.plans, seen = [], set()
        for _, _, metadata, weights in resident._entries:
            spec = metadata["map"]
            visit, name, neighbors = spec["target_visit"], spec["state"], spec["source_visits"]
            _require((visit, name) not in seen and name in STATES and 0 <= visit < len(tl), "invalid live map")
            seen.add((visit, name))
            _require(neighbors == self.expected_neighbors(sl, tl, visit), "incorrect compatible source visits")
            width = _width(target["signature"][visit], name)
            input_width = sum(_width(source["signature"][v], name) *
                              (1 if name in REPLICAS else source["identity"]["world"]) for v in neighbors)
            input_width += 2 * source["signature"][0]["hidden_size"]
            output_width = width * (1 if name in REPLICAS else target["identity"]["world"])
            _require(weights.dtype in self.weight_dtypes and tuple(weights.shape) == (input_width, output_width),
                     "live ridge geometry/precision mismatch")
            begin = _start(target["signature"][visit], name, arena.config["length"])
            _require(all(_start(source["signature"][v], name, arena.config["length"]) <= begin for v in neighbors),
                     "required donor history was evicted")
            self.plans.append((visit, name, neighbors, weights, begin, width))
        _require(seen == {(v, s) for v in range(len(tl)) for s in STATES}, "missing six-state maps")

    @torch.no_grad()
    def run(self, request_id):
        _require(not self.resident.closed, "resident mapper is closed")
        started = time.perf_counter()
        arena, device = self.arena, self.resident.device
        sources = arena.envelopes("source")
        arena.ready("embeddings")
        embeddings = arena.tensor("embeddings")
        _require(bool((embeddings[0, 1] == 0).all()) and torch.equal(embeddings[1:, 1], embeddings[:-1, 0]),
                 "unaligned native embeddings")
        for spec in arena.config["source"]["signature"]:
            for name in REPLICAS:
                first = sources[0]["snapshot"]["states"][spec["visit"]]["groups"][name]
                _require(all(torch.equal(e["snapshot"]["states"][spec["visit"]]["groups"][name], first)
                             for e in sources[1:]), "hidden TP replicas differ")
        world, length = arena.config["target"]["identity"]["world"], arena.config["length"]
        for rank in range(world):
            arena.claim("target", rank)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for visit, name, neighbors, weights, begin, width in self.plans:
            outputs = [arena.tensor(f"target/{rank}/{visit}/{name}").flatten(1) for rank in range(world)]
            for offset in range(begin, length, self.batch_rows):
                stop = min(length, offset + self.batch_rows)
                features = [_slice(sources, v, name, offset, stop, device, replicate=name in REPLICAS) for v in neighbors]
                features.append(embeddings[offset:stop].flatten(1).to(device, torch.float32))
                x = torch.cat(features, dim=-1)
                prediction = (x @ weights).to(torch.bfloat16)
                finite.logical_and_(torch.isfinite(x).all() & torch.isfinite(prediction).all())
                for rank, output in enumerate(outputs):
                    part = prediction if name in REPLICAS else prediction[:, rank * width:(rank + 1) * width]
                    output[offset - begin:stop - begin].copy_(part)
        _require(bool(finite), "nonfinite live map features/output")
        _sync(device)
        for rank in range(world):
            arena.publish("target", rank, request_id)
        return {"format": "inkling-live-map-receipt-v1", "generation": arena.config["generation"],
                "mapper_device": str(device), "resident_bytes": self.resident.resident_bytes,
                "prefix_length": length, "translation_wall_seconds": time.perf_counter() - started,
                "tensor_serialization": False, "tensor_hashing": False,
                "scope": "shared-view checks, FP32 maps, BF16 host copies and ready records; not end-to-end"}


class LivePlans(SchedulerPlans):
    """Native scheduler lifecycle with generation-checked shared views."""
    def __init__(self, root, identity, world):
        super().__init__(root, identity, world)
        self.arenas = {}

    def arena(self, artifact):
        artifact_name({"inkling_artifact": artifact})
        if artifact not in self.arenas:
            self.arenas[artifact] = Arena(self.root / artifact)
        return self.arenas[artifact]

    def receipts(self, request, length):
        artifact = artifact_name(request.kv_transfer_params)
        arena = self.arena(artifact)
        _require(arena.config["target"]["identity"] == self.identity and arena.config["length"] == length
                 and arena.config["prefix_sha256"] == prefix_token_hash(request.prompt_token_ids, length),
                 "live target identity/prefix mismatch")
        return [arena.ready("target", rank) for rank in range(self.world)]

    def matched(self, request, computed):
        if (request.kv_transfer_params or {}).get("inkling_action") != "load":
            return 0, False
        _require(computed == 0, "live load requires zero local cache hits")
        length = load_prefix_length(request)
        self.receipts(request, length)
        return length, False

    def allocated(self, request, blocks, external):
        if external == 0:
            return
        _require((request.kv_transfer_params or {}).get("inkling_action") == "load", "external tokens require load")
        length = load_prefix_length(request)
        _require(external == length, "live external prefix differs")
        _require(request.request_id not in self.loads and request.request_id not in self.completed_loads,
                 "live request was reallocated/preempted")
        receipts = self.receipts(request, length)
        self.loads[request.request_id] = TransferPlan(
            request.request_id, artifact_name(request.kv_transfer_params), length,
            prefix_token_hash(request.prompt_token_ids, length),
            tuple(tuple(b.block_id for b in group) for group in blocks.blocks),
            receipts=receipts, prompt_length=int(request.num_prompt_tokens), native_start=length, native_stop=length)
        self.requests[request.request_id] = request
