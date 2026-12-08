"""Compact FP32 source features in single-use shared memory.

Only global native K/V bin means and native paired embedding means leave the
source GPU. Tensor storage is mmap, not pickle; control digests identify the
one-use generation and exact source positions, not tensor content. The trusted
same-host arena stays alive until the target has finished its native suffix.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_live import Arena, _signature
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require

FORMAT = "inkling-compact-pooled-source-v1"


def validate_bins(bins, length):
    _require(isinstance(bins, list) and 0 < len(bins) <= 32, "one to 32 compact bins required")
    previous = 0
    for pair in bins:
        _require(isinstance(pair, list) and len(pair) == 2 and all(type(x) is int for x in pair), "invalid bin")
        a, b = pair
        _require(previous <= a < b < length, "bins overlap, exceed source prefix, or include query")
        previous = b


def slots(config):
    result, offset = {}, 0
    def add(key, shape):
        nonlocal offset
        count = math.prod(shape)
        result[key] = dict(shape=list(shape), count=count, offset=offset)
        offset += 4 * count
    count = len(config["bins"])
    for rank in range(config["identity"]["world"]):
        for spec in config["signature"]:
            if spec["window"] is None and ("global_visits" not in config or spec["visit"] in config["global_visits"]):
                for state in ("cached_k", "cached_v"):
                    add(f"source/{rank}/{spec['visit']}/{state}", (count, spec["heads"] * spec["head_dim"]))
    add("embeddings", (count, 2 * config["signature"][0]["hidden_size"]))
    return result, offset


class PooledArena(Arena):
    @classmethod
    def create(cls, directory, identity, signature, ids, bins, *, global_visits=None):
        validate_bins(bins, len(ids))
        config = dict(format=FORMAT, generation=uuid.uuid4().hex, identity=identity,
                      signature=signature, length=len(ids), prefix_sha256=digest(ids), bins=bins)
        if global_visits is not None:
            possible = [s["visit"] for s in signature if s["window"] is None]
            _require(list(global_visits) == [v for v in possible if v in global_visits] and global_visits,
                     "invalid donor feature visits")
            config["global_visits"] = list(global_visits)
        entries, size = slots(config)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "storage").open("xb") as stream:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(stream.fileno(), 0, size)
            else:
                stream.truncate(size)
        atomic_write(directory / "arena.json", {**config, "slots": entries, "bytes": size})
        return cls(directory)

    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "arena.json").read_text())
        _require(self.config["format"] == FORMAT, "unknown pooled arena")
        validate_bins(self.config["bins"], self.config["length"])
        self.slots, size = slots(self.config)
        _require(self.config["slots"] == self.slots and size == self.config["bytes"]
                 and (self.directory / "storage").stat().st_size == size, "pooled storage extents changed")
        with (self.directory / "storage").open("r+b") as stream:
            self.buffer = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE)

    def tensor(self, key):
        entry = self.slots[key]
        return torch.frombuffer(self.buffer, dtype=torch.float32, count=entry["count"],
                                offset=entry["offset"]).reshape(entry["shape"])

    def _entry(self, role, rank):
        _require(role in {"source", "embeddings"}, "invalid pooled role")
        world = self.config["identity"]["world"] if role == "source" else 1
        _require(type(rank) is int and 0 <= rank < world, "invalid pooled rank")
        return dict(format=FORMAT, generation=self.config["generation"], role=role, rank=rank,
                    prefix_length=self.config["length"], prefix_sha256=self.config["prefix_sha256"],
                    geometry_and_bins_sha256=digest([self.config["identity"], self.config["signature"], self.config["bins"]] + ([self.config["global_visits"]] if "global_visits" in self.config else [])))

    def verified(self, identity, signature, ids, bins):
        _require(self.config["identity"] == identity and _signature(self.config["signature"]) == signature
                 and self.config["prefix_sha256"] == digest(ids) and self.config["length"] == len(ids)
                 and self.config["bins"] == bins, "pooled source identity/positions differ")
        receipts = [self.ready("source", rank) for rank in range(identity["world"])]
        _require(len({r["request_id"] for r in receipts}) == 1, "pooled TP request mismatch")
        self.ready("embeddings")
        return receipts


@torch.inference_mode()
def pool_native_cache(bridge, tables, arena, request_id, *, bounded=False):
    """Called while native connector still holds this request's HMA pages."""
    _require(bridge._signature() == _signature(arena.config["signature"])
             and bridge.world == arena.config["identity"]["world"], "pooled cache geometry differs")
    arena.claim("source", bridge.rank)
    for visit in bridge.visits:
        if visit.window is not None or ("global_visits" in arena.config and visit.logical_visit not in arena.config["global_visits"]):
            continue
        bins = arena.config["bins"]
        if bounded:
            first, last = bounded_extent(bins, arena.config["length"])
            blocks, offsets = bridge._slots(visit.kv, tables[visit.attention_name], first, last)
            values = pooled_means(visit.kv[blocks, :, offsets, :], bins, first)
        else:
            pooled = []
            for a, b in bins:
                blocks, offsets = bridge._slots(visit.kv, tables[visit.attention_name], a, b)
                pooled.append(visit.kv[blocks, :, offsets, :].float().mean(0))
            values = torch.stack(pooled)
        for name, value in (("cached_k", values[..., :visit.head_dim]),
                            ("cached_v", values[..., visit.head_dim:])):
            arena.tensor(f"source/{bridge.rank}/{visit.logical_visit}/{name}").copy_(value.flatten(1))
    bridge._synchronize()
    arena.publish("source", bridge.rank, request_id)


@torch.inference_mode()
def pooled_embeddings(embed, input_ids, bins, device):
    """All native TP ranks must call embed in this identical order."""
    validate_bins(bins, len(input_ids))
    rows = []
    for a, b in bins:
        ids = torch.tensor([[input_ids[t], input_ids[t - 1] if t else input_ids[0]]
                            for t in range(a, b)], device=device, dtype=torch.long)
        value = embed(ids.flatten()).reshape(b - a, 2, -1).float()
        if a == 0:
            value[0, 1].zero_()
        rows.append(value.flatten(1).mean(0))
    return torch.stack(rows)


def bounded_extent(bins, length):
    validate_bins(bins, length)
    _require(length <= 2048 and all(b == c for (_, b), (c, _) in zip(bins[:-1], bins[1:], strict=True)),
             "batched gather requires a bounded donor and adjacent native positions")
    return bins[0][0], bins[-1][1]


def pooled_means(native, bins, first):
    # Preserve the original FP32 mean on each contiguous bin on the same device.
    return torch.stack([native[a-first:b-first].float().mean(0) for a,b in bins])


@torch.inference_mode()
def bounded_embeddings(embed, input_ids, bins, device):
    first,last=bounded_extent(bins,len(input_ids))
    current=torch.tensor(input_ids[first:last],device=device,dtype=torch.long)
    prev=torch.tensor(([input_ids[0]] if first==0 else [])+input_ids[max(0, first-1):last-1],
                      device=device,dtype=torch.long)
    indices=torch.stack((current,prev),dim=1)
    values=embed(indices.flatten()).reshape(len(current),2,-1)
    if first==0:
        values[0,1].zero_()
    return pooled_means(values.flatten(1),bins,first)
