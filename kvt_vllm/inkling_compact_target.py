"""Fresh target-only BF16 arena and one-copy, fully validated rank restore."""

from __future__ import annotations

import json
import math
import mmap
import os
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_map import _layout, _start, _width
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require

TARGET_FORMAT = "inkling-fresh-target-only-arena-v1"


def slots(config):
    entries, offset = {}, 0
    length = config["length"]
    for rank in range(config["target"]["identity"]["world"]):
        for spec in config["target"]["signature"]:
            for state in STATES:
                shape = (length - _start(spec, state, length), _width(spec, state))
                if state in STATES[:2]:
                    shape = (shape[0], spec["heads"], spec["head_dim"])
                count = math.prod(shape)
                entries[f"target/{rank}/{spec['visit']}/{state}"] = dict(shape=list(shape), count=count, offset=offset)
                offset += 2 * count
    return entries, offset


class TargetArena(Arena):
    @classmethod
    def create(cls, directory, identity, signature, length, prefix_sha256):
        _layout(signature)
        _require(type(length) is int and 0 < length <= 32767 and len(prefix_sha256) == 64, "invalid target prefix")
        _require(
            identity["runtime"] == VERSION
            and identity["precision"] == "torch.bfloat16"
            and type(identity["world"]) is int
            and identity["world"] > 0,
            "invalid target identity",
        )
        config = dict(
            format=TARGET_FORMAT,
            generation=uuid.uuid4().hex,
            length=length,
            prefix_sha256=prefix_sha256,
            target=dict(identity=identity, signature=signature),
            fresh_zero_storage=True,
        )
        entries, size = slots(config)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "storage").open("xb") as stream:
            # A newly created exclusive file guarantees zero bytes in every
            # unwritten region. Reserve tmpfs pages before exposing metadata.
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(stream.fileno(), 0, size)
            else:
                stream.truncate(size)
        atomic_write(directory / "arena.json", dict(config, slots=entries, bytes=size))
        return cls(directory)

    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "arena.json").read_text())
        _require(
            self.config["format"] == TARGET_FORMAT and self.config["fresh_zero_storage"] is True, "wrong target arena"
        )
        self.slots, size = slots(self.config)
        _require(
            self.config["slots"] == self.slots
            and self.config["bytes"] == size
            and (self.directory / "storage").stat().st_size == size,
            "target extent changed",
        )
        with (self.directory / "storage").open("r+b") as f:
            self.buffer = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_WRITE)

    def _entry(self, role, rank):
        _require(role == "target", "target-only arena cannot store donor tensors")
        return dict(super()._entry(role, rank), format=TARGET_FORMAT)

    def packed_rank(self, rank):
        self._entry("target", rank)
        entries = [value for key, value in self.slots.items() if key.startswith(f"target/{rank}/")]
        _require(
            entries
            and all(
                a["offset"] + 2 * a["count"] == b["offset"] for a, b in zip(entries[:-1], entries[1:], strict=True)
            ),
            "noncontiguous target rank",
        )
        return torch.frombuffer(
            self.buffer, dtype=torch.bfloat16, count=sum(s["count"] for s in entries), offset=entries[0]["offset"]
        )


@torch.inference_mode()
def restore_packed(bridge, arena, tables, request_id):
    """Validate all owners before writing; only transfer this rank once.

    Slot validation is reused only for the exact same live table tensor,
    cache capacity/page size/device and absolute retained positions.
    """
    snapshot = arena.snapshot("target", bridge.rank, request_id)
    _require(
        snapshot["format"] == FORMAT
        and snapshot["runtime"] == VERSION
        and (snapshot["rank"], snapshot["world"]) == (bridge.rank, bridge.world)
        and snapshot["signature"] == bridge._signature(),
        "target snapshot geometry differs",
    )
    length = snapshot["prefix_length"]
    _require(
        type(length) is int and length > 0 and len(snapshot["states"]) == len(bridge.visits), "invalid target extent"
    )
    devices = {tensor.device for visit in bridge.visits for tensor in (visit.kv, visit.conv)}
    _require(len(devices) == 1, "rank restore requires a single native device")
    host = arena.packed_rank(bridge.rank)
    _require(bool(torch.isfinite(host).all()), "nonfinite packed target")
    slot_cache = {}
    plan = []
    base_offset = next(v["offset"] for k, v in arena.slots.items() if k.startswith(f"target/{bridge.rank}/"))

    def allocated(cache, table, start):
        _require(isinstance(table, torch.Tensor), "invalid owner table")
        key = (
            table.data_ptr(),
            tuple(table.shape),
            table.dtype,
            table.device,
            cache.device,
            cache.shape[0],
            cache.shape[2],
            start,
            length,
        )
        if key not in slot_cache:
            slot_cache[key] = bridge._slots(cache, table, start, length)
        return slot_cache[key]

    for visit, state in zip(bridge.visits, snapshot["states"], strict=True):
        ks, cs = bridge._ranges(visit, length)
        _require((state["kv_start"], state["conv_start"]) == (ks, cs), "target retained positions differ")
        expected = dict(
            cached_k=(length - ks, visit.kv.shape[1], visit.head_dim),
            cached_v=(length - ks, visit.kv.shape[1], visit.head_dim),
        )
        expected.update(
            {
                name: (length - cs, visit.conv.shape[1] * width)
                for name, (_, width) in zip(STATES[2:], visit.stream_ranges, strict=True)
            }
        )
        _require(set(state["groups"]) == set(expected), "missing target groups")
        slices = {}
        for name, shape in expected.items():
            value = state["groups"][name]
            entry = arena.slots[f"target/{bridge.rank}/{visit.logical_visit}/{name}"]
            _require(value.dtype == torch.bfloat16 and tuple(value.shape) == shape, "target shape/dtype differs")
            slices[name] = ((entry["offset"] - base_offset) // 2, entry["count"], shape)
        plan.append(
            (
                visit,
                slices,
                allocated(visit.kv, tables[visit.attention_name], ks),
                allocated(visit.conv, tables[visit.convolution_name], cs),
            )
        )
    packed = host.to(next(iter(devices)), copy=True)
    bridge._synchronize()
    for visit, slices, (kb, ko), (cb, co) in plan:
        groups = {name: packed[offset : offset + count].view(shape) for name, (offset, count, shape) in slices.items()}
        visit.kv[kb, :, ko, :] = torch.cat((groups["cached_k"], groups["cached_v"]), -1)
        for name, (offset, width) in zip(STATES[2:], visit.stream_ranges, strict=True):
            visit.conv[cb, :, co, offset : offset + width] = groups[name].reshape(-1, visit.conv.shape[1], width)
    bridge._synchronize()
    return dict(
        packed_rank_elements=host.numel(),
        packed_rank_bytes=host.numel() * 2,
        host_to_device_copies=int(next(iter(devices)).type == "cuda"),
        validated_unique_slot_tables=len(slot_cache),
        all_owners_validated_before_write=True,
    )
