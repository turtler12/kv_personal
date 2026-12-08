"""Exact-state delta transport; immutable native-head template, fresh global rows."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_target import restore_packed
from kvt_vllm.inkling_compact_target import slots as full_slots
from kvt_vllm.inkling_live import Arena, _signature
from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require

DELTA_FORMAT = "inkling-delta-global32-native-template-v1"


def template_spec(identity, signature, head_ids, deployment, *, head=12, rows=32):
    _require(len(head_ids) == head and all(type(t) is int and t >= 0 for t in head_ids), "invalid exact head IDs")
    _require(
        identity["precision"] == "torch.bfloat16" and identity["runtime"] == VERSION, "template dtype/runtime differs"
    )
    _require(
        all(_start(s, "conv_k", head + rows) >= head for s in signature), "template convolution overlaps native head"
    )
    return dict(
        identity=identity,
        signature=json.loads(json.dumps(signature)),
        head_ids=head_ids,
        head_sha256=digest(head_ids),
        head=head,
        rows=rows,
        length=head + rows,
        deployment_sha256=deployment,
        groups=list(STATES),
        invariant="native KV opening; all remaining local KV and retained convolution zero",
        native_positions=list(range(head)),
        dynamic_positions=list(range(head, head + rows)),
    )


def dynamic_slots(config):
    result, offset = {}, 0
    for rank in range(config["target"]["identity"]["world"]):
        for spec in config["target"]["signature"]:
            if spec["window"] is not None:
                continue
            for state in STATES[:2]:
                shape = [config["template"]["rows"], spec["heads"], spec["head_dim"]]
                count = math.prod(shape)
                result[f"target/{rank}/{spec['visit']}/{state}"] = dict(shape=shape, count=count, offset=offset)
                offset += 2 * count
    return result, offset


class DeltaArena(Arena):
    @classmethod
    def create(cls, directory, spec, prefix_ids, head_reference, *, reference_artifact=None):
        _require(
            len(prefix_ids) == spec["length"] and prefix_ids[: spec["head"]] == spec["head_ids"],
            "delta prefix/head mismatch",
        )
        config = dict(
            format=DELTA_FORMAT,
            generation=uuid.uuid4().hex,
            length=len(prefix_ids),
            prefix_sha256=digest(prefix_ids),
            target=dict(identity=spec["identity"], signature=spec["signature"]),
            template=spec,
            template_key=digest(spec),
            head_reference=head_reference,
            reference_artifact=reference_artifact,
        )
        entries, size = dynamic_slots(config)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "storage").open("xb") as stream:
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
            self.config["format"] == DELTA_FORMAT and self.config["template_key"] == digest(self.config["template"]),
            "delta template identity changed",
        )
        spec = self.config["template"]
        _require(
            spec
            == template_spec(
                spec["identity"],
                spec["signature"],
                spec["head_ids"],
                spec["deployment_sha256"],
                head=spec["head"],
                rows=spec["rows"],
            ),
            "template definition changed",
        )
        _require(
            self.config["target"] == dict(identity=spec["identity"], signature=spec["signature"])
            and self.config["length"] == spec["length"],
            "delta layout changed",
        )
        self.slots, size = dynamic_slots(self.config)
        _require(
            self.slots == self.config["slots"]
            and size == self.config["bytes"] == (self.directory / "storage").stat().st_size,
            "delta extent changed",
        )
        with (self.directory / "storage").open("r+b") as stream:
            self.buffer = mmap.mmap(stream.fileno(), size)

    def packed_rank(self, rank):
        entries = [v for k, v in self.slots.items() if k.startswith(f"target/{rank}/")]
        _require(bool(entries), "missing dynamic rank")
        return torch.frombuffer(
            self.buffer, dtype=torch.bfloat16, count=sum(v["count"] for v in entries), offset=entries[0]["offset"]
        )


class TemplateView:
    """The existing validated packed restore reads an owned GPU tensor here."""

    def __init__(self, config, rank, packed):
        self.config, self.rank, self.packed = config, rank, packed
        self.slots, _ = full_slots(config)
        self.base = next(v["offset"] for k, v in self.slots.items() if k.startswith(f"target/{rank}/"))

    def tensor(self, visit, state):
        entry = self.slots[f"target/{self.rank}/{visit}/{state}"]
        offset = (entry["offset"] - self.base) // 2
        return self.packed[offset : offset + entry["count"]].view(entry["shape"])

    def packed_rank(self, rank):
        _require(rank == self.rank, "template TP owner differs")
        return self.packed

    def snapshot(self, role, rank, request_id):
        _require(role == "target" and rank == self.rank, "template snapshot owner differs")
        signature = _signature(self.config["target"]["signature"])
        return dict(
            format=FORMAT,
            runtime=VERSION,
            rank=rank,
            world=self.config["target"]["identity"]["world"],
            request_id=request_id,
            prefix_length=self.config["length"],
            signature=signature,
            states=[
                dict(
                    kv_start=_start(s, "cached_k", self.config["length"]),
                    conv_start=_start(s, "conv_k", self.config["length"]),
                    groups={n: self.tensor(s["visit"], n) for n in STATES},
                )
                for s in signature
            ],
        )


@torch.inference_mode()
def initialize_template(arena, rank, head_snapshot, device):
    spec = arena.config["template"]
    _require(
        head_snapshot["signature"] == _signature(spec["signature"])
        and head_snapshot["rank"] == rank
        and head_snapshot["world"] == spec["identity"]["world"]
        and head_snapshot["prefix_length"] == spec["head"],
        "actual native head geometry differs",
    )
    entries, _ = full_slots(arena.config)
    count = sum(v["count"] for k, v in entries.items() if k.startswith(f"target/{rank}/"))
    cpu = torch.zeros(count, dtype=torch.bfloat16)
    view = TemplateView(arena.config, rank, cpu)
    for layer in spec["signature"]:
        start = _start(layer, "cached_k", spec["length"])
        if start < spec["head"]:
            native = head_snapshot["states"][layer["visit"]]
            for name in STATES[:2]:
                value = native["groups"][name]
                first = start - native["kv_start"]
                _require(first >= 0 and first + spec["head"] - start <= len(value), "native head extent missing")
                view.tensor(layer["visit"], name)[: spec["head"] - start].copy_(
                    value[first : first + spec["head"] - start]
                )
    _require(bool(torch.isfinite(cpu).all()), "nonfinite native template")
    physical_sha = hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
    return dict(
        packed=cpu.to(device, copy=True),
        tensor_sha256=physical_sha,
        template_key=arena.config["template_key"],
        head_reference=arena.config["head_reference"],
    )


@torch.inference_mode()
def materialize(arena, rank, resident):
    _require(
        resident["template_key"] == arena.config["template_key"]
        and resident["head_reference"] == arena.config["head_reference"],
        "resident head provenance mismatch",
    )
    dynamic = arena.packed_rank(rank)
    _require(bool(torch.isfinite(dynamic).all()), "nonfinite dynamic globals")
    dynamic = dynamic.to(resident["packed"].device, copy=True)
    view = TemplateView(arena.config, rank, resident["packed"].clone())
    base = next(v["offset"] for k, v in arena.slots.items() if k.startswith(f"target/{rank}/"))
    for key, entry in arena.slots.items():
        if not key.startswith(f"target/{rank}/"):
            continue
        _, _, visit, state = key.split("/")
        offset = (entry["offset"] - base) // 2
        view.tensor(int(visit), state)[arena.config["template"]["head"] :].copy_(
            dynamic[offset : offset + entry["count"]].view(entry["shape"])
        )
    return view


@torch.inference_mode()
def restore_delta(bridge, arena, tables, request_id, templates, root):
    key = arena.config["template_key"]
    miss = key not in templates
    if miss:
        reference = arena.config["head_reference"]
        head = Arena(Path(root) / reference["artifact"])
        try:
            _require(
                head.config["source"]["identity"] == arena.config["target"]["identity"]
                and head.config["prefix_sha256"] == arena.config["template"]["head_sha256"]
                and head.ready("source", bridge.rank) == reference["rank_receipts"][bridge.rank],
                "actual native template source differs",
            )
            snapshot = head.snapshot("source", bridge.rank, reference["rank_receipts"][bridge.rank]["request_id"])
            templates[key] = initialize_template(arena, bridge.rank, snapshot, bridge.visits[0].kv.device)
            del snapshot
        finally:
            head.close()
    view = materialize(arena, bridge.rank, templates[key])
    receipt = restore_packed(bridge, view, tables, request_id)
    receipt.update(
        template_key=key,
        template_cache_hit=not miss,
        template_tensor_sha256=templates[key]["tensor_sha256"],
        dynamic_rank_bytes=arena.packed_rank(bridge.rank).numel() * 2,
        template_resident_rank_bytes=templates[key]["packed"].numel() * 2,
        full_target_host_transfer=False,
        packed_restore_copy_kind="device_to_device" if view.packed.device.type == "cuda" else "cpu",
        dynamic_host_to_device_bytes=arena.packed_rank(bridge.rank).numel() * 2
        if view.packed.device.type == "cuda"
        else 0,
        immutable_template=True,
    )
    reference = arena.config.get("reference_artifact")
    if reference:
        reference = Arena(Path(root) / reference)
        try:
            expected = reference.snapshot("target", bridge.rank, request_id)
            actual = bridge.export_request(tables, arena.config["length"], request_id=request_id)
            checked = 0
            for a, b in zip(actual["states"], expected["states"], strict=True):
                _require(
                    (a["kv_start"], a["conv_start"]) == (b["kv_start"], b["conv_start"]),
                    "physical restored positions differ",
                )
                for state in STATES:
                    _require(
                        torch.equal(
                            a["groups"][state].contiguous().view(torch.uint8),
                            b["groups"][state].contiguous().view(torch.uint8),
                        ),
                        "actual restored state differs: " + state,
                    )
                    checked += 1
            receipt["physical_parity"] = dict(
                all_six_states_bitwise_equal=True, tensors=checked, charged_in_request=True
            )
            del expected, actual, a, b
        finally:
            reference.close()
    return receipt
