"""Same-policy compact timing with packed fresh heads and charged concurrent work.

Only native head transport/scheduling changes. A long conditional request may
speculatively compute its head before routing; that work is joined and charged
inside the one cold clock even when the final route is native fallback.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_head_timing as head
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_live import _signature
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = "compact-wide-packed-fresh-head-concurrent-v1"


def implementation_sha():
    return digest(
        {
            "head": head.implementation_sha(),
            **{
                name: file_digest(Path(__file__).with_name(name))
                for name in ("inkling_compact_parallel_timing.py", "inkling_compact_parallel_connector.py")
            },
        }
    )


@torch.inference_mode()
def capture_packed_head(bridge, tables, arena, request_id):
    """One canonical packed BF16 D2H copy and one byte-verifying H2D copy/rank."""
    expected = arena.config["source"]
    _require(
        bridge._signature() == _signature(expected["signature"]) and bridge.world == expected["identity"]["world"],
        "native head geometry differs",
    )
    length = arena.config["length"]
    _require(length == 12, "packed transport is restricted to fresh12-token native heads")
    began = time.perf_counter()
    arena.claim("source", bridge.rank)
    chunks, slots = [], []
    for visit in bridge.visits:
        ks, cs = bridge._ranges(visit, length)
        kb, ko = bridge._slots(visit.kv, tables[visit.attention_name], ks, length)
        cb, co = bridge._slots(visit.conv, tables[visit.convolution_name], cs, length)
        kv = visit.kv[kb, :, ko, :]
        conv = visit.conv[cb, :, co, :]
        groups = [kv[..., : visit.head_dim], kv[..., visit.head_dim :]]
        groups += [conv[..., off : off + width].flatten(1) for off, width in visit.stream_ranges]
        for name, value in zip(STATES, groups, strict=True):
            slot = arena.slots[f"source/{bridge.rank}/{visit.logical_visit}/{name}"]
            _require(
                value.dtype == torch.bfloat16 and list(value.shape) == slot["shape"], "native head state extent differs"
            )
            chunks.append(value.contiguous().flatten())
            slots.append(slot)
    _require(
        all(a["offset"] + 2 * a["count"] == b["offset"] for a, b in zip(slots[:-1], slots[1:], strict=True)),
        "native rank storage is not contiguous",
    )
    packed = torch.cat(chunks)
    host = torch.frombuffer(arena.buffer, dtype=torch.bfloat16, count=packed.numel(), offset=slots[0]["offset"])
    host.copy_(packed)
    copied = time.perf_counter()
    # Compare actual shared-memory bytes against the actual native paged-cache
    # values gathered above, including signed zero/NaN bit patterns. No change
    # to arithmetic, layout, retention boundaries or precision is introduced.
    roundtrip = host.to(packed.device, copy=True)
    _require(
        bool(torch.eq(roundtrip.view(torch.uint8), packed.view(torch.uint8)).all()),
        "native head byte roundtrip differs",
    )
    bridge._synchronize()
    audited = time.perf_counter()
    arena.publish("source", bridge.rank, request_id)
    receipt = dict(
        rank=bridge.rank,
        generation=arena.config["generation"],
        request_id=request_id,
        prefix_sha256=arena.config["prefix_sha256"],
        prefix_length=length,
        all_states_bitwise_equal=True,
        checked_state_tensors=len(chunks),
        checked_elements=packed.numel(),
        packed_bytes=2 * packed.numel(),
        capture_wall_ms=(copied - began) * 1000,
        reference_audit_wall_ms=(audited - copied) * 1000,
        audit_basis="same-forward native paged-cache BF16 values versus actual shared-memory byte roundtrip",
        audit_charged_inside_client_ttft=True,
        extra_native_forwards=0,
        tensor_serialization=False,
        host_tensor_transfers=1,
        verification_device_transfers=1,
    )
    atomic_write(arena.directory / f"head-audit.rank{bridge.rank}.json", receipt)
    return receipt


class Service(head.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation_sha()

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["kv_transfer_config"].update(
                kv_connector="PackedHeadConnector",
                kv_connector_module_path="kvt_vllm.inkling_compact_parallel_connector",
            )


class Overlap:
    """One request; never leave an uncharged head task running after return."""

    def __init__(self, small, clock):
        self.small, self.clock = small, clock
        self.head = {}
        self.intervals = {}

    def head_receipt(self, small, nonce, ids, directory):
        _require(small is self.small, "head service changed")
        return self.head

    def capture(self, mini, body, source):
        begin = self.clock()

        def native_head():
            start = self.clock()
            value = self.small.call("/head-capture", dict(nonce=body["nonce"], input_ids=body["input_ids"][:12]))
            end = self.clock()
            self.intervals["fresh_native_head"] = [(start - begin) * 1000, (end - begin) * 1000]
            return value

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fresh-native-head") as pool:
            pending = pool.submit(native_head)
            try:
                start = self.clock()
                capture = mini.call("/capture", body)
                end = self.clock()
                self.intervals["donor_capture"] = [(start - begin) * 1000, (end - begin) * 1000]
            finally:
                # Even failures/fallbacks pay for every launched native head.
                self.head.update(pending.result())
        self.intervals["joined_wall_ms"] = (self.clock() - begin) * 1000
        return capture


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, *, clock=time.perf_counter, **kwargs):
    overlap = Overlap(small, clock)
    kwargs.setdefault("scope", SCOPE)
    if arm == "native-small":
        return fast.measure_one(job, arm, mini, small, mapper, tokenizer, directory, clock=clock, **kwargs)
    result = fast.measure_one(
        job,
        arm,
        mini,
        small,
        mapper,
        tokenizer,
        directory,
        clock=clock,
        capture_fn=overlap.capture,
        head_capture_fn=overlap.head_receipt,
        head_context=head.head_context,
        **kwargs,
    )
    result.update(
        concurrent_work=overlap.intervals,
        native_head_capture=overlap.head,
        native_head_amortized=False,
        native_head_speculative=kwargs.get("route_after_capture") is not None,
        native_head_unused=result.get("route") == "native_fallback",
        overlap_scope="independent HTTP model processes, potentially shared physical GPUs; actual contention and join inside cold clock",
    )
    phases = result.get("stage_wall_ms", {})
    if "donor_capture" in phases:
        phases["source_and_fresh_head_overlap"] = phases.pop("donor_capture")
    return result


def measure(args):
    _require(str(args.directory).startswith("/dev/shm/"), "same-host shared memory required")
    return base.measure(
        args, mapper_class=fast.ResidentPooled, measure_fn=measure_one, scope=SCOPE, implementation=implementation_sha
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
