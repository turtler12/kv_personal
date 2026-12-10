"""Capture a native Small auxiliary prefix into rank-local CUDA IPC buffers.

The ordinary auxiliary owns depth control and audits every chunk. On the final
chunk, read the retained native pages while the scheduler still holds them.
A separate allocation keeps these bytes intact while the base mapper runs.
"""

import json
import math
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_cuda_arena import POOL, CudaBuffer
from kvt_vllm.inkling_map import _start, _width
from kvt_vllm.inkling_small_aux import SmallAuxMixin
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require, from_model


def slots_for(signature, length, anchor, early):
    """A rank holds native all-position global banks and optional exact early states."""
    _require(type(length) is int and length > 0 and anchor in (5, 11, 17), "invalid auxiliary extent")
    _require(type(early) is bool and len(signature) == 48, "invalid Small geometry")
    slots, offset = {}, 0
    for visit, spec in enumerate(signature[: anchor + 1]):
        _require(spec["visit"] == visit and (spec["window"] is None) == (visit % 6 == 5), "Small visit order changed")
        groups = STATES if early and visit < anchor else STATES[:2] if spec["window"] is None else ()
        for state in groups:
            rows = length - _start(spec, state, length)
            shape = (rows, spec["heads"], spec["head_dim"]) if state in STATES[:2] else (rows, _width(spec, state))
            size = math.prod(shape)
            slots[visit, state] = (offset, size, shape)
            offset += size
    return slots, 2 * offset


class AuxArena:
    """The timing client owns the allocations. Each TP worker imports only its rank."""

    @classmethod
    def create(cls, directory, small_metadata, prefix_ids, anchor, early):
        config = dict(
            signature=small_metadata["signature"],
            identity=small_metadata["identity"],
            length=len(prefix_ids),
            prefix_sha256=digest(prefix_ids),
            anchor=anchor,
            early=early,
            generation=uuid.uuid4().hex,
            format="inkling-aux-cuda-ipc-v1",
        )
        _, size = slots_for(config["signature"], config["length"], anchor, early)
        places = sorted(small_metadata["placement"], key=lambda p: p["rank"])
        _require(
            config["identity"]["world"] == 8 and [p["rank"] for p in places] == list(range(8)), "requires TP8 Small"
        )
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        owned = {}
        try:
            for p in places:
                key = ("small-aux", p["gpu_uuid"], p["rank"])
                owned[p["rank"]] = POOL.acquire(key, p["gpu_uuid"], size)
            config["buffers"] = [dict(uuid=p["gpu_uuid"], size=size, handle=owned[p["rank"]].handle) for p in places]
            atomic_write(directory / "aux.json", config)
            obj = cls(directory)
            obj.owned, obj.buffers = True, owned
            return obj
        except BaseException:
            for b in owned.values():
                b.close()
            raise

    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "aux.json").read_text())
        c = self.config
        _require(c["format"] == "inkling-aux-cuda-ipc-v1", "unknown auxiliary arena format")
        self.slots, size = slots_for(c["signature"], c["length"], c["anchor"], c["early"])
        _require(len(c["buffers"]) == 8 and all(b["size"] == size for b in c["buffers"]), "auxiliary extent changed")
        self.buffers, self.owned, self.attachment = {}, False, None

    def tensor(self, rank, visit, state):
        off, size, shape = self.slots[visit, state]
        if rank not in self.buffers:
            _require(not self.owned and not self.buffers, "workers may import only their own rank")
            meta = self.config["buffers"][rank]
            self.attachment = self.directory / ("attached-" + uuid.uuid4().hex)
            self.attachment.touch(exist_ok=False)
            self.buffers[rank] = CudaBuffer(meta["uuid"], meta["size"], meta["handle"])
        return self.buffers[rank].view.narrow(0, off, size).view(shape)

    def close(self):
        if self.owned:
            _require(not any(self.directory.glob("attached-*")), "auxiliary workers still attached")
        for rank, buf in self.buffers.items():
            if self.owned:
                POOL.release(("small-aux", self.config["buffers"][rank]["uuid"], rank), buf)
            else:
                buf.close()
        self.buffers.clear()
        if self.attachment is not None:
            self.attachment.unlink(missing_ok=True)
            self.attachment = None


@torch.inference_mode()
def capture_pages(bridge, tables, arena):
    c = arena.config
    _require(digest(bridge._signature()) == digest(c["signature"]), "auxiliary geometry differs")
    index = bridge.request_slots()
    for v in bridge.visits[: c["anchor"] + 1]:
        i = v.logical_visit
        if (i, "cached_k") not in arena.slots:
            continue
        ks, cs = bridge._ranges(v, c["length"])
        blocks, offsets = index(v.kv, tables[v.attention_name], ks, c["length"])
        kv = v.kv[blocks, :, offsets, :]
        for state, value in zip(STATES[:2], kv.split(v.head_dim, dim=-1), strict=True):
            arena.tensor(bridge.rank, i, state).copy_(value)
        if (i, "conv_k") in arena.slots:
            blocks, offsets = index(v.conv, tables[v.convolution_name], cs, c["length"])
            conv = v.conv[blocks, :, offsets, :]
            for state, (begin, size) in zip(STATES[2:], v.stream_ranges, strict=True):
                arena.tensor(bridge.rank, i, state).copy_(conv[..., begin : begin + size].flatten(1))
    bridge._synchronize()


class NativeAuxDeviceMixin(SmallAuxMixin):
    def inkling_aux_device_begin(self, uid, directory, ids_sha256):
        from vllm.forward_context import get_forward_context
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(getattr(self, "aux_device", None) is None, "CUDA auxiliary is busy")
        arena = AuxArena(directory)
        c = arena.config
        _require(c["prefix_sha256"] == ids_sha256, "CUDA auxiliary prefix changed")
        try:
            self.inkling_aux_begin(uid, c["length"], ids_sha256, True, False, c["anchor"], False)
            self.aux_device, self.aux_device_done = arena, False
            if getattr(self, "aux_device_installed", False):
                return
            self.aux_device_bridge = from_model(self.model_runner.get_model())

            def wrap(native, visit):
                def boundary(md, cache, *args, **kwargs):
                    active = self.aux_device
                    if active is not None and visit == active.config["anchor"]:
                        with gpu_sync_allowed():
                            _require(len(md.seq_lens) == 1, "CUDA auxiliary expects one prompt")
                            if int(md.seq_lens[0]) == active.config["length"]:
                                _require(not self.aux_device_done, "duplicate final auxiliary capture")
                                metadata = get_forward_context().attn_metadata
                                bridge = self.aux_device_bridge
                                used = bridge.visits[: visit + 1]
                                names = [name for v in used for name in (v.attention_name, v.convolution_name)]
                                tables = {name: metadata[name].block_table[0] for name in names}
                                capture_pages(bridge, tables, active)
                                self.aux_device_done = True
                    return native(md, cache, *args, **kwargs)

                return boundary

            for i in (5, 11, 17):
                attention = self.model_runner.get_model().model.layers[i].attn
                attention._fa4_attention = wrap(attention._fa4_attention, i)
                attention._decode_attention = wrap(attention._decode_attention, i)
            self.aux_device_installed = True
        except BaseException:
            self.aux_device, self.small_aux_spec = None, None
            arena.close()
            raise

    def inkling_aux_device_end(self):
        arena, self.aux_device = self.aux_device, None
        try:
            result = self.inkling_aux_end(None)
            _require(self.aux_device_done, "native pages were not captured")
            return dict(
                **{k: v for k, v in result.items() if k not in ("capture", "capture_early")},
                capture=True,
                capture_early=arena.config["early"],
                generation=arena.config["generation"],
                copied_groups=len(arena.slots),
                transport="cuda-ipc",
                transport_implementation_sha256=file_digest(Path(__file__)),
            )
        finally:
            arena.close()


@torch.inference_mode()
def apply_auxiliary(arena, aux_arena, weights, head_length, capture):
    """Overlay the resident device bytes using the frozen ridge's BF16 512-row policy."""
    c = aux_arena.config
    n, device = c["length"], weights.w.device
    _require(
        c["anchor"] == weights.anchor
        and weights.temporal is None
        and getattr(weights, "global_conv_policy", "mapped") == "mapped",
        "different native auxiliary checkpoint or terminal convolution policy",
    )
    _require(c["prefix_sha256"] == arena.config["prefix_sha256"] == capture["prompt_sha256"], "mixed prefixes")
    _require(arena.config["length"] == capture["tokens"] == n and 0 <= head_length <= n, "mixed lengths")
    _require(c["identity"] == arena.config["target"]["identity"], "different auxiliary model")
    _require(
        capture["anchor_visit"] == c["anchor"] and capture["capture_early"] == c["early"], "different auxiliary policy"
    )
    ranks = sorted(capture["ranks"], key=lambda r: r["rank"])
    _require(
        [r["rank"] for r in ranks] == list(range(8))
        and all(
            r["generation"] == c["generation"]
            and r["input_ids_sha256"] == c["prefix_sha256"]
            and r["copied_groups"] == len(aux_arena.slots)
            for r in ranks
        ),
        "CUDA auxiliary worker receipt changed",
    )
    for rank in range(8):
        for visit, state in aux_arena.slots:
            arena.tensor(f"target/{rank}/{visit}/{state}").copy_(aux_arena.tensor(rank, visit, state))
    features = [
        torch.cat([aux_arena.tensor(r, v, s).flatten(1).to(device) for r in range(8)], dim=1)
        for v in weights.exact
        for s in STATES[:2]
    ]
    embeddings = arena.tensor("embeddings").flatten(1).to(device)
    for lo in range(head_length, n, 512):
        hi = min(n, lo + 512)
        x = torch.cat([*(f[lo:hi] for f in features), embeddings[lo:hi]], dim=1)
        predicted = (x @ weights.w + weights.bias).view(-1, len(weights.order), 1024)
        _require(torch.isfinite(predicted).all(), "nonfinite auxiliary prediction")
        for group, name in enumerate(weights.order):
            visit, state = name.split(".")
            for rank in range(8):
                arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)[lo:hi].copy_(
                    predicted[:, group, 128 * rank : 128 * (rank + 1)]
                )
    for d in {arena.buffers[f"target/{r}"].device for r in range(8)}:
        torch.cuda.synchronize(d)
    return dict(
        checkpoint_index_sha256=weights.sha256,
        exact_global_visit=weights.anchor,
        exact_global_visits=list(weights.exact),
        exact_early_state_tensors=weights.anchor * 6 * 8 if c["early"] else 0,
        predicted_global_visits=list(range(weights.anchor + 6, 48, 6)),
        native_head_tokens=head_length,
        all_original_positions=True,
        capture_record_sha256=digest(capture),
        dtype=str(weights.w.dtype),
        implementation_sha256=file_digest(Path(__file__)),
        tensor_transport="cuda-ipc",
    )


class NativeAuxDeviceServiceMixin:
    def request(self, route, body, emit):
        if route != "/aux-device-capture":
            return super().request(route, body, emit)
        from kvt_vllm import inkling_pilot as pilot
        from kvt_vllm.inkling_online import _artifact, _ids

        _require(
            self.role == "small" and body["deployment_sha256"] == self.metadata["deployment_sha256"], "wrong receiver"
        )
        ids = _ids(body["input_ids"], self.maximum, minimum=1)
        artifact = _artifact(body["artifact"])
        directory = self.root / artifact
        c = json.loads((directory / "aux.json").read_text())
        d = digest(ids)
        _require(c["prefix_sha256"] == d and c["length"] == len(ids), "wrong auxiliary prefix")
        self.llm.collective_rpc("inkling_aux_device_begin", args=(body["nonce"], str(directory), d))
        try:
            first = pilot.native_generate(self.llm, ids, dict(max_tokens=1, temperature=0, seed=42))
        finally:
            ranks = self.llm.collective_rpc("inkling_aux_device_end")
        _require(first.finished and list(first.prompt_token_ids) == ids, "auxiliary prefill did not complete")
        result = dict(
            tokens=len(ids),
            prompt_sha256=d,
            anchor_visit=c["anchor"],
            capture_early=c["early"],
            truncate=True,
            capture=True,
            ranks=ranks,
            unused_sampler_output=True,
        )
        from kvt_vllm.inkling_official_auxiliary import check_capture

        check_capture(result, dict(prefix_length=len(ids), boundary=dict(input_ids=ids)), c["anchor"], c["early"])
        return result
