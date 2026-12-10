"""Time a full-position ridge handoff using on-device state and CUDA IPC."""

import json
import os
from pathlib import Path

import torch

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena, group_for
from kvt_vllm.inkling_early_donor import EarlyWorker
from kvt_vllm.inkling_fixed_tail_fast_rpc import FastEmbeddingWorker
from kvt_vllm.inkling_live import LiveMapper
from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_training import REPLICAS
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge
from scripts.inkling_ridge_capture import source_visits

SCOPE = "full-state-fixed-tail-cuda-ipc-v1"


def implementation_digest():
    files = (
        "inkling_cuda_arena.py",
        "inkling_cuda_connector.py",
        "inkling_fixed_tail_device.py",
        "inkling_early_donor.py",
        "inkling_pilot.py",
        "../scripts/inkling_ridge_apply.py",
    )
    return digest([fast.implementation_digest(), *[file_digest(Path(__file__).parent / n) for n in files]])


class DeviceEmbeddingWorker(FastEmbeddingWorker):
    arena_class = DeviceArena
    inkling_early_mode = EarlyWorker.inkling_early_mode
    inkling_early_steps = EarlyWorker.inkling_early_steps


class Service(fast.Service):
    max_chunk_tokens = 8192
    arena_class = DeviceArena
    scope = SCOPE

    def configure_settings(self, settings, role):
        settings["worker_extension_cls"] = "kvt_vllm.inkling_fixed_tail_device.DeviceEmbeddingWorker"
        settings["kv_transfer_config"].update(
            kv_connector="InklingDeviceConnector", kv_connector_module_path="kvt_vllm.inkling_cuda_connector"
        )

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route != "/capture" or self.role != "mini":
            return super().request(route, body, emit)
        config = json.loads((self.root / body["artifact"] / "arena.json").read_text())
        depth = config["source_visit_limit"]
        _require(depth in {24, 48}, "invalid donor level")
        previous = getattr(self, "active_depth", 48)
        if depth == 24 or previous != depth:
            self.llm.collective_rpc("inkling_early_mode", args=(depth == 24,))
        self.active_depth = depth
        result = super().request(route, body, emit)
        if depth == 24:
            traces = self.llm.collective_rpc("inkling_early_steps")
            _require(
                len(traces) == self.info["identity"]["world"]
                and all(
                    sum(s["tokens"] for s in trace) == len(body["input_ids"]) and all(s["visits"] == 24 for s in trace)
                    for trace in traces
                ),
                "early capture did not execute exactly 24 logical visits per original token",
            )
            result["donor_step_trace"] = traces
        return result


def staged_view(arena, buffers, key):
    group = group_for(key)
    ent = arena.slots[key]
    start = (ent["offset"] - arena.groups[group][0]) // 2
    return buffers[group].narrow(0, start, ent["count"]).view(ent["shape"])


def early_neighbors(source, target, visit):
    # Keep the frozen 48-visit depth coordinates when restricting available donor visits.
    candidates = [i for i, s in enumerate(source[:24]) if s["type"] == target[visit]["type"]]
    _require(len(source) == len(target) == 48 and len(candidates) >= 2, "unexpected logical layout")
    return sorted(candidates, key=lambda i: (abs(i / 47 - visit / 47), i))[:2]


class DeviceMapper(LiveMapper):
    """Copy each packed rank once over NVLink; perform all map and scatter work on GPU."""

    weight_dtypes = (torch.float32, torch.bfloat16)

    def expected_neighbors(self, source, target, visit):
        trained = self.resident.index.get(
            "source_visit_limit", self.resident.index["run"].get("source_visit_limit", 48)
        )
        if trained == 48:
            return source_visits(source, target, visit)
        _require(trained == 24, "unsupported fitted donor depth")
        return early_neighbors(source, target, visit)

    def __init__(self, resident, arena, **kwargs):
        super().__init__(resident, arena, **kwargs)
        self.depth = arena.config.get("source_visit_limit", 48)
        trained = resident.index.get("source_visit_limit", resident.index["run"].get("source_visit_limit", 48))
        self.proxy = self.depth == 24 and trained == 48
        _require(
            self.depth == trained or self.proxy and os.environ.get("INKLING_EARLY_PROXY") == "1",
            "donor depth differs from fitted checkpoint; proxy must be explicitly requested",
        )
        if self.proxy:
            from kvt_vllm.inkling_map import _layout

            src, dest = (_layout(arena.config[k]["signature"]) for k in ("source", "target"))
            self.plans = [
                (v, key, early_neighbors(src, dest, v), w, lo, width) for v, key, _, w, lo, width in self.plans
            ]

    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        arena, device = self.arena, self.resident.device
        length = arena.config["length"]
        src, tgt = (arena.config[k]["identity"]["world"] for k in ("source", "target"))
        arena.ready("embeddings")
        for r in range(src):
            arena.ready("source", r)
        for r in range(tgt):
            arena.claim("target", r)
        source = {f"source/{r}": arena.local_buffer(f"source/{r}").to(device, non_blocking=True) for r in range(src)}
        dtype = self.plans[0][3].dtype
        embedding = arena.tensor("embeddings").flatten(1).to(device, dtype=dtype, non_blocking=True)
        target = {f"target/{r}": torch.empty_like(arena.local_buffer(f"target/{r}"), device=device) for r in range(tgt)}
        sources = arena.config["source"]["signature"]
        features = {}
        finite = torch.ones((), device=device, dtype=torch.bool)
        for visit, name, neighbors, weights, begin, width in self.plans:
            out = [staged_view(arena, target, f"target/{r}/{visit}/{name}").flatten(1) for r in range(tgt)]
            if begin < head_length:
                for r in range(tgt):
                    h = heads[r]["snapshot"]["states"][visit]
                    offset = h["kv_start"] if name in {"cached_k", "cached_v"} else h["conv_start"]
                    out[r][: head_length - begin].copy_(
                        h["groups"][name].flatten(1)[begin - offset : head_length - offset], non_blocking=True
                    )
            for v in neighbors:
                if (v, name) not in features:
                    parts = [
                        staged_view(arena, source, f"source/{r}/{v}/{name}").flatten(1)
                        for r in range(1 if name in REPLICAS else src)
                    ]
                    features[v, name] = torch.cat(parts, dim=1).to(dtype=dtype)
            for lo in range(max(begin, head_length), length, self.batch_rows):
                hi = min(length, lo + self.batch_rows)
                xs = [
                    features[v, name][lo - _start(sources[v], name, length) : hi - _start(sources[v], name, length)]
                    for v in neighbors
                ]
                x = torch.cat([*xs, embedding[lo:hi]], dim=1)
                y = (x.to(weights.device, non_blocking=True) @ weights).to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                finite.logical_and_(torch.isfinite(y).all())
                for r, buf in enumerate(out):
                    buf[lo - begin : hi - begin].copy_(y if name in REPLICAS else y[:, r * width : (r + 1) * width])
        _require(bool(finite), "nonfinite projected state")
        for group, packed in target.items():
            arena.local_buffer(group).copy_(packed, non_blocking=True)
        for placement in {arena.buffers[group].device for group in target}:
            torch.cuda.synchronize(placement)
        for r in range(tgt):
            arena.publish("target", r, request_id)
        return dict(
            scope=SCOPE,
            donor_visits=self.depth,
            unfitted_early_proxy=self.proxy,
            positions_preserved=True,
            native_head_tokens=head_length,
            mapped_context_tokens=length - head_length,
            all_six_state_groups=True,
            tensor_transport="CUDA IPC + device peer copies",
            weight_dtype=str(dtype),
            tensor_serialization=False,
            matmul_precision=torch.get_float32_matmul_precision(),
            batch_rows=self.batch_rows,
        )


# The continuation-quality runner uses this same transport and checks its digest.
create_arena = DeviceArena.from_deployments
FastMapper = DeviceMapper
reference_check = fast.reference_check


def resident_class(checkpoint, provenance, *, device):

    mode = os.environ.get("INKLING_RIDGE_DTYPE", "float32")
    _require(mode in {"float32", "bfloat16"}, "unknown ridge precision")

    def placement(spec):
        if spec["state"] in {"cached_k", "cached_v"}:
            return device
        # The four convolution maps each act on only the last few positions.
        # Distribute those large weights across the same eight GPUs as the target.
        return torch.device("cuda", spec["target_visit"] % torch.cuda.device_count())

    return ResidentRidge(checkpoint, provenance, device=device, dtype=getattr(torch, mode), map_device=placement)


def measure(args):
    try:
        return fast.measure(
            args,
            create=create_arena,
            mapper_class=DeviceMapper,
            implementation=implementation_digest,
            scope=SCOPE,
            resident_class=resident_class,
        )
    finally:
        POOL.clear()


if __name__ == "__main__":
    fast.main(service=Service, measurement=measure)
