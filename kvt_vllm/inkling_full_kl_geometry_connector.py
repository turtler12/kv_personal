"""Audit native intermediate boundary and every restored six-state tensor."""

from dataclasses import dataclass, field

import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_connector import InklingMetadata, InklingNativeConnector
from kvt_vllm.inkling_map import _tensor_digest
from kvt_vllm.inkling_transfer import TransferPlan, atomic_write, load_rank, prefix_token_hash, save_rank
from kvt_vllm.inkling_worker import _require, tables_from_groups


def compare_snapshots(source, target):
    _require(
        all(source[k] == target[k] for k in ("format", "runtime", "rank", "world", "prefix_length", "signature")),
        "restored geometry differs",
    )
    _require(len(source["states"]) == len(target["states"]) == 48, "all48 logical visits required")
    hashes = {}
    for visit, (a, b) in enumerate(zip(source["states"], target["states"], strict=True)):
        _require(a["kv_start"] == b["kv_start"] and a["conv_start"] == b["conv_start"], "history positions differ")
        _require(
            set(a["groups"])
            == set(b["groups"])
            == {"cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"},
            "six state groups required",
        )
        for name, tensor in a["groups"].items():
            other = b["groups"][name]
            _require(
                tensor.dtype == other.dtype == torch.bfloat16 and torch.equal(tensor, other),
                f"restored state is not bitwise identical: {visit}.{name}",
            )
            hashes[f"{visit}.{name}"] = dict(
                sha256=_tensor_digest(tensor), shape=list(tensor.shape), dtype=str(tensor.dtype)
            )
    return hashes


@dataclass
class GeometryMetadata(InklingMetadata):
    boundary_captures: list = field(default_factory=list)


class GeometryConnector(InklingNativeConnector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.geometry_requests = {}
        self.boundary_now = []

    def on_new_request(self, request):
        self.geometry_requests[request.request_id] = request

    def build_connector_meta(self, output):
        ordinary = super().build_connector_meta(output)
        captures = []
        for uid, count in output.num_scheduled_tokens.items():
            req = self.geometry_requests[uid]
            params = req.kv_transfer_params or {}
            artifact = params.get("inkling_boundary_capture")
            if artifact and req.num_computed_tokens + count == 4095:
                _require(params.get("inkling_action") != "load", "native boundary must not inject state")
                blocks = self._kv_cache_manager.get_blocks(uid)
                captures.append(
                    TransferPlan(
                        uid,
                        artifact,
                        4095,
                        prefix_token_hash(req.prompt_token_ids, 4095),
                        tuple(tuple(b.block_id for b in group) for group in blocks.blocks),
                    )
                )
        return GeometryMetadata(loads=ordinary.loads, captures=ordinary.captures, boundary_captures=captures)

    def start_load_kv(self, forward_context, **kwargs):
        super().start_load_kv(forward_context, **kwargs)
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, GeometryMetadata), "wrong geometry metadata")
        self.boundary_now = metadata.boundary_captures
        for plan in metadata.loads.values():
            if not plan.restore:
                continue
            receipt = plan.receipts[self.bridge.rank]
            source = load_rank(self.root, plan.artifact, receipt)
            with gpu_sync_allowed():
                actual = self.bridge.export_request(
                    tables_from_groups(self._kv_cache_config, plan.block_ids),
                    plan.prefix_length,
                    request_id=plan.request_id,
                )
            hashes = compare_snapshots(source, actual)
            atomic_write(
                self.root / f"{plan.artifact}.restore-audit.rank{self.bridge.rank}.json",
                dict(
                    rank=self.bridge.rank,
                    request_id=plan.request_id,
                    identity=self.identity,
                    prefix_length=plan.prefix_length,
                    source_sha256=receipt["sha256"],
                    bitwise_equal=True,
                    groups=hashes,
                    checked_before_native_suffix=True,
                ),
            )

    def wait_for_save(self):
        super().wait_for_save()
        for plan in self.boundary_now:
            with gpu_sync_allowed():
                snap = self.bridge.export_request(
                    tables_from_groups(self._kv_cache_config, plan.block_ids),
                    plan.prefix_length,
                    request_id=plan.request_id,
                )
            save_rank(self.root, plan.artifact, snap, self.identity, plan.prefix_sha256)
        self.boundary_now = []
