"""Single-request native prefill with a cache edit exactly at the deterministic document cut."""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.core.sched.scheduler import Scheduler

from kvt_vllm.inkling_connector import InklingMetadata, InklingNativeConnector
from kvt_vllm.inkling_grid_inplace import audit_pages, load_features, next_budget, patch_pages
from kvt_vllm.inkling_grid_reference import load_weights
from kvt_vllm.inkling_transfer import artifact_name, atomic_write, file_digest
from kvt_vllm.inkling_worker import tables_from_groups


@dataclass
class PatchMetadata(InklingMetadata):
    patches: dict = field(default_factory=dict)


class InplaceScheduler(Scheduler):
    def schedule(self, *args, **kwargs):
        budget = self.max_num_scheduled_tokens
        requests = [r for r in self.requests.values() if not r.is_finished()]
        live = [r for r in requests if (r.kv_transfer_params or {}).get("inkling_action") == "inplace"]
        try:
            if live:
                if len(requests) != 1:
                    raise ValueError("single-request timing required")
                r = live[0]
                self.max_num_scheduled_tokens = next_budget(
                    r.num_computed_tokens, r.kv_transfer_params["prefix"], budget
                )
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = budget

    def _build_kv_connector_meta(self, connector, output):
        meta = super()._build_kv_connector_meta(connector, output)
        patches = {}
        for rid, count in output.num_scheduled_tokens.items():
            r = self.requests[rid]
            p = r.kv_transfer_params or {}
            if p.get("inkling_action") != "inplace":
                continue
            start = r.num_computed_tokens
            prefix = p["prefix"]
            if start < prefix < start + count:
                raise ValueError("native prefix crossed requested patch boundary")
            if start + count == prefix:
                patches[rid] = dict(**p, request_id=rid, block_ids=self.kv_cache_manager.get_block_ids(rid))
        return PatchMetadata(loads=meta.loads, captures=meta.captures, patches=patches)


class InplaceConnector(InklingNativeConnector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_patches = {}
        self.weights = {}
        self.checkpoints = json.loads(os.environ["INKLING_GRID_INPLACE_CHECKPOINTS"])

    def start_load_kv(self, forward_context, **kwargs):
        super().start_load_kv(forward_context, **kwargs)
        self.pending_patches = self._get_connector_metadata().patches

    def wait_for_save(self):
        super().wait_for_save()
        for r in self.pending_patches.values():
            nonce = artifact_name({"inkling_artifact": r["nonce"]})
            folder = self.root / nonce
            receipt = folder / f"rank-{self.bridge.rank}.json"
            if receipt.exists():
                raise ValueError("duplicate edit of the same request")
            tables = tables_from_groups(self._kv_cache_config, r["block_ids"])
            t0 = time.perf_counter()
            with gpu_sync_allowed():
                if r["math"] != "identity":
                    checkpoint = r["weight_index_sha256"]
                    label = (checkpoint, r["math"])
                    if label not in self.weights:
                        root = Path(self.checkpoints[checkpoint])
                        if file_digest(root / "index.json") != checkpoint:
                            raise ValueError("unregistered mapper checkpoint")
                        weights, _ = load_weights(root)
                        device = self.bridge.visits[0].kv.device if r["math"] == "gpu" else "cpu"
                        self.weights[label] = tuple(
                            weights[k][self.bridge.rank :: 8].float().to(device).contiguous() for k in ("key", "value")
                        )
                    features = load_features(folder, r)
                    t1 = time.perf_counter()
                    updated = patch_pages(self.bridge, tables, features, r["head"], self.weights[label], r["math"])
                else:
                    t1 = time.perf_counter()
                    updated = 0
                self.bridge._synchronize()
                t2 = time.perf_counter()
                audit = None
                if r.get("gate"):
                    g = r["gate"][self.bridge.rank]
                    p = Path(g["path"])
                    if file_digest(p) != g["sha256"]:
                        raise ValueError("gate snapshot bytes changed")
                    audit = audit_pages(self.bridge, tables, r, p)
                atomic_write(
                    receipt,
                    dict(
                        nonce=nonce,
                        request_id=r["request_id"],
                        rank=self.bridge.rank,
                        prefix_sha256=r["prefix_sha256"],
                        source_prefix_sha256=r["source_prefix_sha256"],
                        weight_index_sha256=r.get("weight_index_sha256"),
                        prefix=r["prefix"],
                        head=r["head"],
                        updated_banks=updated,
                        math=r["math"],
                        wait_and_setup_ms=(t1 - t0) * 1000,
                        patch_ms=(t2 - t1) * 1000,
                        audit=audit,
                    ),
                )
        self.pending_patches = {}
