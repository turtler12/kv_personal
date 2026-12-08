"""Opt-in resident invariant template; original packed path remains available."""

import json

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from kvt_vllm.inkling_compact_parallel_connector import PackedHeadConnector
from kvt_vllm.inkling_connector import InklingMetadata
from kvt_vllm.inkling_delta_state import DELTA_FORMAT, DeltaArena, restore_delta
from kvt_vllm.inkling_live import Arena, LivePlans
from kvt_vllm.inkling_transfer import artifact_name, atomic_write, observe_native_suffix
from kvt_vllm.inkling_worker import _require, tables_from_groups


class DeltaPlans(LivePlans):
    def arena(self, artifact):
        artifact_name({"inkling_artifact": artifact})
        if artifact not in self.arenas:
            directory = self.root / artifact
            fmt = json.loads((directory / "arena.json").read_text())["format"]
            self.arenas[artifact] = (DeltaArena if fmt == DELTA_FORMAT else Arena)(directory)
        return self.arenas[artifact]


class DeltaConnector(PackedHeadConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.plans = DeltaPlans(self.root, self.identity, self.world)
        self.templates = {}

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        _require(isinstance(metadata, InklingMetadata) and self.bridge is not None, "delta connector uninitialized")
        for plan in metadata.loads.values():
            arena = self.plans.arena(plan.artifact)
            _require(arena.config["target"]["identity"] == self.identity, "delta native worker identity differs")
            receipt = arena.ready("target", self.bridge.rank)
            _require(receipt == plan.receipts[self.bridge.rank], "target completion changed after scheduling")
            trace = observe_native_suffix(
                plan,
                receipt,
                self.loaded_progress.get(plan.request_id),
                kwargs.get("num_tokens"),
                kwargs.get("request_ids", ()),
            )
            if plan.restore:
                tables = tables_from_groups(self._kv_cache_config, plan.block_ids)
                with gpu_sync_allowed():
                    if isinstance(arena, DeltaArena):
                        trace["delta_restore"] = restore_delta(
                            self.bridge, arena, tables, receipt["request_id"], self.templates, self.root
                        )
                    else:
                        self.bridge.restore_request(
                            arena.snapshot("target", self.bridge.rank, receipt["request_id"]), tables
                        )
                        trace["delta_branch"] = "unchanged-full-arena-baseline"
            elif plan.request_id in self.loaded_progress:
                for field in ("delta_restore", "delta_branch"):
                    if field in self.loaded_progress[plan.request_id]:
                        trace[field] = self.loaded_progress[plan.request_id][field]
            trace.update(
                identity=self.identity,
                rank=self.bridge.rank,
                transport="shared-memory",
                generation=arena.config["generation"],
                rank_digest_scope=receipt["digest_scope"],
            )
            atomic_write(self.root / f"{plan.artifact}.loaded.rank{self.bridge.rank}.json", trace)
            self.loaded_progress[plan.request_id] = trace
        self.capture_now = metadata.captures
